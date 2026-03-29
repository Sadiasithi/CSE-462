#!/usr/bin/env python3
import argparse
import time
import random
import heapq
import csv
import tracemalloc
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns


# ----------------------------
# User-configurable defaults
# ----------------------------

DATASET_RELATIVE_PATH = "soc-Epinions1.txt"
DEFAULT_K_VALUES = [5, 10, 15, 20]   # <-- all k values run in one sweep


# ----------------------------
# Graph loading and utilities
# ----------------------------

def load_directed_graph_edgelist(path, delimiter=None, comment_prefix="#"):
    out_adj = defaultdict(list)
    in_adj  = defaultdict(list)
    nodes   = set()
    edges   = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(comment_prefix):
                continue
            parts = line.split(delimiter) if delimiter else line.split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
            if u == v:
                continue
            out_adj[u].append(v)
            in_adj[v].append(u)
            nodes.add(u)
            nodes.add(v)
            edges.append((u, v))

    for n in nodes:
        out_adj.setdefault(n, [])
        in_adj.setdefault(n, [])

    in_deg  = {n: len(in_adj[n])  for n in nodes}
    out_deg = {n: len(out_adj[n]) for n in nodes}
    return nodes, out_adj, in_adj, in_deg, out_deg, edges


def build_weighted_probabilities(nodes, out_adj, in_deg, mode="inv_in_degree"):
    p_uv = {}
    if mode == "inv_in_degree":
        for u in nodes:
            for v in out_adj[u]:
                d = in_deg[v]
                p_uv[(u, v)] = 1.0 / d if d > 0 else 0.0
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")
    return p_uv


# ----------------------------
# IC simulation (MC spread)
# ----------------------------

def simulate_ic_once(seeds, out_adj, edge_prob_getter, rng):
    active   = set(seeds)
    frontier = list(seeds)
    while frontier:
        new_frontier = []
        for u in frontier:
            for v in out_adj[u]:
                if v in active:
                    continue
                if rng.random() < edge_prob_getter(u, v):
                    active.add(v)
                    new_frontier.append(v)
        frontier = new_frontier
    return len(active)


def estimate_spread_mc(seeds, out_adj, edge_prob_getter, mc_runs=1000, seed=42):
    rng   = random.Random(seed)
    total = sum(simulate_ic_once(seeds, out_adj, edge_prob_getter, rng)
                for _ in range(mc_runs))
    return total / mc_runs


def estimate_spread_mc_stats(seeds, out_adj, edge_prob_getter,
                             mc_runs=1000, eval_trials=1, seed=42):
    spreads = []
    for i in range(eval_trials):
        trial_seed = seed + 1009 * i
        spreads.append(
            estimate_spread_mc(seeds, out_adj, edge_prob_getter,
                               mc_runs=mc_runs, seed=trial_seed)
        )

    mean_spread = sum(spreads) / len(spreads)
    if len(spreads) > 1:
        variance = sum((x - mean_spread) ** 2 for x in spreads) / (len(spreads) - 1)
        std_spread = variance ** 0.5
    else:
        std_spread = 0.0

    return mean_spread, std_spread


def get_tracemalloc_mb():
    if not tracemalloc.is_tracing():
        return 0.0, 0.0
    current, peak = tracemalloc.get_traced_memory()
    return current / (1024 * 1024), peak / (1024 * 1024)


# ----------------------------
# Original 1: Strict CELF++ (MC)
#
# Single greedy pass up to max(k_values) with CELF++ lazy updates.
# ----------------------------

def celfpp_mc(nodes, out_adj, edge_prob_getter,
              k_values, mc_runs=1000, random_seed=42):

    k_max = max(k_values)
    k_checkpoints = set(k_values)
    snapshots = {}
    runtime_by_k = {}
    memory_by_k = {}

    start = time.perf_counter()

    S = set()
    S_list = []

    # Heap entry: (-mg1, node, mg2, prev_best, last_updated_iteration)
    heap = []
    for v in sorted(nodes):
        mg1 = estimate_spread_mc({v}, out_adj, edge_prob_getter,
                                 mc_runs=mc_runs, seed=random_seed)
        heapq.heappush(heap, (-mg1, v, mg1, None, 0))

    spread_S = 0.0
    it = 0

    while len(S_list) < k_max and heap:
        neg_mg1, v, mg2, prev_best, last_it = heapq.heappop(heap)

        if v in S:
            continue

        if last_it == it:
            S.add(v)
            S_list.append(v)
            spread_S = estimate_spread_mc(
                S, out_adj, edge_prob_getter,
                mc_runs=mc_runs, seed=random_seed
            )
            it += 1

            pct = len(S_list) / k_max * 100
            print(f"  [CELF++ MC] seed {len(S_list)}/{k_max}  ({pct:.0f}%)")

            if len(S_list) in k_checkpoints:
                snapshots[len(S_list)] = list(S_list)
                runtime_by_k[len(S_list)] = time.perf_counter() - start
                memory_by_k[len(S_list)] = get_tracemalloc_mb()

            continue

        # Remove stale selected nodes from the heap top before reading current best.
        while heap and heap[0][1] in S:
            heapq.heappop(heap)
        current_best = heap[0][1] if heap else None

        # CELF++ shortcut: if previous best did not change, reuse stored mg2.
        if current_best is not None and prev_best == current_best:
            heapq.heappush(heap, (-mg2, v, mg2, prev_best, it))
            continue

        spread_with_v = estimate_spread_mc(
            S | {v}, out_adj, edge_prob_getter,
            mc_runs=mc_runs, seed=random_seed
        )
        new_mg1 = spread_with_v - spread_S

        if current_best is None or current_best == v:
            new_mg2 = new_mg1
        else:
            spread_with_best = estimate_spread_mc(
                S | {current_best}, out_adj, edge_prob_getter,
                mc_runs=mc_runs, seed=random_seed
            )
            spread_with_both = estimate_spread_mc(
                S | {v, current_best}, out_adj, edge_prob_getter,
                mc_runs=mc_runs, seed=random_seed
            )
            new_mg2 = spread_with_both - spread_with_best

        heapq.heappush(heap, (-new_mg1, v, new_mg2, current_best, it))

    elapsed = time.perf_counter() - start

    for k in k_values:
        if k not in snapshots:
            snapshots[k] = list(S_list[:k])
        if k not in runtime_by_k:
            runtime_by_k[k] = elapsed
        if k not in memory_by_k:
            memory_by_k[k] = get_tracemalloc_mb()

    return snapshots, runtime_by_k, memory_by_k, elapsed


# ----------------------------
# Modified 1: CELF-RIS Hybrid
#
# RR sets are built once; selection runs up to max(k).
# ----------------------------

def generate_rr_set(nodes_list, in_adj, edge_prob_getter, rng):
    target = rng.choice(nodes_list)
    rr, queue = {target}, [target]
    while queue:
        x = queue.pop()
        for u in in_adj[x]:
            if u in rr:
                continue
            if rng.random() < edge_prob_getter(u, x):
                rr.add(u)
                queue.append(u)
    return rr


def build_rr_sets(nodes, in_adj, edge_prob_getter, theta=10000, random_seed=42):
    rng        = random.Random(random_seed)
    nodes_list = sorted(nodes)
    return [generate_rr_set(nodes_list, in_adj, edge_prob_getter, rng)
            for _ in range(theta)]


def celf_ris(nodes, rr_sets, k_values):
    """
    Single CELF pass up to max(k_values); snapshot at each k checkpoint.
    Returns:
      snapshots    : dict  k -> seed_list
            elapsed      : selection wall time (excludes RR-set build)
    """
    k_max         = max(k_values)
    k_checkpoints = set(k_values)
    snapshots     = {}
    runtime_by_k  = {}
    memory_by_k   = {}

    rr_index_by_node = defaultdict(list)
    for i, rr in enumerate(rr_sets):
        for v in rr:
            rr_index_by_node[v].append(i)

    covered = [False] * len(rr_sets)

    def marginal_gain(v):
        return sum(1 for idx in rr_index_by_node.get(v, []) if not covered[idx])

    heap = [(-marginal_gain(v), v, 0) for v in sorted(nodes)]
    heapq.heapify(heap)

    start   = time.perf_counter()
    S, S_list, it = set(), [], 0

    while len(S_list) < k_max and heap:
        neg_g, v, last_it = heapq.heappop(heap)
        if v in S:
            continue
        if last_it == it:
            S.add(v)
            S_list.append(v)
            for idx in rr_index_by_node.get(v, []):
                if not covered[idx]:
                    covered[idx] = True
            it += 1
            pct = len(S_list) / k_max * 100
            print(f"  [CELF-RIS] seed {len(S_list)}/{k_max}  ({pct:.0f}%)")
            if len(S_list) in k_checkpoints:
                snapshots[len(S_list)] = list(S_list)
                runtime_by_k[len(S_list)] = time.perf_counter() - start
                memory_by_k[len(S_list)] = get_tracemalloc_mb()
        else:
            heapq.heappush(heap, (-marginal_gain(v), v, it))

    elapsed = time.perf_counter() - start
    for k in k_values:
        if k not in snapshots:
            snapshots[k] = list(S_list[:k])
        if k not in runtime_by_k:
            runtime_by_k[k] = elapsed
        if k not in memory_by_k:
            memory_by_k[k] = get_tracemalloc_mb()
    return snapshots, runtime_by_k, memory_by_k, elapsed


# ----------------------------
# Original 2: Degree Discount
# ----------------------------

def degree_discount(nodes, out_adj, k_values, p=0.01):
    k_max         = max(k_values)
    k_checkpoints = set(k_values)
    snapshots     = {}
    runtime_by_k  = {}
    memory_by_k   = {}

    nodes_sorted = sorted(nodes)
    d        = {u: len(out_adj[u]) for u in nodes_sorted}
    t        = {u: 0 for u in nodes_sorted}
    dd       = d.copy()
    selected = set()
    S        = []

    heap = [(-dd[u], u) for u in nodes_sorted]
    heapq.heapify(heap)

    start = time.perf_counter()
    while len(S) < k_max and heap:
        neg_score, u = heapq.heappop(heap)
        if u in selected:
            continue
        if -neg_score < dd[u]:
            heapq.heappush(heap, (-dd[u], u))
            continue
        selected.add(u)
        S.append(u)
        pct = len(S) / k_max * 100
        print(f"  [Degree Discount] seed {len(S)}/{k_max}  ({pct:.0f}%)")
        if len(S) in k_checkpoints:
            snapshots[len(S)] = list(S)
            runtime_by_k[len(S)] = time.perf_counter() - start
            memory_by_k[len(S)] = get_tracemalloc_mb()
        for v in out_adj[u]:
            if v in selected:
                continue
            t[v] += 1
            dd[v] = d[v] - 2 * t[v] - (d[v] - t[v]) * t[v] * p
            heapq.heappush(heap, (-dd[v], v))

    elapsed = time.perf_counter() - start
    for k in k_values:
        if k not in snapshots:
            snapshots[k] = list(S[:k])
        if k not in runtime_by_k:
            runtime_by_k[k] = elapsed
        if k not in memory_by_k:
            memory_by_k[k] = get_tracemalloc_mb()
    return snapshots, runtime_by_k, memory_by_k, elapsed


# ----------------------------
# Modified 2: Weighted Degree Discount
# ----------------------------

def weighted_degree_discount(nodes, out_adj, p_uv, k_values):
    k_max         = max(k_values)
    k_checkpoints = set(k_values)
    snapshots     = {}
    runtime_by_k  = {}
    memory_by_k   = {}

    nodes_sorted = sorted(nodes)
    d        = {u: len(out_adj[u]) for u in nodes_sorted}
    sum_w    = {u: 0.0 for u in nodes_sorted}
    ddw      = {u: float(d[u]) for u in nodes_sorted}
    selected = set()
    S        = []

    heap = [(-ddw[u], u) for u in nodes_sorted]
    heapq.heapify(heap)

    start = time.perf_counter()
    while len(S) < k_max and heap:
        neg_score, u = heapq.heappop(heap)
        if u in selected:
            continue
        if -neg_score < ddw[u]:
            heapq.heappush(heap, (-ddw[u], u))
            continue
        selected.add(u)
        S.append(u)
        pct = len(S) / k_max * 100
        print(f"  [Weighted DD] seed {len(S)}/{k_max}  ({pct:.0f}%)")
        if len(S) in k_checkpoints:
            snapshots[len(S)] = list(S)
            runtime_by_k[len(S)] = time.perf_counter() - start
            memory_by_k[len(S)] = get_tracemalloc_mb()
        for v in out_adj[u]:
            if v in selected:
                continue
            sum_w[v] += p_uv.get((u, v), 0.0)
            ddw[v]    = d[v] - 2.0 * sum_w[v]
            heapq.heappush(heap, (-ddw[v], v))

    elapsed = time.perf_counter() - start
    for k in k_values:
        if k not in snapshots:
            snapshots[k] = list(S[:k])
        if k not in runtime_by_k:
            runtime_by_k[k] = elapsed
        if k not in memory_by_k:
            memory_by_k[k] = get_tracemalloc_mb()
    return snapshots, runtime_by_k, memory_by_k, elapsed

def plot_results(all_results):
    import pandas as pd

    df = pd.DataFrame(all_results)

    # Only fixed_p for fair comparison
    df = df[df["eval_model"] == "fixed_p"]

    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12})

    # ----------------------------
    # 1. Runtime vs k
    # ----------------------------
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y="runtime_seconds", hue="algorithm", marker="o")
    plt.title("Runtime vs k")
    plt.xlabel("k")
    plt.ylabel("Runtime (seconds)")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig("runtime_vs_k.png")
    plt.show()

    # ----------------------------
    # 2. Spread vs k
    # ----------------------------
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y="estimated_spread", hue="algorithm", marker="o")
    plt.title("Spread vs k")
    plt.xlabel("k")
    plt.ylabel("Spread")
    plt.tight_layout()
    plt.savefig("spread_vs_k.png")
    plt.show()

    # ----------------------------
    # 3. Std vs k
    # ----------------------------
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y="estimated_spread_std", hue="algorithm", marker="o")
    plt.title("Spread Std vs k")
    plt.xlabel("k")
    plt.ylabel("Std")
    plt.tight_layout()
    plt.savefig("std_vs_k.png")
    plt.show()

    # ----------------------------
    # 4. Memory vs k 
    # ----------------------------
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y="memory_peak_mb", hue="algorithm", marker="o")
    plt.title("Peak Memory vs k")
    plt.xlabel("k")
    plt.ylabel("Memory (MB)")
    plt.tight_layout()
    plt.savefig("memory_vs_k.png")
    plt.show()

    # ----------------------------
    # 5. Pareto (Runtime vs Spread)
    # ----------------------------
    k_max = df["k"].max()
    df_kmax = df[df["k"] == k_max]

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_kmax, x="runtime_seconds", y="estimated_spread", hue="algorithm", s=120)

    for i in range(len(df_kmax)):
        plt.text(df_kmax.iloc[i]["runtime_seconds"],
                 df_kmax.iloc[i]["estimated_spread"],
                 df_kmax.iloc[i]["algorithm"],
                 fontsize=9)

    plt.xscale("log")
    plt.title(f"Pareto Frontier (k={k_max})")
    plt.xlabel("Runtime (log scale)")
    plt.ylabel("Spread")
    plt.tight_layout()
    plt.savefig("pareto.png")
    plt.show()

    # ----------------------------
    # 6. Quality ratio vs CELF++
    # ----------------------------
    celf_df = df[df["algorithm"] == "CELF++_MC"][["k", "estimated_spread"]]
    celf_map = dict(zip(celf_df["k"], celf_df["estimated_spread"]))

    df["quality_ratio"] = df.apply(lambda row: row["estimated_spread"] / celf_map[row["k"]], axis=1)

    plt.figure(figsize=(8, 5))
    sns.lineplot(data=df, x="k", y="quality_ratio", hue="algorithm", marker="o")
    plt.axhline(1.0, linestyle="--")
    plt.title("Quality Ratio vs CELF++")
    plt.xlabel("k")
    plt.ylabel("Ratio")
    plt.tight_layout()
    plt.savefig("quality_ratio.png")
    plt.show()

    # ----------------------------
    # k vs Current Memory
    # ----------------------------
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=df,
        x="k",
        y="memory_current_mb",
        hue="algorithm",
        marker="o"
    )

    plt.title("Current Memory vs k")
    plt.xlabel("k (seed size)")
    plt.ylabel("Memory (MB)")
    plt.tight_layout()
    plt.savefig("memory_current_vs_k.png")
    plt.show()

# ----------------------------
# Main experiment runner
# ----------------------------

def main():
    default_dataset_path = str(Path(__file__).resolve().parent / DATASET_RELATIVE_PATH)

    parser = argparse.ArgumentParser(
        description="Run 4 IM variants across multiple k values in a single sweep."
    )
    parser.add_argument("--dataset",      type=str,   default=default_dataset_path)
    parser.add_argument("--k",            type=int,   nargs="+", default=DEFAULT_K_VALUES,
                        help="One or more seed budgets, e.g. --k 5 10 20 50")
    parser.add_argument("--p",            type=float, default=0.01)
    parser.add_argument("--mc_runs",      type=int,   default=300)
    parser.add_argument("--eval_mc_runs", type=int,   default=1000)
    parser.add_argument("--eval_trials",  type=int,   default=3,
                        help="Number of independent Monte Carlo evaluation trials per (algorithm, k).")
    parser.add_argument("--rr_sets",      type=int,   default=20000)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--include_weighted_eval", action="store_true",
                        help="Also evaluate Weighted Degree Discount under weighted p_uv as a secondary table.")
    parser.add_argument("--out_csv",      type=str,   default="runtime_comparison.csv")
    args = parser.parse_args()

    k_values = sorted(set(args.k))   # deduplicate + sort
    k_max    = max(k_values)

    random.seed(args.seed)

    print(f"[INFO] Loading graph from: {args.dataset}")
    nodes, out_adj, in_adj, in_deg, _, edges = \
        load_directed_graph_edgelist(args.dataset)
    n, m = len(nodes), len(edges)
    print(f"[INFO] Graph loaded. |V|={n:,}, |E|={m:,}")
    print(f"[INFO] k sweep: {k_values}  (k_max={k_max})\n")

    def p_fixed(u, v):   return args.p
    p_uv = build_weighted_probabilities(nodes, out_adj, in_deg)
    def p_wdd(u, v):     return p_uv.get((u, v), 0.0)

    all_results = []
    runtime_scope = "cumulative_to_k_checkpoint_single_sweep"
    memory_scope = "cumulative_to_k_checkpoint_single_sweep"

    def add_result(algo, k, rt, mem_current_mb, mem_peak_mb, sp_mean, sp_std, eval_model):
        all_results.append({
            "algorithm": algo,
            "k": k,
            "eval_model": eval_model,
            "runtime_scope": runtime_scope,
            "runtime_seconds": rt,
            "memory_scope": memory_scope,
            "memory_current_mb": mem_current_mb,
            "memory_peak_mb": mem_peak_mb,
            "estimated_spread": sp_mean,
            "estimated_spread_std": sp_std,
            "p": args.p,
            "mc_runs": args.mc_runs,
            "eval_mc_runs": args.eval_mc_runs,
            "eval_trials": args.eval_trials,
            "rr_sets": args.rr_sets,
            "seed": args.seed,
            "dataset": args.dataset,
            "num_nodes": n,
            "num_edges": m,
        })

    # ── 1) CELF++ MC ──────────────────────────────────────────────────────────
    print("[RUN] Original 1: CELF++ (MC)  — single pass up to k_max")
    tracemalloc.start()
    snaps_celf, t_celf_by_k, mem_celf_by_k, t_celf = celfpp_mc(
        nodes, out_adj, p_fixed,
        k_values=k_values, mc_runs=args.mc_runs, random_seed=args.seed
    )
    tracemalloc.stop()
    for k in k_values:
        sp_mean, sp_std = estimate_spread_mc_stats(
            set(snaps_celf[k]), out_adj, p_fixed,
            mc_runs=args.eval_mc_runs, eval_trials=args.eval_trials, seed=args.seed + 10
        )
        mem_current_mb, mem_peak_mb = mem_celf_by_k[k]
        add_result("CELF++_MC", k, t_celf_by_k[k], mem_current_mb, mem_peak_mb, sp_mean, sp_std, "fixed_p")

    # ── 2) CELF-RIS ───────────────────────────────────────────────────────────
    print("\n[RUN] Modified 1: CELF-RIS  — build RR sets once, select up to k_max")
    tracemalloc.start()
    t_rr0   = time.perf_counter()
    rr_sets = build_rr_sets(nodes, in_adj, p_fixed,
                            theta=args.rr_sets, random_seed=args.seed)
    t_rr    = time.perf_counter() - t_rr0
    print(f"  RR-set build time: {t_rr:.2f}s")

    snaps_ris, t_ris_by_k_sel, mem_ris_by_k, t_ris_sel = celf_ris(nodes, rr_sets, k_values)
    tracemalloc.stop()
    t_ris_total = t_rr + t_ris_sel
    for k in k_values:
        sp_mean, sp_std = estimate_spread_mc_stats(
            set(snaps_ris[k]), out_adj, p_fixed,
            mc_runs=args.eval_mc_runs, eval_trials=args.eval_trials, seed=args.seed + 11
        )
        mem_current_mb, mem_peak_mb = mem_ris_by_k[k]
        add_result("CELF_RIS_Hybrid", k, t_rr + t_ris_by_k_sel[k], mem_current_mb, mem_peak_mb, sp_mean, sp_std, "fixed_p")

    # ── 3) Degree Discount ────────────────────────────────────────────────────
    print("\n[RUN] Original 2: Degree Discount  — single pass up to k_max")
    tracemalloc.start()
    snaps_dd, t_dd_by_k, mem_dd_by_k, t_dd = degree_discount(nodes, out_adj, k_values, p=args.p)
    tracemalloc.stop()
    for k in k_values:
        sp_mean, sp_std = estimate_spread_mc_stats(
            set(snaps_dd[k]), out_adj, p_fixed,
            mc_runs=args.eval_mc_runs, eval_trials=args.eval_trials, seed=args.seed + 12
        )
        mem_current_mb, mem_peak_mb = mem_dd_by_k[k]
        add_result("Degree_Discount", k, t_dd_by_k[k], mem_current_mb, mem_peak_mb, sp_mean, sp_std, "fixed_p")

    # ── 4) Weighted Degree Discount ───────────────────────────────────────────
    print("\n[RUN] Modified 2: Weighted Degree Discount  — single pass up to k_max")
    tracemalloc.start()
    snaps_wdd, t_wdd_by_k, mem_wdd_by_k, t_wdd = weighted_degree_discount(nodes, out_adj, p_uv, k_values)
    tracemalloc.stop()
    for k in k_values:
        sp_fixed_mean, sp_fixed_std = estimate_spread_mc_stats(
            set(snaps_wdd[k]), out_adj, p_fixed,
            mc_runs=args.eval_mc_runs, eval_trials=args.eval_trials, seed=args.seed + 13
        )
        mem_current_mb, mem_peak_mb = mem_wdd_by_k[k]
        add_result("Weighted_Degree_Discount", k, t_wdd_by_k[k], mem_current_mb, mem_peak_mb, sp_fixed_mean, sp_fixed_std, "fixed_p")

        if args.include_weighted_eval:
            sp_weighted_mean, sp_weighted_std = estimate_spread_mc_stats(
                set(snaps_wdd[k]), out_adj, p_wdd,
                mc_runs=args.eval_mc_runs, eval_trials=args.eval_trials, seed=args.seed + 113
            )
            add_result("Weighted_Degree_Discount", k, t_wdd_by_k[k], mem_current_mb, mem_peak_mb, sp_weighted_mean, sp_weighted_std, "weighted_p_uv")

    # ── Print table ───────────────────────────────────────────────────────────
    print("\n===== Runtime & Spread — fair comparison (fixed_p) =====")
    print(f"{'Algorithm':30s} {'k':>5s} {'Runtime(s)':>12s} {'Spread(mean)':>14s} {'Spread(std)':>12s}")
    print("-" * 90)
    prev_algo = None
    fixed_rows = [r for r in all_results if r["eval_model"] == "fixed_p"]
    for row in fixed_rows:
        algo = row["algorithm"]
        k = row["k"]
        rt = row["runtime_seconds"]
        sp = row["estimated_spread"]
        sp_std = row["estimated_spread_std"]
        if algo != prev_algo and prev_algo is not None:
            print()
        print(f"{algo:30s} {k:5d} {rt:12.4f} {sp:14.2f} {sp_std:12.2f}")
        prev_algo = algo

    if args.include_weighted_eval:
        print("\n===== Secondary table (weighted_p_uv) =====")
        print(f"{'Algorithm':30s} {'k':>5s} {'Runtime(s)':>12s} {'Spread(mean)':>14s} {'Spread(std)':>12s}")
        print("-" * 90)
        weighted_rows = [r for r in all_results if r["eval_model"] == "weighted_p_uv"]
        prev_algo = None
        for row in weighted_rows:
            algo = row["algorithm"]
            k = row["k"]
            rt = row["runtime_seconds"]
            sp = row["estimated_spread"]
            sp_std = row["estimated_spread_std"]
            if algo != prev_algo and prev_algo is not None:
                print()
            print(f"{algo:30s} {k:5d} {rt:12.4f} {sp:14.2f} {sp_std:12.2f}")
            prev_algo = algo

    # ── Speedup summary ───────────────────────────────────────────────────────
    rt_map = {}
    for row in fixed_rows:
        if row["k"] == k_max:
            rt_map[row["algorithm"]] = row["runtime_seconds"]
    print(f"\n[ANALYSIS] CELF-RIS speedup vs CELF++ MC:       {rt_map['CELF++_MC'] / rt_map['CELF_RIS_Hybrid']:.2f}x")
    print(f"[ANALYSIS] Weighted DD vs Degree Discount ratio: {rt_map['Weighted_Degree_Discount'] / rt_map['Degree_Discount']:.2f}x")
    print(f"[ANALYSIS] Runtime scope: {runtime_scope}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "algorithm", "k", "eval_model", "runtime_scope",
            "runtime_seconds", "memory_scope", "memory_current_mb", 
            "memory_peak_mb", "estimated_spread", "estimated_spread_std"
        ])
        for row in all_results:
            w.writerow([
                row["algorithm"], row["k"], row["eval_model"], row["runtime_scope"],
                row["runtime_seconds"], row["memory_scope"], row["memory_current_mb"], 
                row["memory_peak_mb"], row["estimated_spread"], row["estimated_spread_std"],                         
            ])

    print(f"\n[INFO] Saved results to: {args.out_csv}")
    # Plot graphs
    plot_results(all_results)

if __name__ == "__main__":
    main()