# Influence Maximization Problem (IMP)

This project explores the **Influence Maximization Problem**, a fundamental problem in social network analysis with applications in viral marketing, information diffusion, and public health campaigns.

## 📌 Problem Overview

Given a social network graph \( G = (V, E) \), the goal is to select a set of \( k \) seed nodes such that the **expected influence spread** is maximized.

- Input:
  - Graph with edge probabilities
  - Propagation model (IC or LT)
  - Budget \( k \)
- Output:
  - Seed set \( S \) maximizing spread \( \sigma(S) \)

## 🔁 Propagation Models

- **Independent Cascade (IC)**  
  Each activated node gets one chance to activate its neighbors with probability \( p(u,v) \).

- **Linear Threshold (LT)**  
  Nodes activate when influence from neighbors exceeds a threshold.

## ⚠️ Computational Challenges

- NP-hard optimization problem  
- Influence spread computation is #P-hard  
- However:
  - Monotone and submodular
  - Greedy gives \( (1 - 1/e) \) approximation

---

## 🚀 Algorithms Implemented

### 1. CELF++ (Monte Carlo Based)
- Optimized greedy with lazy evaluation
- Uses Monte Carlo simulations
- High accuracy but **very slow**

### 2. Degree Discount (DD)
- Heuristic based on node degree
- Adjusts for overlapping influence
- Fast: \( O((n + m)\log n) \)
- No simulation required

### 3. CELF-RIS Hybrid (Proposed)
- Combines CELF with Reverse Reachable (RR) sets
- Replaces simulation with **set coverage counting**
- Achieves:
  - Same approximation guarantee
  - **Massive speedup**

### 4. Weighted Degree Discount (WDD) (Proposed)
- Extends DD using **edge weights**
- Uses \( p_{uv} = 1/\text{in-degree}(v) \)
- More realistic influence modeling
- Same complexity, better practical performance

---

## 📊 Dataset

- **SNAP Epinions Trust Network**
  - Nodes: 75,879
  - Edges: 508,837
- Real-world directed social network
- Suitable for influence propagation analysis

---

## 📈 Key Findings

### ✅ Effectiveness (Spread)
- Spread increases with \( k \), showing diminishing returns (submodularity)
- Heuristics achieve **~90% of greedy performance**

### ⚡ Efficiency (Runtime)
- CELF++ is extremely slow due to Monte Carlo simulations
- CELF-RIS is **orders of magnitude faster**
- Degree-based heuristics are nearly instantaneous

### ⚖️ Trade-offs
| Algorithm | Accuracy | Speed | Notes |
|----------|--------|------|------|
| CELF++ | ⭐⭐⭐⭐ | ❌ | High accuracy, very slow |
| CELF-RIS | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Best balance |
| DD | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Very fast, simple |
| WDD | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | Better than DD |

---

## 🧠 Key Insights

- Submodularity enables efficient approximations
- Monte Carlo simulation is the main bottleneck
- RR-set based methods (RIS) drastically improve scalability
- Degree-based heuristics are strong baselines for large graphs

---

## 🏁 Conclusion

This project demonstrates that:
- **Exact methods are impractical at scale**
- **RIS-based approaches provide the best trade-off**
- **Heuristics remain valuable for extremely large networks**

---

## 👥 Team

- Adibah Mahmud  
- Abid Hasan Khondaker  
- Jarin Tasnim  
- Maisha Maksura  
- Sadia Afrin Sithi  
- Labiba Binte Tasin  

---

## 📚 References

- Kempe et al., KDD 2003  
- Leskovec et al., KDD 2007  
- Goyal et al., WWW 2011  
- Tang et al., SIGMOD 2014  
- Nguyen et al., SIGMOD 2016  
