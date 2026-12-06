**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Ishant Shekhar Eeshu  
**Institution & Roll Identifier:** VIT Chennai | 23BAI1137  
**GitHub Repository Link:** https://github.com/ishant212/Bond-Pricing-Engine  
**Target Commit Hash:** Frozen `main` HEAD (provided in submission channel prior to Sunday, 5:00 PM IST)

---

### 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation across real market instruments and complex term sheets (day-count rules, stubs, amortization, step-ups, embedded calls/puts, ex-dividend cutoffs), arbitrage-free curve bootstrapping, sub-millisecond portfolio risk throughput, and market-clearing analytics under price-elastic demand.

### 2. Solution Approach & Use Case
1. **Load Real Market Data:** `data_loader.py` ingests `data/treasury_par_yield_curve.csv` (231 daily U.S. Treasury curves) and `data/treasury_auctions.csv` (475 Treasury Bills/Notes/Bonds via Fiscal Data API).
2. **Validate Term Sheets:** `BondSpec` (Pydantic) rejects invalid dates, over-amortization, or inverted caps/floors.
3. **Generate Cash Flows:** `calendar.py`, `daycount.py`, and `schedule.py` resolve holidays, `EOM` shifts, stubs, off-cycle amortization, floating resets, and negative ex-dividend accrued interest.
4. **Bootstrap & Price:** `YieldCurve.bootstrap_par_curve` builds `MONOTONE_CUBIC` / `LOG_LINEAR_DF` curves; `pricing.py` and `batch.py` compute clean/dirty prices, YTM, Z/G-spreads, YTW/YTP, DV01, convexity, and KRD.
5. **Clear Issuance Demand:** `elasticity.py` solves clearing price $P^*$, yield concession, yield elasticity, and optimal proceeds.

*Decision Trade-off:* Pairing a 28-digit `Decimal` oracle (`oracle.py`) with a vectorized `float64` NumPy CSR engine (`batch.py`) delivers accounting-grade parity alongside C-speed throughput without C++ build fragility.

### 3. User Interface Design
Built for headless Docker evaluation: `bond_engine.cli` outputs structured JSON reporting real U.S. Treasury auction repricing accuracy, live portfolio mark-to-market, structured instrument valuations, elasticity clearing, and 10k-bond stress benchmarks.

### 4. System Architecture & Technical Approach
- **Conventions:** Supports `ACT/ACT (ISDA)`, `ACT/ACT (ICMA)` (with Rule 251 long-stub splitting), `ACT/365F`, `ACT/360`, `30/360 US`, and `30E/360` across `IN_MUMBAI`, `US_NY`, `TARGET`, and `WEEKEND_ONLY` calendars.
- **CSR Vectorization:** `compile_portfolio` packs variable-length schedules into contiguous NumPy arrays (`cf_times`, `cf_amounts`, `bond_offsets`), evaluating $P = \sum C_k (1 + y/m)^{-m t_k}$ and analytical derivatives via `np.add.reduceat`.
- **Safeguarded Solver:** Hybrid Newton-Raphson + bisection (`solve_ytm`) guarantees convergence from $-2\%$ to $+115\%$ yields; embedded options slice the schedule directly at `option_date`.
- **Elasticity Coupling:** Supports Constant-Elasticity, Logistic saturation, and Piecewise order-book curves via $\varepsilon_y = -\varepsilon_P y (P_{\text{dirty}}/P_{\text{clean}}) D_{\text{mod}}$.

### 5. Invariants, Concurrency & Edge Conditions
21 automated `pytest` tests enforce:
- `|Decimal_oracle - float64_batch| < 1e-10` per 100 face; real Treasury new-issue repricing diff `< 0.001` per 100.
- `dirty == clean + accrued` across cum- and ex-dividend windows; par bonds reprice to `100.0` (`< 1e-10`).
- Monotone price-yield, positive convexity, finite-difference risk parity, and bit-identical permutation determinism.
- Edge cases: leap boundaries, Feb-EOM `30/360`, ICMA long stubs, off-cycle amortization, callable `YTW < YTM`, puttable `YTP > YTM`.

### 6. Empirical Benchmarks & Performance Metrics
*Baseline & Environment:* Python 3.13.7, NumPy 2.2.6, Docker `python:3.13.7-slim` (Linux x64). Real dataset: 475 U.S. Treasury auctions (301 active CUSIPs) & `2026-12-03` Treasury Par Curve (`1M–30Y`). Stress portfolios scale real Treasury term sheets with randomized conventions.

- **Real Treasury Repricing:** 157 new Notes/Bonds max diff `0.000925` per 100 face; 432 Notes/Bonds median diff `0.00051`.
- **Sample Oracle Parity:** Max discrepancy vs. 28-digit `Decimal` oracle `2.40e-13`.
- **10k Stress Batch (CLI):** Compile `1.60s`, price p50 `7.25 ms` (`1.38M bonds/s`, `17.74M CFs/s`), YTM solve `42.98 ms` (`5.52e-15` max err).
- **100k Stress Scaling (Docker):** `100,000` bonds (`1,694,890` CFs) priced at `50.54 ms` p50 (`1.98M bonds/s`, `33.53M CFs/s`), `1.31s` YTM solve (`2.87e-15` err).

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-off:** Python/`Decimal` schedule compilation trades one-time setup (`~0.16–0.29 ms/bond`) for sub-60ms repeated mark-to-market repricing at 100k scale.
- **10× Bottleneck & Remediation:** At 100k bonds, `compile_portfolio` dominates runtime (`~28.8s` vs. `0.05s` pricing). Remediation: cache compiled CSR arrays across market ticks, shard compilation across worker processes, or compile schedule generation in Cython/Rust.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Antigravity (Gemini 4 Hydrogen High) for architecture, data integration, and test design.
- **Diagnosed Bugs:**
  1. *Logistic Inverse Sign Flip:* Initial `DemandCurve.clearing_price` subtracted $\frac{1}{k}\ln(Q_{\max}/Q - 1)$ instead of adding, inverting demand slope (`115.23 > 99.98`); caught by monotonicity tests and fixed algebraically.
  2. *`ACT/ACT ICMA` & Option Schedule Bugs:* Multi-year ICMA discounting used single-period reference dates (`99.92` vs. `100.0`), fixed via period-by-period accumulation; PCHIP bootstrapping shifted earlier slopes, fixed via fixed-point refinement; off-cycle callable slicing regenerated dates backward, fixed via schedule slicing.
  3. *Container Dependency Pin:* `docker run` with `--no-deps` surfaced missing `Pygments==2.19.2` for `pytest`; added exact pin and verified via `pip check`.
