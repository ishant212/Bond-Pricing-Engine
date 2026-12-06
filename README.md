# High-Precision Bond Pricing Engine (Yubi Challenge — Problem 1)

Deterministic, high-throughput fixed-income pricing, risk analytics, and price-elasticity market-clearing engine built in Python.

## Repository Structure

```text
yubi/
├── README.md                  # Execution flow & run commands
├── SUBMISSION.md              # Concise <=800-word technical report
├── Dockerfile                 # Reproducible container definition
├── Makefile                   # Single-command run/test/benchmark targets
├── pyproject.toml             # Package metadata & pinned deps
├── requirements.txt           # Exact == pinned dependency lockfile
├── data/
│   ├── treasury_auctions.csv        # 475 real U.S. Treasury Notes/Bonds/Bills (Fiscal Data API)
│   └── treasury_par_yield_curve.csv # 231 real 2026 U.S. Treasury daily par yield curves
├── scripts/
│   └── fetch_treasury_data.py       # Optional script to refresh data/ from U.S. Treasury feeds
├── benchmarks/
│   └── run_benchmarks.py      # 1k -> 100k multi-scale stress benchmark
├── src/bond_engine/
│   ├── models.py              # Pydantic term-sheet schemas & conventions
│   ├── data_loader.py         # CSV loaders for U.S. Treasury auctions & par curves
│   ├── calendar.py            # Holiday calendars, EOM & business-day rolls
│   ├── daycount.py            # ACT/ACT ISDA & ICMA, ACT/365F, ACT/360, 30/360
│   ├── schedule.py            # Stubs, step-ups, amortization, ex-dividend AI
│   ├── market_data.py         # Par bootstrapping, LOG_LINEAR_DF & PCHIP curves
│   ├── oracle.py              # 28-digit Decimal exact settlement oracle
│   ├── pricing.py             # Safeguarded Newton-Brent YTM/Z-spread & risk
│   ├── batch.py               # Vectorized NumPy CSR batch pricing & YTM solver
│   ├── elasticity.py          # Demand elasticity, clearing price & proceeds opt
│   └── cli.py                 # End-to-end sample + invariant + stress runner
└── tests/
    ├── test_daycount_and_schedule.py
    ├── test_invariants_and_parity.py
    └── test_market_and_elasticity.py
```

## Architectural Execution Flow

1. **Validation & Schedule Compilation:** `BondSpec` validates term sheets (`FIXED`, `ZERO_COUPON`, `STEP_UP`, `AMORTIZING`, `FLOATING`, `CALLABLE`, `PUTTABLE`). `schedule.py` applies holiday calendars, business-day rolls, stub rules, amortization, and ex-dividend cutoffs.
2. **Term-Structure Bootstrapping:** `YieldCurve.bootstrap_par_curve` sequentially bootstraps deposit/par quotes and runs fixed-point spline refinement for arbitrage-free discount factors.
3. **Dual-Precision Pricing & Risk:** `oracle.py` computes 28-digit `Decimal` ground-truth valuations (`ROUND_HALF_EVEN`); `batch.py` flattens schedules into CSR NumPy arrays (`np.add.reduceat`) for ~1M bonds/sec vectorized pricing and batched YTM solving.
4. **Price Elasticity & Clearing:** `elasticity.py` couples bond duration/YTM solvers with Constant-Elasticity, Logistic, and Piecewise order-book demand curves to compute market-clearing price/yield, liquidity concession, and proceeds-optimal allocation.

## One-Command Execution (< 30 seconds)

### Option A: Using Make
```bash
make run
```

### Option B: Using Docker
```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

### Option C: Direct Python (Windows / Linux)
```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH="src"; python -m pytest -v; python -m bond_engine.cli
```

### Multi-Scale Stress Benchmark (1k to 100k bonds)
```bash
PYTHONPATH=src python benchmarks/run_benchmarks.py
```
