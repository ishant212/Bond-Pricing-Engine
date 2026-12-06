"""Multi-scale stress benchmark (1k, 10k, 50k, 100k bonds) for latency & scaling analysis."""

from __future__ import annotations

import json
import time
from datetime import date

import numpy as np

from bond_engine.batch import compile_portfolio, price_batch_from_yields, solve_ytm_batch
from bond_engine.cli import generate_synthetic_stress_portfolio


def benchmark_scale(counts: tuple[int, ...] = (1_000, 10_000, 50_000, 100_000)) -> list[dict]:
    """Measure compile, vectorized batch valuation, and YTM solver scaling across portfolio sizes."""
    settlement = date(2026, 12, 7)
    results = []

    for n in counts:
        specs, yields = generate_synthetic_stress_portfolio(n, seed=42 + n)

        t0 = time.perf_counter()
        compiled = compile_portfolio(specs, settlement)
        compile_s = time.perf_counter() - t0

        latencies_ms = []
        batch_res = None
        for _ in range(10):
            tp0 = time.perf_counter()
            batch_res = price_batch_from_yields(compiled, yields)
            latencies_ms.append((time.perf_counter() - tp0) * 1000.0)

        assert batch_res is not None
        ty0 = time.perf_counter()
        solved = solve_ytm_batch(compiled, batch_res.clean_prices, is_clean=True)
        ytm_ms = (time.perf_counter() - ty0) * 1000.0

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))
        p99 = float(np.percentile(latencies_ms, 99))

        results.append(
            {
                "num_bonds": compiled.num_bonds,
                "num_cashflows": compiled.num_cashflows,
                "compile_s": round(compile_s, 4),
                "price_p50_ms": round(p50, 3),
                "price_p95_ms": round(p95, 3),
                "price_p99_ms": round(p99, 3),
                "bonds_per_sec": round(compiled.num_bonds / (p50 / 1000.0), 1),
                "cashflows_per_sec": round(compiled.num_cashflows / (p50 / 1000.0), 1),
                "ytm_solve_ms": round(ytm_ms, 3),
                "ytm_max_err": float(np.max(np.abs(solved - yields))),
            }
        )

    return results


if __name__ == "__main__":
    print(json.dumps(benchmark_scale(), indent=2))
