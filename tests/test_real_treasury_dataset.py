"""Validation tests against the bundled real U.S. Treasury auctions and par curve CSVs."""

from datetime import date

import numpy as np

from bond_engine.batch import compile_portfolio, price_batch_from_curve, solve_ytm_batch
from bond_engine.data_loader import load_treasury_par_curve, load_treasury_securities
from bond_engine.market_data import YieldCurve
from bond_engine.models import InterpolationMethod
from bond_engine.pricing import price_from_yield


def test_real_treasury_par_curve_bootstrapping() -> None:
    curve_date, par_quotes = load_treasury_par_curve()
    assert curve_date >= date(2026, 12, 1)
    assert len(par_quotes) >= 12

    curve = YieldCurve.bootstrap_par_curve(par_quotes, interpolation=InterpolationMethod.MONOTONE_CUBIC)
    t_grid = np.linspace(1.0 / 12.0, 30.0, 150)
    dfs = curve.discount_factors(t_grid)
    assert np.all(dfs > 0.0) and np.all(dfs <= 1.0)
    assert np.all(np.diff(dfs) <= 1e-12)

    for inst in par_quotes:
        if inst.frequency <= 0:
            expected_df = 1.0 / (1.0 + inst.par_rate * inst.tenor_years)
            assert abs(curve.discount_factor(inst.tenor_years) - expected_df) < 1e-12
        else:
            n_p = round(inst.tenor_years * inst.frequency)
            dt = 1.0 / inst.frequency
            times = np.array([k * dt for k in range(1, n_p + 1)])
            cpn = (inst.par_rate / inst.frequency) * 100.0
            cfs = np.full(n_p, cpn)
            cfs[-1] += 100.0
            pv = float(np.sum(cfs * curve.discount_factors(times)))
            assert abs(pv - 100.0) < 1e-10


def test_real_treasury_auction_repricing_and_live_batch() -> None:
    settlement = date(2026, 12, 7)
    records = load_treasury_securities(settlement_date=settlement, deduplicate_cusip=False)
    assert len(records) > 100

    # Verify engine clean prices match published U.S. Treasury auction prices at published high_yield.
    new_issue_diffs: list[float] = []
    for rec in records:
        if rec.security_type not in ("Note", "Bond") or rec.published_high_yield is None:
            continue
        if rec.dated_date == rec.auction_issue_date:
            _, calc_clean, _ = price_from_yield(rec.spec, rec.auction_issue_date, rec.published_high_yield)
            new_issue_diffs.append(abs(calc_clean - rec.published_price_per100))

    assert len(new_issue_diffs) >= 10
    # Published Treasury high_yield is rounded to 3 decimal places (0.001%), so clean price tolerance <= 0.015 per 100.
    assert max(new_issue_diffs) < 0.015

    # Mark-to-market entire unique live U.S. Treasury portfolio and verify YTM round-trip.
    unique_records = load_treasury_securities(settlement_date=settlement, deduplicate_cusip=True)
    _, par_quotes = load_treasury_par_curve()
    curve = YieldCurve.bootstrap_par_curve(par_quotes, interpolation=InterpolationMethod.MONOTONE_CUBIC)

    compiled = compile_portfolio([r.spec for r in unique_records], settlement)
    assert compiled.num_bonds == len(unique_records)
    dirty, clean, accrued = price_batch_from_curve(compiled, curve)
    assert np.all(np.isfinite(clean))
    assert np.max(np.abs((clean + accrued) - dirty)) < 1e-12

    ytms = solve_ytm_batch(compiled, clean, is_clean=True)
    assert np.all((ytms > 0.01) & (ytms < 0.12))
