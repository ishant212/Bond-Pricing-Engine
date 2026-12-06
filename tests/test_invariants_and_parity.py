"""Empirical proof of core pricing, solver, risk, and concurrency invariants."""

from datetime import date
from decimal import Decimal

import numpy as np

from bond_engine.batch import compile_portfolio, price_batch_from_yields, solve_ytm_batch
from bond_engine.models import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    CallPutOption,
    DayCountConvention,
    Frequency,
    StubType,
)
from bond_engine.oracle import price_from_yield_decimal
from bond_engine.pricing import (
    compute_risk_metrics,
    compute_yield_to_put,
    compute_yield_to_worst,
    price_from_yield,
    solve_ytm,
)


def _make_random_bonds(count: int, seed: int = 123) -> tuple[list[BondSpec], np.ndarray]:
    rng = np.random.default_rng(seed)
    dcs = list(DayCountConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    stubs = list(StubType)
    specs: list[BondSpec] = []
    yields = rng.uniform(-0.015, 0.25, size=count)

    for i in range(count):
        iy = int(rng.integers(2022, 2026))
        im = int(rng.integers(1, 13))
        id_day = int(rng.integers(1, 28))
        # Ensure every synthetic bond matures strictly after 2026-12-07 settlement.
        min_tenor = max(2, 2027 - iy)
        tenor = int(rng.integers(min_tenor, min_tenor + 10))
        specs.append(
            BondSpec(
                bond_id=f"INV-{i:04d}",
                issue_date=date(iy, im, id_day),
                maturity_date=date(iy + tenor, im, id_day),
                face_value=float(rng.choice([100.0, 1000.0])),
                coupon_rate=float(round(rng.uniform(0.0, 0.14), 4)),
                frequency=freqs[int(rng.integers(0, len(freqs)))],
                day_count=dcs[int(rng.integers(0, len(dcs)))],
                stub_type=stubs[int(rng.integers(0, len(stubs)))],
                ex_dividend_days=int(rng.choice([0, 5])),
                calendar_name="IN_MUMBAI",
            )
        )
    return specs, yields


def test_decimal_oracle_parity_and_clean_dirty_identity() -> None:
    settlement = date(2026, 12, 7)
    specs, yields = _make_random_bonds(60, seed=7)
    compiled = compile_portfolio(specs, settlement)
    batch = price_batch_from_yields(compiled, yields)

    for idx, spec in enumerate(compiled.specs):
        y = float(yields[idx])
        s_dirty, s_clean, s_ai = price_from_yield(spec, settlement, y)
        o_dirty, o_clean, o_ai = price_from_yield_decimal(spec, settlement, y)

        # Clean + Accrued == Dirty invariant
        assert abs((s_clean + s_ai) - s_dirty) < 1e-12
        assert abs((batch.clean_prices[idx] + batch.accrued_interests[idx]) - batch.dirty_prices[idx]) < 1e-12

        # Exact parity between vectorized float64 batch and 28-digit Decimal oracle
        tol = 1e-10 * (spec.face_value / 100.0)
        assert abs(Decimal(str(batch.dirty_prices[idx])) - o_dirty) < Decimal(str(tol))
        assert abs(Decimal(str(batch.clean_prices[idx])) - o_clean) < Decimal(str(tol))
        assert abs(Decimal(str(s_dirty)) - o_dirty) < Decimal(str(tol))


def test_par_bond_identity_on_coupon_date() -> None:
    issue = date(2025, 6, 15)
    settle = date(2026, 6, 15)
    spec = BondSpec(
        bond_id="PAR-IDENTITY",
        issue_date=issue,
        maturity_date=date(2030, 6, 15),
        face_value=100.0,
        coupon_rate=0.075,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    dirty, clean, accrued = price_from_yield(spec, settle, 0.075)
    assert abs(accrued) < 1e-12
    assert abs(clean - 100.0) < 1e-11
    assert abs(dirty - 100.0) < 1e-11


def test_ytm_roundtrip_across_extreme_yield_regimes() -> None:
    settlement = date(2026, 12, 7)
    spec = BondSpec(
        bond_id="EXTREME-YTM",
        issue_date=date(2024, 3, 10),
        maturity_date=date(2031, 3, 10),
        face_value=100.0,
        coupon_rate=0.065,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    extreme_yields = [-0.02, -0.005, 0.0, 0.0001, 0.075, 0.35, 1.15]
    for y_true in extreme_yields:
        dirty, clean, _ = price_from_yield(spec, settlement, y_true)
        y_solved = solve_ytm(spec, settlement, clean, is_clean=True)
        assert abs(y_solved - y_true) < 1e-11
        dirty_rt, _, _ = price_from_yield(spec, settlement, y_solved)
        assert abs(dirty_rt - dirty) < 1e-10


def test_monotonicity_convexity_and_risk_finite_diff_parity() -> None:
    settlement = date(2026, 12, 7)
    spec = BondSpec(
        bond_id="RISK-CHECK",
        issue_date=date(2024, 5, 1),
        maturity_date=date(2034, 5, 1),
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    y_grid = np.linspace(-0.01, 0.25, 15)
    prices = [price_from_yield(spec, settlement, float(y))[0] for y in y_grid]
    # Strict monotonic decreasing price with respect to yield
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    # Analytical duration & convexity vs central finite difference
    y0 = 0.0825
    dy = 1e-5
    p0 = price_from_yield(spec, settlement, y0)[0]
    p_up = price_from_yield(spec, settlement, y0 + dy)[0]
    p_dn = price_from_yield(spec, settlement, y0 - dy)[0]
    fd_mod_dur = (p_dn - p_up) / (2.0 * p0 * dy)
    fd_conv = (p_dn + p_up - 2.0 * p0) / (p0 * dy * dy)

    risk = compute_risk_metrics(spec, settlement, y0)
    assert risk.convexity > 0.0
    assert abs(risk.modified_duration - fd_mod_dur) < 1e-6
    assert abs(risk.convexity - fd_conv) < 1e-4
    assert abs(risk.dv01 - risk.modified_duration * p0 * 1e-4) < 1e-9


def test_batch_permutation_invariance_and_ytm_batch_parity() -> None:
    settlement = date(2026, 12, 7)
    specs, yields = _make_random_bonds(200, seed=99)

    c1 = compile_portfolio(specs, settlement)
    r1 = price_batch_from_yields(c1, yields)
    y_solved = solve_ytm_batch(c1, r1.clean_prices, is_clean=True)
    assert np.max(np.abs(y_solved - yields)) < 1e-10

    # Shuffled input permutation must produce identical per-bond values
    perm = np.random.default_rng(11).permutation(len(specs))
    specs_perm = [specs[i] for i in perm]
    yields_perm = yields[perm]
    c2 = compile_portfolio(specs_perm, settlement)
    r2 = price_batch_from_yields(c2, yields_perm)

    inv_perm = np.argsort(perm)
    assert np.max(np.abs(r2.dirty_prices[inv_perm] - r1.dirty_prices)) < 1e-13
    assert np.max(np.abs(r2.clean_prices[inv_perm] - r1.clean_prices)) < 1e-13


def test_callable_yield_to_worst_invariant() -> None:
    settlement = date(2026, 12, 7)
    callable_spec = BondSpec(
        bond_id="CALLABLE-YTW",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2032, 1, 15),
        face_value=100.0,
        coupon_rate=0.095,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        bond_type=BondType.CALLABLE,
        options=(
            CallPutOption(option_date=date(2028, 1, 15), strike_price=101.0, option_type="CALL"),
            CallPutOption(option_date=date(2030, 1, 15), strike_price=100.0, option_type="CALL"),
        ),
    )
    # High clean price (108.0) makes early call at 101.0 painful => YTW < YTM
    ytm = solve_ytm(callable_spec, settlement, 108.0, is_clean=True)
    ytw = compute_yield_to_worst(callable_spec, settlement, 108.0, is_clean=True)
    assert ytw < ytm

    # Off-cycle call & puttable bond slicing invariants
    off_cycle_call = callable_spec.model_copy(
        update={
            "options": (CallPutOption(option_date=date(2028, 4, 15), strike_price=101.0, option_type="CALL"),),
        }
    )
    ytw_off = compute_yield_to_worst(off_cycle_call, settlement, 108.0, is_clean=True)
    assert ytw_off < ytm

    puttable_spec = BondSpec(
        bond_id="PUTTABLE-YTP",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2032, 1, 15),
        face_value=100.0,
        coupon_rate=0.055,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        bond_type=BondType.PUTTABLE,
        options=(
            CallPutOption(option_date=date(2028, 7, 15), strike_price=100.0, option_type="PUT"),
        ),
    )
    # Steep discount (88.0) makes put at 100.0 attractive => YTP > YTM
    ytm_put = solve_ytm(puttable_spec, settlement, 88.0, is_clean=True)
    ytp = compute_yield_to_put(puttable_spec, settlement, 88.0, is_clean=True)
    assert ytp is not None and ytp > ytm_put
