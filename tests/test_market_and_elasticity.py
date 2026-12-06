"""Tests for yield curve bootstrapping, Z-spreads, KRD, and price elasticity of demand."""

from datetime import date

import numpy as np

from bond_engine.elasticity import DemandCurve, evaluate_market_clearing
from bond_engine.market_data import ParInstrument, YieldCurve
from bond_engine.models import (
    BondSpec,
    BondType,
    DayCountConvention,
    DemandCurveSpec,
    Frequency,
    InterpolationMethod,
)
from bond_engine.pricing import (
    compute_risk_metrics,
    evaluate_bond,
    price_from_curve,
    price_from_yield,
    solve_z_spread,
)


def _sample_par_instruments() -> list[ParInstrument]:
    return [
        ParInstrument(0.25, 0.0620, frequency=0),
        ParInstrument(0.50, 0.0640, frequency=0),
        ParInstrument(1.00, 0.0660, frequency=2),
        ParInstrument(2.00, 0.0680, frequency=2),
        ParInstrument(3.00, 0.0695, frequency=2),
        ParInstrument(5.00, 0.0715, frequency=2),
        ParInstrument(10.0, 0.0740, frequency=2),
    ]


def test_curve_bootstrapping_par_repricing_and_df_monotonicity() -> None:
    instruments = _sample_par_instruments()
    t_grid = np.linspace(0.05, 10.0, 100)

    for interp in InterpolationMethod:
        curve = YieldCurve.bootstrap_par_curve(instruments, interpolation=interp)
        dfs = curve.discount_factors(t_grid)
        # Arbitrage-free discount factor invariants
        assert np.all(dfs > 0.0) and np.all(dfs <= 1.0)
        assert np.all(np.diff(dfs) <= 1e-12)

        # Every par coupon bond must reprice exactly to 100.0
        for inst in instruments:
            if inst.frequency <= 0:
                df_t = curve.discount_factor(inst.tenor_years)
                expected_df = 1.0 / (1.0 + inst.par_rate * inst.tenor_years)
                assert abs(df_t - expected_df) < 1e-12
            else:
                n_p = round(inst.tenor_years * inst.frequency)
                dt = 1.0 / inst.frequency
                times = np.array([k * dt for k in range(1, n_p + 1)])
                cpn = (inst.par_rate / inst.frequency) * 100.0
                cfs = np.full(n_p, cpn)
                cfs[-1] += 100.0
                pv = float(np.sum(cfs * curve.discount_factors(times)))
                assert abs(pv - 100.0) < 1e-10


def test_z_spread_roundtrip_and_krd_sum_invariant() -> None:
    settlement = date(2026, 12, 7)
    curve = YieldCurve.bootstrap_par_curve(
        _sample_par_instruments(),
        interpolation=InterpolationMethod.MONOTONE_CUBIC,
    )
    spec = BondSpec(
        bond_id="ZSPREAD-KRD",
        issue_date=date(2024, 12, 7),
        maturity_date=date(2032, 12, 7),
        face_value=100.0,
        coupon_rate=0.078,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    true_z = 0.0145  # +145 bps credit spread
    dirty, clean, _ = price_from_curve(spec, settlement, curve, z_spread=true_z)
    solved_z = solve_z_spread(spec, settlement, curve, clean, is_clean=True)
    assert abs(solved_z - true_z) < 1e-11

    risk = compute_risk_metrics(spec, settlement, 0.085, curve=curve, z_spread=true_z)
    assert risk.effective_duration is not None
    assert risk.key_rate_durations is not None
    # Key Rate Durations form a partition of unity across the curve -> sum ~= effective duration
    krd_sum = sum(risk.key_rate_durations.values())
    assert abs(krd_sum - risk.effective_duration) < 0.05


def test_elasticity_models_monotonicity_and_chain_rule() -> None:
    settlement = date(2026, 12, 7)
    spec = BondSpec(
        bond_id="ELAST-BOND",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=100.0,
        coupon_rate=0.085,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    fair_y = 0.085
    _, fair_clean, _ = price_from_yield(spec, settlement, fair_y)

    # 1. Constant Elasticity model
    ce_spec = DemandCurveSpec(
        model_type="CONSTANT_ELASTICITY",
        reference_price=fair_clean,
        reference_quantity=100.0,
        elasticity=-3.0,
    )
    res_small = evaluate_market_clearing(spec, settlement, fair_y, ce_spec, target_quantity=80.0)
    res_large = evaluate_market_clearing(spec, settlement, fair_y, ce_spec, target_quantity=150.0)

    # Larger supply requires lower clearing price & higher clearing yield
    assert res_large.clearing_price < res_small.clearing_price
    assert res_large.clearing_yield > res_small.clearing_yield
    assert abs(res_large.point_price_elasticity - (-3.0)) < 1e-12

    # Numerical finite-difference verification of yield elasticity identity
    ce_curve = DemandCurve(ce_spec)
    dy = 1e-5
    y_star = res_large.clearing_yield
    q_star = ce_curve.quantity_at_price(res_large.clearing_price)
    q_y_up = ce_curve.quantity_at_price(price_from_yield(spec, settlement, y_star + dy)[1])
    q_y_dn = ce_curve.quantity_at_price(price_from_yield(spec, settlement, y_star - dy)[1])
    fd_eps_y = (y_star / q_star) * (q_y_up - q_y_dn) / (2.0 * dy)
    assert abs(res_large.point_yield_elasticity - fd_eps_y) < 1e-3

    # 2. Logistic & Piecewise models
    log_spec = DemandCurveSpec(
        model_type="LOGISTIC",
        reference_price=fair_clean,
        reference_quantity=500.0,
        max_quantity=1200.0,
        slope_steepness=0.05,
    )
    log_res = evaluate_market_clearing(spec, settlement, fair_y, log_spec, target_quantity=900.0)
    assert log_res.clearing_price < fair_clean
    assert abs(DemandCurve(log_spec).quantity_at_price(log_res.clearing_price) - 900.0) < 1e-9
    assert log_res.proceeds_optimal_price * log_res.proceeds_optimal_quantity >= (
        log_res.clearing_price * log_res.filled_quantity - 1e-6
    )

    book_spec = DemandCurveSpec(
        model_type="PIECEWISE",
        reference_price=fair_clean,
        reference_quantity=300.0,
        order_book=((101.0, 100.0), (100.0, 200.0), (99.0, 300.0), (97.5, 400.0)),
    )
    book_res = evaluate_market_clearing(spec, settlement, fair_y, book_spec, target_quantity=450.0)
    assert 99.0 <= book_res.clearing_price <= 100.0
    assert book_res.point_price_elasticity < 0.0

    # 3. Face-value=1000 unit consistency between expected_proceeds and maximize_proceeds
    ncd_1000 = spec.model_copy(update={"face_value": 1000.0})
    _, fair_1000, _ = price_from_yield(ncd_1000, settlement, fair_y)
    log_1000 = DemandCurveSpec(
        model_type="LOGISTIC",
        reference_price=fair_1000,
        reference_quantity=500.0,
        max_quantity=1200.0,
        slope_steepness=0.04,
    )
    res_1000 = evaluate_market_clearing(ncd_1000, settlement, fair_y, log_1000, target_quantity=850.0)
    assert abs(res_1000.expected_proceeds - (res_1000.clearing_price * res_1000.filled_quantity)) < 1e-6


def test_floating_rate_curve_projection_and_oracle_parity() -> None:
    settlement = date(2026, 12, 7)
    curve = YieldCurve.bootstrap_par_curve(
        _sample_par_instruments(),
        interpolation=InterpolationMethod.MONOTONE_CUBIC,
    )
    frn = BondSpec(
        bond_id="FRN-CURVE",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2030, 6, 15),
        face_value=100.0,
        coupon_rate=0.0,
        frequency=Frequency.QUARTERLY,
        day_count=DayCountConvention.ACT_360,
        bond_type=BondType.FLOATING,
        floating_spread=0.0100,
        floating_floor=0.0400,
        floating_cap=0.1200,
        reference_rate=0.0650,
    )
    res = evaluate_bond(frn, settlement, curve=curve, z_spread=0.0050, verify_with_oracle=True)
    assert res.oracle_clean_decimal is not None
    assert abs(float(res.oracle_clean_decimal) - res.clean_price) < 1e-11
    # Floating-rate note re-resets along the curve -> effective duration stays near time to next reset (~0.25-0.5Y),
    # far below fixed-rate maturity duration (~3.2Y).
    assert res.risk.effective_duration is not None
    assert res.risk.effective_duration < 0.75
