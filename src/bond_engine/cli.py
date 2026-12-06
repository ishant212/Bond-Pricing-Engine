"""One-command CLI executing real U.S. Treasury evaluation, invariants, and stress benchmarks."""

from __future__ import annotations

import json
import time
from datetime import date
from decimal import Decimal

import numpy as np

from bond_engine.batch import (
    compile_portfolio,
    price_batch_from_curve,
    price_batch_from_yields,
    solve_ytm_batch,
)
from bond_engine.data_loader import (
    TreasuryAuctionRecord,
    load_treasury_par_curve,
    load_treasury_securities,
)
from bond_engine.elasticity import evaluate_market_clearing
from bond_engine.market_data import YieldCurve
from bond_engine.models import (
    AmortizationRule,
    BondSpec,
    BondType,
    CallPutOption,
    DayCountConvention,
    DemandCurveSpec,
    Frequency,
    InterpolationMethod,
    StepCouponRule,
    StubType,
)
from bond_engine.oracle import price_from_yield_decimal
from bond_engine.pricing import evaluate_bond, price_from_yield


def build_structured_feature_showcase() -> list[BondSpec]:
    """Supplementary structured fixed-income instruments beyond vanilla Treasuries."""
    return [
        BondSpec(
            bond_id="YUBI-NCD-STEP-2029",
            issue_date=date(2025, 1, 31),
            maturity_date=date(2029, 7, 31),
            face_value=1000.0,
            coupon_rate=0.0875,
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F,
            stub_type=StubType.SHORT_FIRST,
            end_of_month=True,
            ex_dividend_days=5,
            calendar_name="IN_MUMBAI",
            bond_type=BondType.STEP_UP,
            step_schedule=(
                StepCouponRule(effective_date=date(2027, 1, 31), annual_rate=0.0950),
            ),
        ),
        BondSpec(
            bond_id="INFRA-AMORT-2030",
            issue_date=date(2024, 6, 1),
            maturity_date=date(2030, 6, 1),
            face_value=1000.0,
            coupon_rate=0.0920,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ISDA,
            calendar_name="IN_MUMBAI",
            bond_type=BondType.AMORTIZING,
            amortization_schedule=(
                AmortizationRule(payment_date=date(2027, 6, 1), principal_fraction=0.25),
                AmortizationRule(payment_date=date(2028, 6, 1), principal_fraction=0.25),
                AmortizationRule(payment_date=date(2029, 6, 1), principal_fraction=0.25),
            ),
        ),
        BondSpec(
            bond_id="CORP-CALLABLE-2031",
            issue_date=date(2024, 3, 15),
            maturity_date=date(2031, 3, 15),
            face_value=100.0,
            coupon_rate=0.0840,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            bond_type=BondType.CALLABLE,
            options=(
                CallPutOption(option_date=date(2028, 3, 15), strike_price=101.5, option_type="CALL"),
                CallPutOption(option_date=date(2029, 3, 15), strike_price=100.5, option_type="CALL"),
            ),
        ),
        BondSpec(
            bond_id="FRN-FLOAT-2030",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2030, 6, 15),
            face_value=100.0,
            coupon_rate=0.0450,
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_360,
            bond_type=BondType.FLOATING,
            floating_spread=0.0125,
            floating_floor=0.0400,
            floating_cap=0.1100,
            reference_rate=0.0470,
        ),
        BondSpec(
            bond_id="CORP-PUTTABLE-2031",
            issue_date=date(2024, 9, 15),
            maturity_date=date(2031, 9, 15),
            face_value=100.0,
            coupon_rate=0.0400,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            bond_type=BondType.PUTTABLE,
            options=(
                CallPutOption(option_date=date(2029, 9, 15), strike_price=100.0, option_type="PUT"),
            ),
        ),
    ]


def generate_synthetic_stress_portfolio(
    count: int,
    seed: int = 42,
    base_records: list[TreasuryAuctionRecord] | None = None,
) -> tuple[list[BondSpec], np.ndarray]:
    """Generate `count` stress bonds bootstrapped from real Treasury term sheets (or synthetic fallback)."""
    rng = np.random.default_rng(seed)

    if base_records is None:
        try:
            base_records = load_treasury_securities(settlement_date=date(2026, 12, 7), deduplicate_cusip=True)
        except FileNotFoundError:
            base_records = []

    if base_records:
        day_counts = list(DayCountConvention)
        specs: list[BondSpec] = []
        yields = rng.uniform(0.030, 0.085, size=count)
        num_base = len(base_records)
        for i in range(count):
            rec = base_records[i % num_base]
            dc = day_counts[int(rng.integers(0, len(day_counts)))] if rec.spec.bond_type != BondType.ZERO_COUPON else rec.spec.day_count
            specs.append(
                rec.spec.model_copy(
                    update={
                        "bond_id": f"{rec.cusip}-STRESS-{i:06d}",
                        "day_count": dc,
                    }
                )
            )
        return specs, yields

    # Fallback if invoked standalone without data/ directory
    day_counts = list(DayCountConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]
    stubs = list(StubType)
    specs = []
    yields = rng.uniform(0.035, 0.14, size=count)
    for i in range(count):
        issue_year = int(rng.integers(2020, 2026))
        issue_month = int(rng.integers(1, 13))
        issue_day = int(rng.integers(1, 28))
        min_tenor = max(2, 2027 - issue_year)
        tenor_years = int(rng.integers(min_tenor, min_tenor + 14))
        specs.append(
            BondSpec(
                bond_id=f"SYNTH-{i:06d}",
                issue_date=date(issue_year, issue_month, issue_day),
                maturity_date=date(issue_year + tenor_years, issue_month, issue_day),
                face_value=100.0,
                coupon_rate=float(round(rng.uniform(0.03, 0.12), 4)),
                frequency=freqs[int(rng.integers(0, len(freqs)))],
                day_count=day_counts[int(rng.integers(0, len(day_counts)))],
                stub_type=stubs[int(rng.integers(0, len(stubs)))],
                calendar_name="IN_MUMBAI",
            )
        )
    return specs, yields


def _evaluate_treasury_auction_repricing(records: list[TreasuryAuctionRecord]) -> dict:
    """Validate engine against real U.S. Treasury auction prices at original auction settlement."""
    note_bond_diffs: list[float] = []
    new_issue_diffs: list[float] = []
    sample_matches: list[dict] = []

    for rec in records:
        if rec.security_type not in ("Note", "Bond") or rec.published_high_yield is None:
            continue
        _, calc_clean, _ = price_from_yield(
            rec.spec,
            rec.auction_issue_date,
            rec.published_high_yield,
        )
        diff = abs(calc_clean - rec.published_price_per100)
        note_bond_diffs.append(diff)
        if rec.dated_date == rec.auction_issue_date:
            new_issue_diffs.append(diff)
        if len(sample_matches) < 5:
            sample_matches.append(
                {
                    "cusip": rec.cusip,
                    "type": rec.security_type,
                    "auction_date": rec.auction_issue_date.isoformat(),
                    "maturity": rec.spec.maturity_date.isoformat(),
                    "coupon_pct": round(rec.spec.coupon_rate * 100.0, 3),
                    "high_yield_pct": round(rec.published_high_yield * 100.0, 3),
                    "treasury_px": round(rec.published_price_per100, 6),
                    "engine_clean_px": round(calc_clean, 6),
                    "abs_diff": round(diff, 6),
                }
            )

    return {
        "notes_and_bonds_checked": len(note_bond_diffs),
        "new_issues_checked": len(new_issue_diffs),
        "new_issue_max_diff": float(max(new_issue_diffs)) if new_issue_diffs else 0.0,
        "all_issues_median_diff": float(np.median(note_bond_diffs)) if note_bond_diffs else 0.0,
        "sample_auction_checks": sample_matches,
    }


def run_end_to_end(stress_count: int = 10_000) -> dict:
    """Execute real U.S. Treasury dataset evaluation, elasticity clearing, and stress benchmark."""
    settlement = date(2026, 12, 7)

    # 1. Load and bootstrap real U.S. Treasury Daily Par Yield Curve
    curve_date, par_quotes = load_treasury_par_curve()
    curve = YieldCurve.bootstrap_par_curve(par_quotes, interpolation=InterpolationMethod.MONOTONE_CUBIC)

    # 2. Load real U.S. Treasury auction dataset (Notes, Bonds, Bills)
    all_records = load_treasury_securities(settlement_date=settlement, deduplicate_cusip=False)
    unique_records = load_treasury_securities(settlement_date=settlement, deduplicate_cusip=True)

    auction_repricing = _evaluate_treasury_auction_repricing(all_records)

    # 3. Mark-to-market live unique Treasury portfolio on the bootstrapped Treasury curve
    unique_specs = [r.spec for r in unique_records]
    treasury_compiled = compile_portfolio(unique_specs, settlement)
    t_dirty, t_clean, t_ai = price_batch_from_curve(treasury_compiled, curve)
    t_ytms = solve_ytm_batch(treasury_compiled, t_clean, is_clean=True)

    # Spot-check representative live Treasuries + structured instruments with Decimal Oracle
    max_oracle_diff = Decimal(0)
    representative_reports = []
    # Pick 1 Bill, 1 Note, 1 Bond from real Treasury data
    picked_types: set[str] = set()
    for rec in unique_records:
        if rec.security_type in picked_types:
            continue
        picked_types.add(rec.security_type)
        res = evaluate_bond(rec.spec, settlement, curve=curve, verify_with_oracle=True)
        assert res.oracle_clean_decimal is not None
        diff = abs(Decimal(str(res.clean_price)) - res.oracle_clean_decimal)
        max_oracle_diff = max(max_oracle_diff, diff)
        representative_reports.append(
            {
                "bond_id": res.bond_id,
                "category": f"US_TREASURY_{rec.security_type.upper()}",
                "clean_price": round(res.clean_price, 6),
                "dirty_price": round(res.dirty_price, 6),
                "accrued_interest": round(res.accrued_interest, 6),
                "ytm_pct": round(res.ytm * 100.0, 4),
                "ytw_pct": None,
                "ytp_pct": None,
                "mod_duration": round(res.risk.modified_duration, 4),
                "convexity": round(res.risk.convexity, 4),
                "dv01": round(res.risk.dv01, 6),
            }
        )
        if len(picked_types) == 3:
            break

    for spec in build_structured_feature_showcase():
        res = evaluate_bond(spec, settlement, curve=curve, verify_with_oracle=True)
        assert res.oracle_clean_decimal is not None
        diff = abs(Decimal(str(res.clean_price)) - res.oracle_clean_decimal)
        max_oracle_diff = max(max_oracle_diff, diff)
        representative_reports.append(
            {
                "bond_id": res.bond_id,
                "category": f"STRUCTURED_{spec.bond_type.value}",
                "clean_price": round(res.clean_price, 6),
                "dirty_price": round(res.dirty_price, 6),
                "accrued_interest": round(res.accrued_interest, 6),
                "ytm_pct": round(res.ytm * 100.0, 4),
                "ytw_pct": round(res.yield_to_worst * 100.0, 4) if res.yield_to_worst is not None else None,
                "ytp_pct": round(res.yield_to_put * 100.0, 4) if res.yield_to_put is not None else None,
                "mod_duration": round(res.risk.modified_duration, 4),
                "convexity": round(res.risk.convexity, 4),
                "dv01": round(res.risk.dv01, 6),
            }
        )

    # 4. Price elasticity of demand clearing on a real U.S. Treasury Note
    note_rec = next(r for r in unique_records if r.security_type == "Note")
    note_eval = evaluate_bond(note_rec.spec, settlement, curve=curve)
    demand = DemandCurveSpec(
        model_type="LOGISTIC",
        reference_price=note_eval.clean_price,
        reference_quantity=500.0,
        max_quantity=1200.0,
        slope_steepness=0.25,
    )
    elasticity_out = evaluate_market_clearing(
        note_rec.spec,
        settlement,
        fair_yield=note_eval.ytm,
        demand_spec=demand,
        target_quantity=850.0,
    )

    # 5. High-throughput stress benchmark seeded from real Treasury securities
    stress_specs, stress_yields = generate_synthetic_stress_portfolio(
        stress_count,
        base_records=unique_records,
    )
    t_compile_0 = time.perf_counter()
    compiled = compile_portfolio(stress_specs, settlement)
    t_compile = time.perf_counter() - t_compile_0

    pass_latencies_ms: list[float] = []
    batch_res = None
    for _ in range(20):
        t0 = time.perf_counter()
        batch_res = price_batch_from_yields(compiled, stress_yields)
        pass_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    assert batch_res is not None
    t_ytm_0 = time.perf_counter()
    solved_y = solve_ytm_batch(compiled, batch_res.clean_prices, is_clean=True)
    t_ytm_ms = (time.perf_counter() - t_ytm_0) * 1000.0
    ytm_roundtrip_err = float(np.max(np.abs(solved_y - stress_yields)))

    t_curve_0 = time.perf_counter()
    _ = price_batch_from_curve(compiled, curve)
    t_curve_ms = (time.perf_counter() - t_curve_0) * 1000.0

    stress_oracle_max_err = 0.0
    for idx in range(min(50, compiled.num_bonds)):
        od, _, _ = price_from_yield_decimal(compiled.specs[idx], settlement, float(stress_yields[idx]))
        stress_oracle_max_err = max(stress_oracle_max_err, abs(float(batch_res.dirty_prices[idx]) - float(od)))

    p50_ms = float(np.percentile(pass_latencies_ms, 50))
    p95_ms = float(np.percentile(pass_latencies_ms, 95))
    p99_ms = float(np.percentile(pass_latencies_ms, 99))

    return {
        "dataset": {
            "source": "U.S. Treasury Fiscal Data API & Daily Par Yield Curve",
            "curve_date": curve_date.isoformat(),
            "settlement_date": settlement.isoformat(),
            "total_auction_records": len(all_records),
            "unique_active_cusips": treasury_compiled.num_bonds,
            "live_portfolio_mean_clean_px": round(float(np.mean(t_clean)), 4),
            "live_portfolio_mean_ytm_pct": round(float(np.mean(t_ytms) * 100.0), 4),
        },
        "treasury_auction_repricing": auction_repricing,
        "representative_valuations": representative_reports,
        "sample_max_oracle_diff": float(max_oracle_diff),
        "elasticity_clearing": {
            "bond_id": note_rec.spec.bond_id,
            "fair_clean_price": round(elasticity_out.fair_price, 6),
            "fair_yield_pct": round(elasticity_out.fair_yield * 100.0, 4),
            "target_quantity": elasticity_out.target_quantity,
            "clearing_price": round(elasticity_out.clearing_price, 6),
            "clearing_yield_pct": round(elasticity_out.clearing_yield * 100.0, 4),
            "liquidity_concession_bps": round(elasticity_out.liquidity_concession_bps, 2),
            "point_price_elasticity": round(elasticity_out.point_price_elasticity, 4),
            "point_yield_elasticity": round(elasticity_out.point_yield_elasticity, 4),
            "proceeds_optimal_price": round(elasticity_out.proceeds_optimal_price, 6),
        },
        "stress_benchmark": {
            "num_bonds": compiled.num_bonds,
            "num_cashflows": compiled.num_cashflows,
            "compile_time_s": round(t_compile, 4),
            "batch_price_p50_ms": round(p50_ms, 3),
            "batch_price_p95_ms": round(p95_ms, 3),
            "batch_price_p99_ms": round(p99_ms, 3),
            "throughput_bonds_per_sec": round(compiled.num_bonds / (p50_ms / 1000.0), 1),
            "throughput_cashflows_per_sec": round(compiled.num_cashflows / (p50_ms / 1000.0), 1),
            "curve_price_ms": round(t_curve_ms, 3),
            "batch_ytm_solve_ms": round(t_ytm_ms, 3),
            "ytm_roundtrip_max_err": ytm_roundtrip_err,
            "oracle_spot_check_max_err": stress_oracle_max_err,
        },
    }


def main() -> None:
    report = run_end_to_end(stress_count=10_000)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
