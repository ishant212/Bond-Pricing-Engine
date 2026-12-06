"""Core single-bond pricing, safeguarded Newton-Brent solvers, and risk sensitivities."""

from __future__ import annotations

import math
from datetime import date

import numpy as np

from bond_engine.daycount import year_fraction
from bond_engine.market_data import YieldCurve
from bond_engine.models import (
    BondSpec,
    BondType,
    CashFlow,
    Frequency,
    PricingResult,
    RiskMetrics,
)
from bond_engine.oracle import price_from_curve_decimal, price_from_yield_decimal
from bond_engine.schedule import (
    active_cashflow_times,
    compute_accrued_interest_decimal,
    generate_schedule,
    project_floating_forward_rates,
)


def _compounding_freq(spec: BondSpec, compounding_freq: int | None = None) -> int:
    if compounding_freq is not None:
        return compounding_freq
    return spec.frequency.value if spec.frequency != Frequency.AT_MATURITY else 1


def extract_active_cashflows(
    spec: BondSpec,
    settlement_date: date,
    schedule: list[CashFlow] | None = None,
    floating_forward_rates: dict[date, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (times_in_years, cashflow_amounts, accrued_interest) for flows > settlement_date."""
    cfs = schedule if schedule is not None else generate_schedule(
        spec,
        settlement_date=settlement_date,
        floating_forward_rates=floating_forward_rates,
    )
    accrued = float(compute_accrued_interest_decimal(spec, settlement_date, schedule=cfs))

    times: list[float] = []
    amounts: list[float] = []
    for cf, t in active_cashflow_times(spec, settlement_date, cfs):
        amt = cf.principal_amount if cf.is_ex_dividend else cf.total_amount
        if amt == 0.0:
            continue
        times.append(t)
        amounts.append(amt)

    return np.asarray(times, dtype=np.float64), np.asarray(amounts, dtype=np.float64), accrued


def _dirty_and_derivs_from_arrays(
    times: np.ndarray,
    amounts: np.ndarray,
    annual_yield: float,
    m: int,
) -> tuple[float, float, float]:
    """Return (dirty_price, dP/dy, d2P/dy2) under periodic compounding m."""
    if len(times) == 0:
        return 0.0, 0.0, 0.0

    base = 1.0 + annual_yield / m
    if base <= 0.0:
        raise ValueError(f"Non-positive compounding factor for yield={annual_yield}, m={m}")

    n_periods = m * times
    dfs = np.power(base, -n_periods)
    pv = amounts * dfs
    dirty = float(np.sum(pv))
    dp_dy = float(-np.sum(pv * times / base))
    d2p_dy2 = float(np.sum(pv * times * (times + 1.0 / m) / (base * base)))
    return dirty, dp_dy, d2p_dy2


def price_from_yield(
    spec: BondSpec,
    settlement_date: date,
    annual_yield: float,
    compounding_freq: int | None = None,
    schedule: list[CashFlow] | None = None,
) -> tuple[float, float, float]:
    """Return (dirty_price, clean_price, accrued_interest) for a given yield."""
    times, amounts, accrued = extract_active_cashflows(spec, settlement_date, schedule=schedule)
    m = _compounding_freq(spec, compounding_freq)
    dirty, _, _ = _dirty_and_derivs_from_arrays(times, amounts, annual_yield, m)
    return dirty, dirty - accrued, accrued


def _safeguarded_root(
    fn,
    low: float,
    high: float,
    initial_guess: float,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> float:
    """Safeguarded Newton-Raphson with bisection fallback for guaranteed convergence."""
    f_low, _ = fn(low)
    f_high, _ = fn(high)

    # Expand upper/lower bounds dynamically if target price lies outside initial bracket.
    for _ in range(12):
        if f_low * f_high <= 0.0:
            break
        if abs(f_low) < abs(f_high):
            low = max(low - 0.5 * abs(low + 0.99), -0.999)
            f_low, _ = fn(low)
        else:
            high = high * 2.0 + 1.0
            f_high, _ = fn(high)

    if f_low == 0.0:
        return low
    if f_high == 0.0:
        return high
    if f_low * f_high > 0.0:
        raise ValueError("Root not bracketed in safeguarded solver; check cash flows or target price")

    if f_low > 0.0:
        low, high = high, low
        f_low, f_high = f_high, f_low

    x = min(max(initial_guess, min(low, high)), max(low, high))
    if x == low or x == high:
        x = 0.5 * (low + high)

    for _ in range(max_iter):
        fx, dfx = fn(x)
        if abs(fx) <= tol or abs(high - low) <= tol:
            return x

        if fx < 0.0:
            low = x
        else:
            high = x

        newton_step = x - fx / dfx if abs(dfx) > 1e-15 else math.nan
        lo_bound, hi_bound = min(low, high), max(low, high)
        if math.isfinite(newton_step) and lo_bound < newton_step < hi_bound:
            x = newton_step
        else:
            x = 0.5 * (low + high)

    return x


def solve_ytm(
    spec: BondSpec,
    settlement_date: date,
    target_price: float,
    is_clean: bool = True,
    compounding_freq: int | None = None,
    schedule: list[CashFlow] | None = None,
    tol: float = 1e-12,
) -> float:
    """Solve deterministic Yield-to-Maturity (YTM) for a target clean or dirty price."""
    times, amounts, accrued = extract_active_cashflows(spec, settlement_date, schedule=schedule)
    if len(times) == 0:
        raise ValueError("No remaining future cash flows after settlement_date")

    target_dirty = target_price + accrued if is_clean else target_price
    if target_dirty <= 0.0:
        raise ValueError("target dirty price must be strictly positive")

    m = _compounding_freq(spec, compounding_freq)
    low = -0.95 * m if m > 1 else -0.95
    low = max(low, -0.99)
    guess = max(spec.coupon_rate, 0.05)

    def _objective(y: float) -> tuple[float, float]:
        p, dp, _ = _dirty_and_derivs_from_arrays(times, amounts, y, m)
        return p - target_dirty, dp

    return _safeguarded_root(_objective, low=low, high=3.0, initial_guess=guess, tol=tol)


def price_from_curve(
    spec: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    z_spread: float = 0.0,
    schedule: list[CashFlow] | None = None,
) -> tuple[float, float, float]:
    """Price a bond against a YieldCurve plus additive continuous Z-spread."""
    if schedule is None and spec.bond_type == BondType.FLOATING:
        fwds = project_floating_forward_rates(spec, settlement_date, curve)
        schedule = generate_schedule(spec, settlement_date=settlement_date, floating_forward_rates=fwds)
    times, amounts, accrued = extract_active_cashflows(spec, settlement_date, schedule=schedule)
    if len(times) == 0:
        return 0.0, -accrued, accrued

    dfs = curve.discount_factors(times) * np.exp(-z_spread * times)
    dirty = float(np.sum(amounts * dfs))
    return dirty, dirty - accrued, accrued


def solve_z_spread(
    spec: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    target_price: float,
    is_clean: bool = True,
    schedule: list[CashFlow] | None = None,
    tol: float = 1e-12,
) -> float:
    """Solve continuous Z-spread over a YieldCurve matching target clean or dirty price."""
    if schedule is None and spec.bond_type == BondType.FLOATING:
        fwds = project_floating_forward_rates(spec, settlement_date, curve)
        schedule = generate_schedule(spec, settlement_date=settlement_date, floating_forward_rates=fwds)
    times, amounts, accrued = extract_active_cashflows(spec, settlement_date, schedule=schedule)
    if len(times) == 0:
        raise ValueError("No remaining future cash flows after settlement_date")

    target_dirty = target_price + accrued if is_clean else target_price
    base_dfs = curve.discount_factors(times)

    def _objective(z: float) -> tuple[float, float]:
        dfs = base_dfs * np.exp(-z * times)
        pv = amounts * dfs
        p = float(np.sum(pv))
        dp = float(-np.sum(pv * times))
        return p - target_dirty, dp

    return _safeguarded_root(_objective, low=-0.50, high=2.0, initial_guess=0.01, tol=tol)


def _solve_yield_on_option_date(
    spec: BondSpec,
    schedule: list[CashFlow],
    settlement_date: date,
    option_date: date,
    strike_price: float,
    target_price: float,
    is_clean: bool,
    m: int,
    tol: float = 1e-12,
) -> float:
    """Slice original schedule at `option_date` (preserving coupon dates) and solve yield."""
    accrued = float(compute_accrued_interest_decimal(spec, settlement_date, schedule=schedule))
    target_dirty = target_price + accrued if is_clean else target_price

    opt_times: list[float] = []
    opt_amounts: list[float] = []
    for cf, cf_time in active_cashflow_times(spec, settlement_date, schedule):
        if cf.payment_date < option_date:
            amt = cf.principal_amount if cf.is_ex_dividend else cf.total_amount
            if amt != 0.0:
                opt_times.append(cf_time)
                opt_amounts.append(amt)
        elif cf.payment_date == option_date:
            cpn = 0.0 if cf.is_ex_dividend else cf.coupon_amount
            redemption = cf.remaining_notional * (strike_price / 100.0)
            opt_times.append(cf_time)
            opt_amounts.append(cpn + redemption)
            break
        else:
            # Off-cycle exercise date strictly inside (cf.accrual_start, cf.payment_date).
            pro_rata_dcf = year_fraction(
                cf.accrual_start,
                option_date,
                spec.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=spec.frequency,
            )
            pro_rata_cpn = cf.remaining_notional * cf.coupon_rate * pro_rata_dcf
            redemption = cf.remaining_notional * (strike_price / 100.0)
            t_opt = year_fraction(
                settlement_date,
                option_date,
                spec.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=spec.frequency,
            )
            opt_times.append(t_opt)
            opt_amounts.append(pro_rata_cpn + redemption)
            break

    t_arr = np.asarray(opt_times, dtype=np.float64)
    a_arr = np.asarray(opt_amounts, dtype=np.float64)
    low = max(-0.95 * m if m > 1 else -0.95, -0.99)
    guess = max(spec.coupon_rate, 0.05)

    def _objective(y: float) -> tuple[float, float]:
        p, dp, _ = _dirty_and_derivs_from_arrays(t_arr, a_arr, y, m)
        return p - target_dirty, dp

    return _safeguarded_root(_objective, low=low, high=3.0, initial_guess=guess, tol=tol)


def compute_yield_to_worst(
    spec: BondSpec,
    settlement_date: date,
    target_price: float,
    is_clean: bool = True,
    compounding_freq: int | None = None,
    schedule: list[CashFlow] | None = None,
) -> float:
    """Compute Yield-to-Worst across maturity and embedded CALL dates (schedule-sliced)."""
    cfs = schedule if schedule is not None else generate_schedule(spec, settlement_date=settlement_date)
    ytm = solve_ytm(spec, settlement_date, target_price, is_clean=is_clean, compounding_freq=compounding_freq, schedule=cfs)
    m = _compounding_freq(spec, compounding_freq)
    candidates = [ytm]

    for opt in spec.options:
        if opt.option_type != "CALL":
            continue
        if opt.option_date <= settlement_date or opt.option_date >= spec.maturity_date:
            continue
        candidates.append(
            _solve_yield_on_option_date(
                spec, cfs, settlement_date, opt.option_date, opt.strike_price, target_price, is_clean, m
            )
        )

    return min(candidates)


def compute_yield_to_put(
    spec: BondSpec,
    settlement_date: date,
    target_price: float,
    is_clean: bool = True,
    compounding_freq: int | None = None,
    schedule: list[CashFlow] | None = None,
) -> float | None:
    """Compute Yield-to-Put (maximum yield across active PUT dates and YTM), or None if no puts."""
    active_puts = [
        opt for opt in spec.options
        if opt.option_type == "PUT" and settlement_date < opt.option_date < spec.maturity_date
    ]
    if not active_puts:
        return None

    cfs = schedule if schedule is not None else generate_schedule(spec, settlement_date=settlement_date)
    ytm = solve_ytm(spec, settlement_date, target_price, is_clean=is_clean, compounding_freq=compounding_freq, schedule=cfs)
    m = _compounding_freq(spec, compounding_freq)
    candidates = [ytm]
    for opt in active_puts:
        candidates.append(
            _solve_yield_on_option_date(
                spec, cfs, settlement_date, opt.option_date, opt.strike_price, target_price, is_clean, m
            )
        )
    return max(candidates)


def compute_risk_metrics(
    spec: BondSpec,
    settlement_date: date,
    annual_yield: float,
    curve: YieldCurve | None = None,
    z_spread: float = 0.0,
    compounding_freq: int | None = None,
    key_tenors: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
    schedule: list[CashFlow] | None = None,
) -> RiskMetrics:
    """Compute analytical Macaulay/Modified Duration, Convexity, DV01, and optional KRD."""
    times, amounts, _ = extract_active_cashflows(spec, settlement_date, schedule=schedule)
    m = _compounding_freq(spec, compounding_freq)
    dirty, dp_dy, d2p_dy2 = _dirty_and_derivs_from_arrays(times, amounts, annual_yield, m)

    if dirty <= 0.0:
        return RiskMetrics(0.0, 0.0, 0.0, 0.0)

    base = 1.0 + annual_yield / m
    mod_dur = -dp_dy / dirty
    mac_dur = mod_dur * base
    convexity = d2p_dy2 / dirty
    dv01 = abs(dp_dy) * 1e-4

    eff_dur: float | None = None
    eff_conv: float | None = None
    krd_map: dict[float, float] | None = None

    if curve is not None:
        bump_bps = 1.0
        dy = bump_bps * 1e-4
        p0, _, _ = price_from_curve(spec, settlement_date, curve, z_spread=z_spread)
        p_up, _, _ = price_from_curve(spec, settlement_date, curve.parallel_bump(bump_bps), z_spread=z_spread)
        p_dn, _, _ = price_from_curve(spec, settlement_date, curve.parallel_bump(-bump_bps), z_spread=z_spread)

        if p0 > 0.0:
            eff_dur = (p_dn - p_up) / (2.0 * p0 * dy)
            eff_conv = (p_dn + p_up - 2.0 * p0) / (p0 * dy * dy)

            krd_map = {}
            for idx, kt in enumerate(key_tenors):
                left_t = key_tenors[idx - 1] if idx > 0 else None
                right_t = key_tenors[idx + 1] if idx < len(key_tenors) - 1 else None
                c_up = curve.key_rate_bump(kt, bump_bps, left_tenor=left_t, right_tenor=right_t)
                c_dn = curve.key_rate_bump(kt, -bump_bps, left_tenor=left_t, right_tenor=right_t)
                kp_up, _, _ = price_from_curve(spec, settlement_date, c_up, z_spread=z_spread)
                kp_dn, _, _ = price_from_curve(spec, settlement_date, c_dn, z_spread=z_spread)
                krd_map[kt] = (kp_dn - kp_up) / (2.0 * p0 * dy)

    return RiskMetrics(
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        effective_duration=eff_dur,
        effective_convexity=eff_conv,
        key_rate_durations=krd_map,
    )


def evaluate_bond(
    spec: BondSpec,
    settlement_date: date,
    annual_yield: float | None = None,
    market_price: float | None = None,
    is_clean_market_price: bool = True,
    curve: YieldCurve | None = None,
    z_spread: float = 0.0,
    verify_with_oracle: bool = False,
) -> PricingResult:
    """Comprehensive single-bond valuation combining yield, curve, YTW/YTP, and risk."""
    if annual_yield is None and market_price is None and curve is None:
        raise ValueError("Provide at least one of: annual_yield, market_price, or curve")

    fwds = (
        project_floating_forward_rates(spec, settlement_date, curve)
        if (curve is not None and spec.bond_type == BondType.FLOATING)
        else None
    )
    schedule = generate_schedule(spec, settlement_date=settlement_date, floating_forward_rates=fwds)
    resolved_z: float | None = None
    g_spread: float | None = None
    priced_on_curve = False

    if market_price is not None:
        ytm = solve_ytm(spec, settlement_date, market_price, is_clean=is_clean_market_price, schedule=schedule)
        dirty, clean, accrued = price_from_yield(spec, settlement_date, ytm, schedule=schedule)
        if curve is not None:
            resolved_z = solve_z_spread(spec, settlement_date, curve, market_price, is_clean=is_clean_market_price, schedule=schedule)
    elif annual_yield is not None:
        ytm = float(annual_yield)
        dirty, clean, accrued = price_from_yield(spec, settlement_date, ytm, schedule=schedule)
        if curve is not None:
            resolved_z = solve_z_spread(spec, settlement_date, curve, clean, is_clean=True, schedule=schedule)
    else:
        assert curve is not None
        priced_on_curve = True
        resolved_z = float(z_spread)
        dirty, clean, accrued = price_from_curve(spec, settlement_date, curve, z_spread=resolved_z, schedule=schedule)
        ytm = solve_ytm(spec, settlement_date, dirty, is_clean=False, schedule=schedule)

    if curve is not None:
        mat_t = year_fraction(settlement_date, spec.maturity_date, spec.day_count)
        if mat_t > 0.0:
            g_spread = ytm - curve.zero_rate(mat_t)

    ytw = compute_yield_to_worst(spec, settlement_date, clean, is_clean=True, schedule=schedule) if spec.options else None
    ytp = compute_yield_to_put(spec, settlement_date, clean, is_clean=True, schedule=schedule) if spec.options else None
    risk = compute_risk_metrics(spec, settlement_date, ytm, curve=curve, z_spread=resolved_z or 0.0, schedule=schedule)

    oracle_dirty = oracle_clean = None
    if verify_with_oracle:
        if priced_on_curve and curve is not None:
            oracle_dirty, oracle_clean, _ = price_from_curve_decimal(
                spec, settlement_date, curve, z_spread=resolved_z or 0.0, schedule=schedule
            )
        else:
            oracle_dirty, oracle_clean, _ = price_from_yield_decimal(spec, settlement_date, ytm, schedule=schedule)

    return PricingResult(
        bond_id=spec.bond_id,
        settlement_date=settlement_date,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
        ytm=ytm,
        yield_to_worst=ytw,
        yield_to_put=ytp,
        z_spread=resolved_z,
        g_spread=g_spread,
        risk=risk,
        oracle_dirty_decimal=oracle_dirty,
        oracle_clean_decimal=oracle_clean,
    )
