"""Deterministic cash-flow schedule, stub, amortization, and accrued interest engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bond_engine.calendar import add_months, get_calendar
from bond_engine.daycount import year_fraction, year_fraction_decimal
from bond_engine.market_data import YieldCurve
from bond_engine.models import (
    BondSpec,
    BondType,
    CashFlow,
    DayCountConvention,
    Frequency,
    StubType,
)


def _build_unadjusted_dates(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    stub_type: StubType,
    preserve_eom: bool,
) -> list[tuple[date, date, date, date]]:
    """Build unadjusted period tuples: (accrual_start, accrual_end, ref_start, ref_end)."""
    if frequency == Frequency.AT_MATURITY:
        return [(issue_date, maturity_date, issue_date, maturity_date)]

    step_months = 12 // frequency.value

    if stub_type in (StubType.SHORT_FIRST, StubType.LONG_FIRST):
        # Generate backward from maturity_date.
        boundaries = [maturity_date]
        k = 1
        while True:
            prev_dt = add_months(maturity_date, -k * step_months, preserve_eom=preserve_eom)
            if prev_dt <= issue_date:
                break
            boundaries.append(prev_dt)
            k += 1
        boundaries.append(issue_date)
        boundaries.reverse()

        if (
            stub_type == StubType.LONG_FIRST
            and len(boundaries) >= 3
            and boundaries[1] != add_months(boundaries[0], step_months, preserve_eom=preserve_eom)
        ):
            # Merge initial short stub with the first regular period.
            first_ref_start = add_months(boundaries[2], -step_months, preserve_eom=preserve_eom)
            periods = [(boundaries[0], boundaries[2], first_ref_start, boundaries[2])]
            for idx in range(2, len(boundaries) - 1):
                s, e = boundaries[idx], boundaries[idx + 1]
                periods.append((s, e, s, e))
            return periods

        periods = []
        for idx in range(len(boundaries) - 1):
            s, e = boundaries[idx], boundaries[idx + 1]
            if idx == 0 and add_months(e, -step_months, preserve_eom=preserve_eom) != s:
                ref_s = add_months(e, -step_months, preserve_eom=preserve_eom)
                periods.append((s, e, ref_s, e))
            else:
                periods.append((s, e, s, e))
        return periods

    # Forward generation from issue_date for SHORT_LAST / LONG_LAST.
    boundaries = [issue_date]
    k = 1
    while True:
        next_dt = add_months(issue_date, k * step_months, preserve_eom=preserve_eom)
        if next_dt >= maturity_date:
            break
        boundaries.append(next_dt)
        k += 1
    boundaries.append(maturity_date)

    if (
        stub_type == StubType.LONG_LAST
        and len(boundaries) >= 3
        and boundaries[-1] != add_months(boundaries[-2], step_months, preserve_eom=preserve_eom)
    ):
        last_ref_end = add_months(boundaries[-3], step_months, preserve_eom=preserve_eom)
        periods = [(boundaries[i], boundaries[i + 1], boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 3)]
        periods.append((boundaries[-3], boundaries[-1], boundaries[-3], last_ref_end))
        return periods

    periods = []
    for idx in range(len(boundaries) - 1):
        s, e = boundaries[idx], boundaries[idx + 1]
        if idx == len(boundaries) - 2 and add_months(s, step_months, preserve_eom=preserve_eom) != e:
            ref_e = add_months(s, step_months, preserve_eom=preserve_eom)
            periods.append((s, e, s, ref_e))
        else:
            periods.append((s, e, s, e))
    return periods


def _effective_coupon_rate(spec: BondSpec, accrual_start: date, forward_rate: float | None = None) -> float:
    """Resolve coupon rate for a given period considering step-up or floating rules."""
    if spec.bond_type == BondType.ZERO_COUPON:
        return 0.0

    if spec.bond_type == BondType.STEP_UP and spec.step_schedule:
        rate = spec.coupon_rate
        for rule in sorted(spec.step_schedule, key=lambda r: r.effective_date):
            if accrual_start >= rule.effective_date:
                rate = rule.annual_rate
        return rate

    if spec.bond_type == BondType.FLOATING:
        base = forward_rate if forward_rate is not None else (spec.reference_rate or spec.coupon_rate)
        raw_rate = base + spec.floating_spread
        if spec.floating_floor is not None:
            raw_rate = max(raw_rate, spec.floating_floor)
        if spec.floating_cap is not None:
            raw_rate = min(raw_rate, spec.floating_cap)
        return raw_rate

    return spec.coupon_rate


def generate_schedule(
    spec: BondSpec,
    settlement_date: date | None = None,
    floating_forward_rates: dict[date, float] | None = None,
) -> list[CashFlow]:
    """Generate full deterministic cash-flow schedule with amortization and ex-div flags."""
    cal = get_calendar(spec.calendar_name)
    raw_periods = _build_unadjusted_dates(
        spec.issue_date,
        spec.maturity_date,
        spec.frequency,
        spec.stub_type,
        spec.end_of_month,
    )

    face = Decimal(str(spec.face_value))
    redemption_mult = Decimal(str(spec.redemption_price)) / Decimal(100)
    remaining_notional = face

    # Map scheduled principal repayments onto sorted adjusted payment dates.
    amort_by_date: dict[date, Decimal] = {}
    for rule in spec.amortization_schedule:
        adj_dt = cal.adjust_date(rule.payment_date, spec.business_day_convention)
        amort_amt = face * Decimal(str(rule.principal_fraction))
        amort_by_date[adj_dt] = amort_by_date.get(adj_dt, Decimal(0)) + amort_amt
    sorted_amort = sorted(amort_by_date.items(), key=lambda kv: kv[0])
    amort_idx = 0

    cash_flows: list[CashFlow] = []
    num_periods = len(raw_periods)

    for idx, (u_start, u_end, ref_start, ref_end) in enumerate(raw_periods):
        pay_date = cal.adjust_date(u_end, spec.business_day_convention)
        if idx == 0:
            acc_start = u_start
        else:
            acc_start = cal.adjust_date(u_start, spec.business_day_convention)
        acc_end = pay_date

        fwd_rate = floating_forward_rates.get(acc_start) if floating_forward_rates else None
        annual_rate = _effective_coupon_rate(spec, u_start, fwd_rate)

        # Split period cleanly if any off-cycle amortization date falls strictly inside (acc_start, pay_date).
        sub_start = acc_start
        while amort_idx < len(sorted_amort) and sorted_amort[amort_idx][0] < pay_date:
            amort_dt, amort_amt = sorted_amort[amort_idx]
            amort_idx += 1
            if amort_dt <= sub_start:
                # Amortization fell at or before period start; redeem immediately on sub_start edge.
                p_amt = min(remaining_notional, amort_amt)
                if p_amt > Decimal(0):
                    cash_flows.append(
                        CashFlow(
                            payment_date=amort_dt,
                            accrual_start=sub_start,
                            accrual_end=amort_dt,
                            ref_start=ref_start,
                            ref_end=ref_end,
                            coupon_rate=annual_rate,
                            remaining_notional=float(remaining_notional),
                            coupon_amount=0.0,
                            principal_amount=float(p_amt),
                            total_amount=float(p_amt),
                            is_ex_dividend=False,
                        )
                    )
                    remaining_notional -= p_amt
                continue

            sub_dcf = year_fraction_decimal(
                sub_start,
                amort_dt,
                spec.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=spec.frequency,
            )
            sub_cpn = remaining_notional * Decimal(str(annual_rate)) * sub_dcf
            p_amt = min(remaining_notional, amort_amt)
            cash_flows.append(
                CashFlow(
                    payment_date=amort_dt,
                    accrual_start=sub_start,
                    accrual_end=amort_dt,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    coupon_rate=annual_rate,
                    remaining_notional=float(remaining_notional),
                    coupon_amount=float(sub_cpn),
                    principal_amount=float(p_amt),
                    total_amount=float(sub_cpn + p_amt),
                    is_ex_dividend=False,
                )
            )
            remaining_notional -= p_amt
            sub_start = amort_dt

        dcf = year_fraction_decimal(
            sub_start,
            acc_end,
            spec.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=spec.frequency,
        )
        coupon_amt = remaining_notional * Decimal(str(annual_rate)) * dcf

        # Consume any amortization scheduled exactly on pay_date.
        on_date_amort = Decimal(0)
        while amort_idx < len(sorted_amort) and sorted_amort[amort_idx][0] == pay_date:
            on_date_amort += sorted_amort[amort_idx][1]
            amort_idx += 1

        if idx == num_periods - 1:
            principal_amt = remaining_notional * redemption_mult
        else:
            principal_amt = min(remaining_notional, on_date_amort)

        is_ex_div = False
        if settlement_date is not None and spec.ex_dividend_days > 0:
            ex_div_cutoff = cal.shift_business_days(pay_date, -spec.ex_dividend_days)
            if settlement_date >= ex_div_cutoff and settlement_date < pay_date:
                is_ex_div = True

        total_amt = coupon_amt + principal_amt
        cash_flows.append(
            CashFlow(
                payment_date=pay_date,
                accrual_start=sub_start,
                accrual_end=acc_end,
                ref_start=ref_start,
                ref_end=ref_end,
                coupon_rate=annual_rate,
                remaining_notional=float(remaining_notional),
                coupon_amount=float(coupon_amt),
                principal_amount=float(principal_amt),
                total_amount=float(total_amt),
                is_ex_dividend=is_ex_div,
            )
        )

        if idx == num_periods - 1:
            remaining_notional = Decimal(0)
        else:
            remaining_notional -= principal_amt

    return cash_flows


def project_floating_forward_rates(
    spec: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
) -> dict[date, float]:
    """Project forward reset rates for FLOATING bonds from a YieldCurve."""
    if spec.bond_type != BondType.FLOATING:
        return {}

    cal = get_calendar(spec.calendar_name)
    raw_periods = _build_unadjusted_dates(
        spec.issue_date,
        spec.maturity_date,
        spec.frequency,
        spec.stub_type,
        spec.end_of_month,
    )
    forwards: dict[date, float] = {}
    for idx, (u_start, u_end, ref_start, ref_end) in enumerate(raw_periods):
        pay_date = cal.adjust_date(u_end, spec.business_day_convention)
        acc_start = u_start if idx == 0 else cal.adjust_date(u_start, spec.business_day_convention)
        if pay_date <= settlement_date:
            continue
        if acc_start <= settlement_date:
            if spec.reference_rate is not None:
                forwards[acc_start] = spec.reference_rate
            else:
                t2 = year_fraction(
                    settlement_date,
                    pay_date,
                    spec.day_count,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=spec.frequency,
                )
                forwards[acc_start] = curve.zero_rate(max(t2, 1e-6))
        else:
            t1 = year_fraction(
                settlement_date,
                acc_start,
                spec.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=spec.frequency,
            )
            t2 = year_fraction(
                settlement_date,
                pay_date,
                spec.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=spec.frequency,
            )
            forwards[acc_start] = curve.forward_rate(t1, max(t2, t1 + 1e-6))
    return forwards


def compute_accrued_interest_decimal(
    spec: BondSpec,
    settlement_date: date,
    schedule: list[CashFlow] | None = None,
) -> Decimal:
    """Compute exact Decimal accrued interest at `settlement_date`, supporting ex-dividend."""
    if spec.bond_type == BondType.ZERO_COUPON or settlement_date <= spec.issue_date:
        return Decimal(0)

    cfs = schedule if schedule is not None else generate_schedule(spec, settlement_date=settlement_date)
    if not cfs or settlement_date >= cfs[-1].payment_date:
        return Decimal(0)

    for cf in cfs:
        if cf.accrual_start <= settlement_date < cf.payment_date:
            if cf.coupon_rate == 0.0:
                return Decimal(0)
            notional = Decimal(str(cf.remaining_notional))
            rate = Decimal(str(cf.coupon_rate))
            if cf.is_ex_dividend:
                # Ex-dividend buyer forfeits upcoming coupon: accrued is negative unearned interest.
                unearned_dcf = year_fraction_decimal(
                    settlement_date,
                    cf.accrual_end,
                    spec.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=spec.frequency,
                )
                return -(notional * rate * unearned_dcf)

            accrued_dcf = year_fraction_decimal(
                cf.accrual_start,
                settlement_date,
                spec.day_count,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=spec.frequency,
            )
            return notional * rate * accrued_dcf

    return Decimal(0)


def active_cashflow_times_decimal(
    spec: BondSpec,
    settlement_date: date,
    cfs: list[CashFlow],
) -> list[tuple[CashFlow, Decimal]]:
    """Return active (cash_flow, time_in_years_decimal) pairs after settlement_date."""
    active = [cf for cf in cfs if cf.payment_date > settlement_date]
    if not active:
        return []

    if spec.day_count != DayCountConvention.ACT_ACT_ICMA:
        return [
            (
                cf,
                year_fraction_decimal(
                    settlement_date,
                    cf.payment_date,
                    spec.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=spec.frequency,
                ),
            )
            for cf in active
        ]

    # ACT/ACT (ICMA) accumulates period-by-period using each period's reference window.
    result: list[tuple[CashFlow, Decimal]] = []
    cum_t = Decimal(0)
    prev_dt = settlement_date
    for cf in active:
        start_dt = prev_dt if prev_dt >= cf.accrual_start else cf.accrual_start
        cum_t += year_fraction_decimal(
            start_dt,
            cf.payment_date,
            spec.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=spec.frequency,
        )
        result.append((cf, cum_t))
        prev_dt = cf.payment_date
    return result


def active_cashflow_times(
    spec: BondSpec,
    settlement_date: date,
    cfs: list[CashFlow],
) -> list[tuple[CashFlow, float]]:
    """Return active (cash_flow, time_in_years_float64) pairs after settlement_date."""
    active = [cf for cf in cfs if cf.payment_date > settlement_date]
    if not active:
        return []

    if spec.day_count != DayCountConvention.ACT_ACT_ICMA:
        return [
            (
                cf,
                year_fraction(
                    settlement_date,
                    cf.payment_date,
                    spec.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=spec.frequency,
                ),
            )
            for cf in active
        ]

    result: list[tuple[CashFlow, float]] = []
    cum_t = 0.0
    prev_dt = settlement_date
    for cf in active:
        start_dt = prev_dt if prev_dt >= cf.accrual_start else cf.accrual_start
        cum_t += year_fraction(
            start_dt,
            cf.payment_date,
            spec.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=spec.frequency,
        )
        result.append((cf, cum_t))
        prev_dt = cf.payment_date
    return result
