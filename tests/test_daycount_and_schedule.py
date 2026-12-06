"""Unit and edge-case tests for calendars, day-count conventions, and cash-flow schedules."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bond_engine.calendar import add_months, get_calendar
from bond_engine.daycount import year_fraction, year_fraction_decimal
from bond_engine.models import (
    AmortizationRule,
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StepCouponRule,
    StubType,
)
from bond_engine.schedule import compute_accrued_interest_decimal, generate_schedule


def test_daycount_act_act_isda_leap_boundary() -> None:
    # 2024 is a leap year (366 days), 2025 is non-leap (365 days).
    start = date(2024, 7, 1)
    end = date(2025, 7, 1)
    expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    got_dec = year_fraction_decimal(start, end, DayCountConvention.ACT_ACT_ISDA)
    got_flt = year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)
    assert abs(got_dec - expected) < Decimal("1e-24")
    assert abs(got_flt - float(expected)) < 1e-15


def test_daycount_thirty_360_us_feb_eom_and_31st() -> None:
    # Feb 29 (leap EOM) to Mar 31: d1 -> 30, d2 -> 30 => 30/360 = 1/12.
    yf = year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US)
    assert abs(yf - 1.0 / 12.0) < 1e-15

    # 30E/360 treats Jan 31 -> Mar 31 as (360*0 + 30*2 + 0)/360 = 60/360.
    yf_e = year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_E_360)
    assert abs(yf_e - 60.0 / 360.0) < 1e-15


def test_daycount_act_365f_and_act_360() -> None:
    s, e = date(2026, 1, 1), date(2026, 7, 1)  # 181 days
    assert abs(year_fraction(s, e, DayCountConvention.ACT_365F) - 181.0 / 365.0) < 1e-15
    assert abs(year_fraction(s, e, DayCountConvention.ACT_360) - 181.0 / 360.0) < 1e-15


def test_calendar_modified_following_month_boundary() -> None:
    cal = get_calendar("WEEKEND_ONLY")
    # 2026-10-31 is Saturday; Following would roll into Nov 2 (next month),
    # so Modified Following rolls backward to Friday 2026-10-30.
    assert cal.adjust_date(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)
    assert cal.adjust_date(date(2026, 10, 31), BusinessDayConvention.FOLLOWING) == date(2026, 11, 2)


def test_eom_month_addition_and_stubs() -> None:
    assert add_months(date(2024, 2, 29), 12, preserve_eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, preserve_eom=True) == date(2026, 2, 28)

    short_first = BondSpec(
        bond_id="STUB-SF",
        issue_date=date(2025, 3, 1),
        maturity_date=date(2026, 6, 1),
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.SHORT_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    cfs_sf = generate_schedule(short_first)
    assert len(cfs_sf) == 3  # [Mar->Jun], [Jun->Dec], [Dec->Jun]

    long_first = short_first.model_copy(update={"stub_type": StubType.LONG_FIRST})
    cfs_lf = generate_schedule(long_first)
    assert len(cfs_lf) == 2  # [Mar->Dec], [Dec->Jun]


def test_ex_dividend_negative_accrued_interest() -> None:
    spec = BondSpec(
        bond_id="EXDIV-TEST",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=100.0,
        coupon_rate=0.08,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        ex_dividend_days=5,
        calendar_name="WEEKEND_ONLY",
    )
    # Next coupon is 2026-07-15 (Wed). 5 business days prior is 2026-07-08 (Wed).
    cum_div_ai = compute_accrued_interest_decimal(spec, date(2026, 7, 7))
    ex_div_ai = compute_accrued_interest_decimal(spec, date(2026, 7, 10))
    assert cum_div_ai > Decimal(0)
    assert ex_div_ai < Decimal(0)


def test_amortizing_principal_conservation_and_step_up_rates() -> None:
    amort_spec = BondSpec(
        bond_id="AMORT-CONS",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=1000.0,
        coupon_rate=0.09,
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        bond_type=BondType.AMORTIZING,
        amortization_schedule=(
            AmortizationRule(payment_date=date(2026, 1, 15), principal_fraction=0.30),
            AmortizationRule(payment_date=date(2027, 1, 15), principal_fraction=0.30),
        ),
    )
    cfs = generate_schedule(amort_spec)
    total_principal = sum(cf.principal_amount for cf in cfs)
    assert abs(total_principal - 1000.0) < 1e-9
    assert cfs[0].coupon_amount > cfs[1].coupon_amount > cfs[2].coupon_amount

    step_spec = BondSpec(
        bond_id="STEP-UP",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.07,
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        bond_type=BondType.STEP_UP,
        step_schedule=(StepCouponRule(effective_date=date(2026, 1, 15), annual_rate=0.09),),
    )
    step_cfs = generate_schedule(step_spec)
    assert step_cfs[0].coupon_rate == 0.07
    assert step_cfs[1].coupon_rate == 0.09
    assert step_cfs[2].coupon_rate == 0.09


def test_invalid_term_sheet_rejected() -> None:
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="BAD-DATES",
            issue_date=date(2028, 1, 1),
            maturity_date=date(2027, 1, 1),
        )
    with pytest.raises(ValidationError):
        BondSpec(
            bond_id="BAD-AMORT",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2028, 1, 1),
            amortization_schedule=(
                AmortizationRule(payment_date=date(2026, 1, 1), principal_fraction=0.6),
                AmortizationRule(payment_date=date(2027, 1, 1), principal_fraction=0.6),
            ),
        )


def test_off_cycle_amortization_and_icma_long_stub() -> None:
    # Off-cycle amortization date inside an annual coupon period must redeem on the scheduled date.
    off_amort = BondSpec(
        bond_id="OFF-CYCLE-AMORT",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=1000.0,
        coupon_rate=0.08,
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        bond_type=BondType.AMORTIZING,
        amortization_schedule=(
            AmortizationRule(payment_date=date(2026, 7, 15), principal_fraction=0.40),
        ),
    )
    cfs = generate_schedule(off_amort)
    assert any(cf.payment_date == date(2026, 7, 15) and abs(cf.principal_amount - 400.0) < 1e-9 for cf in cfs)
    assert abs(sum(cf.principal_amount for cf in cfs) - 1000.0) < 1e-9

    # ICMA Rule 251 long first stub: 9-month semi-annual stub = 1 full 6M period (0.5) + 3M preceding sub-period.
    long_stub = BondSpec(
        bond_id="ICMA-LONG-STUB",
        issue_date=date(2025, 3, 15),
        maturity_date=date(2026, 12, 15),
        coupon_rate=0.06,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_type=StubType.LONG_FIRST,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    ls_cfs = generate_schedule(long_stub)
    assert len(ls_cfs) == 3
    first_dcf = year_fraction(
        ls_cfs[0].accrual_start,
        ls_cfs[0].accrual_end,
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=ls_cfs[0].ref_start,
        ref_end=ls_cfs[0].ref_end,
        frequency=Frequency.SEMI_ANNUAL,
    )
    assert 0.74 < first_dcf < 0.76  # ~0.75 years under Rule 251 splitting
