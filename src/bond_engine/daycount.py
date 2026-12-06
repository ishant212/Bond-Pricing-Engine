"""High-precision day-count fraction calculations in float64 and exact Decimal."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from bond_engine.calendar import add_months, days_in_month, is_end_of_month, is_leap_year
from bond_engine.models import DayCountConvention, Frequency


def _thirty_360_us_numerator(start: date, end: date) -> int:
    """Compute numerator for ISDA 30/360 US (Bond Basis)."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    start_is_feb_eom = m1 == 2 and d1 == days_in_month(y1, 2)
    end_is_feb_eom = m2 == 2 and d2 == days_in_month(y2, 2)

    if start_is_feb_eom and end_is_feb_eom:
        d2 = 30
    if start_is_feb_eom or d1 == 31:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _thirty_e_360_numerator(start: date, end: date) -> int:
    """Compute numerator for 30E/360 (Eurobond Basis)."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _act_act_isda_decimal(start: date, end: date) -> Decimal:
    """Split interval across calendar years to compute exact ACT/ACT (ISDA)."""
    if start.year == end.year:
        denom = Decimal(366 if is_leap_year(start.year) else 365)
        return Decimal((end - start).days) / denom

    total = Decimal(0)
    year_end = date(start.year + 1, 1, 1)
    first_denom = Decimal(366 if is_leap_year(start.year) else 365)
    total += Decimal((year_end - start).days) / first_denom

    for yr in range(start.year + 1, end.year):
        # Full intervening calendar years always contribute exactly 1.0 year.
        total += Decimal(1)

    last_start = date(end.year, 1, 1)
    last_denom = Decimal(366 if is_leap_year(end.year) else 365)
    total += Decimal((end - last_start).days) / last_denom
    return total


def _icma_segments(
    start: date,
    end: date,
    ref_start: date,
    ref_end: date,
    frequency: Frequency,
) -> list[tuple[date, date, date, date]]:
    """Split [start, end] across notional ICMA reference periods (Rule 251)."""
    if start >= ref_start and end <= ref_end:
        return [(start, end, ref_start, ref_end)]

    step_months = 12 // frequency.value
    eom = is_end_of_month(ref_end)
    segments: list[tuple[date, date, date, date]] = []

    # Walk backward if `start` precedes `ref_start` (e.g., long first stub).
    cur_end = ref_start
    cur_start = add_months(cur_end, -step_months, preserve_eom=eom)
    left_segs: list[tuple[date, date, date, date]] = []
    if start < ref_start:
        while start < cur_end:
            seg_s = max(start, cur_start)
            seg_e = min(end, cur_end)
            if seg_e > seg_s:
                left_segs.append((seg_s, seg_e, cur_start, cur_end))
            cur_end = cur_start
            cur_start = add_months(cur_end, -step_months, preserve_eom=eom)
        left_segs.reverse()
        segments.extend(left_segs)

    # Central reference window [ref_start, ref_end].
    mid_s = max(start, ref_start)
    mid_e = min(end, ref_end)
    if mid_e > mid_s:
        segments.append((mid_s, mid_e, ref_start, ref_end))

    # Walk forward if `end` exceeds `ref_end` (e.g., long last stub).
    cur_start = ref_end
    cur_end = add_months(cur_start, step_months, preserve_eom=eom)
    while end > cur_start:
        seg_s = max(start, cur_start)
        seg_e = min(end, cur_end)
        if seg_e > seg_s:
            segments.append((seg_s, seg_e, cur_start, cur_end))
        cur_start = cur_end
        cur_end = add_months(cur_start, step_months, preserve_eom=eom)

    return segments


def _act_act_icma_decimal(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: Frequency,
) -> Decimal:
    """Compute ACT/ACT (ICMA) with Rule 251 splitting across notional reference periods."""
    if frequency == Frequency.AT_MATURITY or ref_start is None or ref_end is None:
        return _act_act_isda_decimal(start, end)
    if ref_end <= ref_start:
        raise ValueError("ref_end must be strictly after ref_start for ACT/ACT ICMA")

    m_dec = Decimal(frequency.value)
    total = Decimal(0)
    for seg_s, seg_e, r_s, r_e in _icma_segments(start, end, ref_start, ref_end, frequency):
        ref_days = (r_e - r_s).days
        total += Decimal((seg_e - seg_s).days) / (m_dec * Decimal(ref_days))
    return total


def year_fraction_decimal(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> Decimal:
    """Compute exact year fraction in 28-digit Decimal arithmetic."""
    if start == end:
        return Decimal(0)
    if end < start:
        return -year_fraction_decimal(end, start, convention, ref_start, ref_end, frequency)

    actual_days = (end - start).days

    if convention == DayCountConvention.ACT_365F:
        return Decimal(actual_days) / Decimal(365)
    if convention == DayCountConvention.ACT_360:
        return Decimal(actual_days) / Decimal(360)
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda_decimal(start, end)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma_decimal(start, end, ref_start, ref_end, frequency)
    if convention == DayCountConvention.THIRTY_360_US:
        return Decimal(_thirty_360_us_numerator(start, end)) / Decimal(360)
    if convention == DayCountConvention.THIRTY_E_360:
        return Decimal(_thirty_e_360_numerator(start, end)) / Decimal(360)

    raise ValueError(f"Unsupported DayCountConvention: {convention}")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> float:
    """Compute IEEE-754 float64 year fraction matching exact convention semantics."""
    if start == end:
        return 0.0
    if end < start:
        return -year_fraction(end, start, convention, ref_start, ref_end, frequency)

    actual_days = (end - start).days

    if convention == DayCountConvention.ACT_365F:
        return actual_days / 365.0
    if convention == DayCountConvention.ACT_360:
        return actual_days / 360.0
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_numerator(start, end) / 360.0
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360_numerator(start, end) / 360.0
    if convention == DayCountConvention.ACT_ACT_ISDA:
        if start.year == end.year:
            return actual_days / (366.0 if is_leap_year(start.year) else 365.0)
        year_end = date(start.year + 1, 1, 1)
        first_part = (year_end - start).days / (366.0 if is_leap_year(start.year) else 365.0)
        full_years = float(end.year - start.year - 1)
        last_start = date(end.year, 1, 1)
        last_part = (end - last_start).days / (366.0 if is_leap_year(end.year) else 365.0)
        return first_part + full_years + last_part
    if convention == DayCountConvention.ACT_ACT_ICMA:
        if frequency == Frequency.AT_MATURITY or ref_start is None or ref_end is None:
            return year_fraction(start, end, DayCountConvention.ACT_ACT_ISDA)
        if ref_end <= ref_start:
            raise ValueError("ref_end must be strictly after ref_start for ACT/ACT ICMA")
        m_flt = float(frequency.value)
        total = 0.0
        for seg_s, seg_e, r_s, r_e in _icma_segments(start, end, ref_start, ref_end, frequency):
            total += (seg_e - seg_s).days / (m_flt * float((r_e - r_s).days))
        return total

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
