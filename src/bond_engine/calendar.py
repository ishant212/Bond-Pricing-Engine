"""Deterministic business-day calendars and End-of-Month (EOM) date arithmetic."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date, timedelta
from functools import lru_cache

from bond_engine.models import BusinessDayConvention


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian year is a leap year."""
    return py_calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return number of calendar days in (year, month)."""
    return py_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` falls on the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Shift `d` by signed `months` with optional End-of-Month preservation."""
    zero_based_month = (d.year * 12 + (d.month - 1)) + months
    target_year, rem = divmod(zero_based_month, 12)
    target_month = rem + 1
    max_day = days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


class BusinessCalendar:
    """Deterministic holiday & weekend calendar supporting roll conventions."""

    def __init__(self, name: str, fixed_holidays: frozenset[tuple[int, int]] = frozenset(), extra_holidays: frozenset[date] = frozenset()) -> None:
        self.name = name
        self._fixed_holidays = fixed_holidays
        self._extra_holidays = extra_holidays

    def is_holiday(self, d: date) -> bool:
        """Return True if `d` is a market holiday (excluding weekends)."""
        return (d.month, d.day) in self._fixed_holidays or d in self._extra_holidays

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is a weekday and not a calendar holiday."""
        if d.weekday() >= 5:
            return False
        return not self.is_holiday(d)

    def adjust_date(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust `d` according to the requested BusinessDayConvention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            candidate = d + timedelta(days=1)
            while not self.is_business_day(candidate):
                candidate += timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_FOLLOWING and candidate.month != d.month:
                return self.adjust_date(d, BusinessDayConvention.PRECEDING)
            return candidate

        if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
            candidate = d - timedelta(days=1)
            while not self.is_business_day(candidate):
                candidate -= timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_PRECEDING and candidate.month != d.month:
                return self.adjust_date(d, BusinessDayConvention.FOLLOWING)
            return candidate

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def shift_business_days(self, d: date, offset: int) -> date:
        """Move `d` forward or backward by `offset` business days."""
        if offset == 0:
            return d
        step = 1 if offset > 0 else -1
        remaining = abs(offset)
        current = d
        while remaining > 0:
            current += timedelta(days=step)
            if self.is_business_day(current):
                remaining -= 1
        return current


_CALENDAR_REGISTRY: dict[str, BusinessCalendar] = {
    "WEEKEND_ONLY": BusinessCalendar("WEEKEND_ONLY"),
    "IN_MUMBAI": BusinessCalendar(
        "IN_MUMBAI",
        fixed_holidays=frozenset({
            (1, 26),   # Republic Day
            (5, 1),    # Maharashtra Day
            (8, 15),   # Independence Day
            (10, 2),   # Gandhi Jayanti
            (12, 25),  # Christmas Day
        }),
    ),
    "US_NY": BusinessCalendar(
        "US_NY",
        fixed_holidays=frozenset({
            (1, 1),    # New Year's Day
            (6, 19),   # Juneteenth
            (7, 4),    # Independence Day
            (12, 25),  # Christmas Day
        }),
    ),
    "TARGET": BusinessCalendar(
        "TARGET",
        fixed_holidays=frozenset({
            (1, 1),
            (5, 1),
            (12, 25),
            (12, 26),
        }),
    ),
}


@lru_cache(maxsize=16)
def get_calendar(name: str) -> BusinessCalendar:
    """Retrieve a registered BusinessCalendar by name."""
    if name not in _CALENDAR_REGISTRY:
        raise ValueError(f"Unknown calendar '{name}'. Available: {sorted(_CALENDAR_REGISTRY)}")
    return _CALENDAR_REGISTRY[name]
