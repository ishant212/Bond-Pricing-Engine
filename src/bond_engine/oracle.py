"""High-precision 28-digit Decimal pricing oracle for exact parity verification."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from bond_engine.market_data import YieldCurve
from bond_engine.models import BondSpec, CashFlow, Frequency
from bond_engine.schedule import (
    active_cashflow_times_decimal,
    compute_accrued_interest_decimal,
    generate_schedule,
)


def _compounding_periods_per_year(spec: BondSpec, compounding_freq: int | None = None) -> int:
    """Resolve effective compounding frequency per year (m)."""
    if compounding_freq is not None:
        return compounding_freq
    return spec.frequency.value if spec.frequency != Frequency.AT_MATURITY else 1


def price_from_yield_decimal(
    spec: BondSpec,
    settlement_date: date,
    annual_yield: float | Decimal,
    compounding_freq: int | None = None,
    schedule: list[CashFlow] | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute exact (dirty_price, clean_price, accrued_interest) using 28-digit Decimal math."""
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_EVEN

        cfs = schedule if schedule is not None else generate_schedule(spec, settlement_date=settlement_date)
        y = Decimal(str(annual_yield))
        m = _compounding_periods_per_year(spec, compounding_freq)
        if m <= 0:
            raise ValueError("Compounding frequency m must be positive for periodic yield pricing")

        m_dec = Decimal(m)
        base = Decimal(1) + y / m_dec
        if base <= Decimal(0):
            raise ValueError(f"Yield {annual_yield} produces non-positive compounding base (1 + y/m <= 0)")

        dirty = Decimal(0)
        for cf, t in active_cashflow_times_decimal(spec, settlement_date, cfs):
            cf_amt = Decimal(str(cf.principal_amount if cf.is_ex_dividend else cf.total_amount))
            if cf_amt == Decimal(0):
                continue
            # Exact fractional power via exp(-m * t * ln(1 + y/m)) in 28-digit Decimal.
            exponent = -m_dec * t
            df = (base.ln() * exponent).exp()
            dirty += cf_amt * df

        accrued = compute_accrued_interest_decimal(spec, settlement_date, schedule=cfs)
        clean = dirty - accrued
        return dirty, clean, accrued


def price_from_curve_decimal(
    spec: BondSpec,
    settlement_date: date,
    curve: YieldCurve,
    z_spread: float | Decimal = Decimal(0),
    schedule: list[CashFlow] | None = None,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute exact Decimal price discounted along a YieldCurve + additive Z-spread."""
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_EVEN

        cfs = schedule if schedule is not None else generate_schedule(spec, settlement_date=settlement_date)
        z = Decimal(str(z_spread))
        dirty = Decimal(0)

        for cf, t in active_cashflow_times_decimal(spec, settlement_date, cfs):
            cf_amt = Decimal(str(cf.principal_amount if cf.is_ex_dividend else cf.total_amount))
            if cf_amt == Decimal(0):
                continue
            base_df = Decimal(str(curve.discount_factor(float(t))))
            spread_df = (-z * t).exp()
            dirty += cf_amt * base_df * spread_df

        accrued = compute_accrued_interest_decimal(spec, settlement_date, schedule=cfs)
        clean = dirty - accrued
        return dirty, clean, accrued
