"""Domain models, financial conventions, and validated schemas for the bond engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    """Business-day roll conventions for holiday adjustments."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    AT_MATURITY = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    """Coupon schedule stub placement conventions."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class BondType(str, Enum):
    """Supported fixed-income instrument structures."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"
    FLOATING = "FLOATING"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"


class InterpolationMethod(str, Enum):
    """Yield-curve interpolation methods."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"
    MONOTONE_CUBIC = "MONOTONE_CUBIC"


class StepCouponRule(BaseModel):
    """Coupon rate transition effective from a given date."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    annual_rate: float = Field(ge=-0.5, le=2.0)


class AmortizationRule(BaseModel):
    """Scheduled principal repayment expressed as a fraction of original face value."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_fraction: float = Field(gt=0.0, le=1.0)


class CallPutOption(BaseModel):
    """Embedded issuer call or holder put schedule entry (strike per 100 face)."""

    model_config = ConfigDict(frozen=True)

    option_date: date
    strike_price: float = Field(gt=0.0)
    option_type: Literal["CALL", "PUT"] = "CALL"


class BondSpec(BaseModel):
    """Validated term-sheet specification for a fixed-income security."""

    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    coupon_rate: float = Field(default=0.0, ge=-0.5, le=2.0)
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.SHORT_FIRST
    end_of_month: bool = False
    ex_dividend_days: int = Field(default=0, ge=0, le=60)
    calendar_name: str = "IN_MUMBAI"
    bond_type: BondType = BondType.FIXED
    step_schedule: tuple[StepCouponRule, ...] = ()
    amortization_schedule: tuple[AmortizationRule, ...] = ()
    floating_spread: float = Field(default=0.0, ge=-0.5, le=1.0)
    floating_cap: float | None = None
    floating_floor: float | None = None
    reference_rate: float | None = None
    options: tuple[CallPutOption, ...] = ()
    redemption_price: float = Field(default=100.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> "BondSpec":
        if self.issue_date >= self.maturity_date:
            raise ValueError("issue_date must precede maturity_date")

        if self.bond_type == BondType.ZERO_COUPON and self.coupon_rate != 0.0:
            raise ValueError("ZERO_COUPON bond must have coupon_rate == 0.0")

        if self.floating_cap is not None and self.floating_floor is not None:
            if self.floating_floor > self.floating_cap:
                raise ValueError("floating_floor cannot exceed floating_cap")

        if self.amortization_schedule:
            total_frac = sum(r.principal_fraction for r in self.amortization_schedule)
            if total_frac > 1.0 + 1e-12:
                raise ValueError(
                    f"amortization fractions sum to {total_frac:.6f}, exceeding 1.0"
                )
            for r in self.amortization_schedule:
                if not (self.issue_date < r.payment_date <= self.maturity_date):
                    raise ValueError(
                        f"amortization payment_date {r.payment_date} outside (issue_date, maturity_date]"
                    )

        for s in self.step_schedule:
            if not (self.issue_date <= s.effective_date < self.maturity_date):
                raise ValueError(
                    f"step effective_date {s.effective_date} outside [issue_date, maturity_date)"
                )

        for opt in self.options:
            if not (self.issue_date < opt.option_date <= self.maturity_date):
                raise ValueError(
                    f"option_date {opt.option_date} outside (issue_date, maturity_date]"
                )
        return self


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single deterministic cash-flow event with accrual and notional metadata."""

    payment_date: date
    accrual_start: date
    accrual_end: date
    ref_start: date
    ref_end: date
    coupon_rate: float
    remaining_notional: float
    coupon_amount: float
    principal_amount: float
    total_amount: float
    is_ex_dividend: bool = False


@dataclass(frozen=True, slots=True)
class RiskMetrics:
    """Analytical and bump-reprice fixed-income risk sensitivities."""

    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    effective_duration: float | None = None
    effective_convexity: float | None = None
    key_rate_durations: dict[float, float] | None = None


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Complete deterministic valuation output for a single bond."""

    bond_id: str
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    yield_to_worst: float | None
    z_spread: float | None
    g_spread: float | None
    risk: RiskMetrics
    yield_to_put: float | None = None
    oracle_dirty_decimal: Decimal | None = None
    oracle_clean_decimal: Decimal | None = None


@dataclass(frozen=True, slots=True)
class DemandCurveSpec:
    """Parametric or piecewise institutional demand curve specification."""

    model_type: Literal["CONSTANT_ELASTICITY", "LOGISTIC", "PIECEWISE"]
    reference_price: float
    reference_quantity: float
    elasticity: float = -2.5
    max_quantity: float | None = None
    slope_steepness: float | None = None
    order_book: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ElasticityResult:
    """Market-clearing and elasticity metrics under price-sensitive demand."""

    fair_price: float
    fair_yield: float
    target_quantity: float
    clearing_price: float
    clearing_yield: float
    filled_quantity: float
    liquidity_concession_price: float
    liquidity_concession_bps: float
    point_price_elasticity: float
    point_yield_elasticity: float
    expected_proceeds: float
    proceeds_optimal_price: float
    proceeds_optimal_quantity: float
