"""Public API for the Yubi High-Precision Bond Pricing Engine."""

from bond_engine.batch import (
    BatchPricingResult,
    CompiledPortfolio,
    compile_portfolio,
    price_batch_from_curve,
    price_batch_from_yields,
    solve_ytm_batch,
)
from bond_engine.calendar import BusinessCalendar, add_months, get_calendar
from bond_engine.data_loader import (
    TreasuryAuctionRecord,
    load_treasury_par_curve,
    load_treasury_securities,
)
from bond_engine.daycount import year_fraction, year_fraction_decimal
from bond_engine.elasticity import DemandCurve, evaluate_market_clearing
from bond_engine.market_data import ParInstrument, YieldCurve
from bond_engine.models import (
    AmortizationRule,
    BondSpec,
    BondType,
    BusinessDayConvention,
    CallPutOption,
    CashFlow,
    DayCountConvention,
    DemandCurveSpec,
    ElasticityResult,
    Frequency,
    InterpolationMethod,
    PricingResult,
    RiskMetrics,
    StepCouponRule,
    StubType,
)
from bond_engine.oracle import price_from_curve_decimal, price_from_yield_decimal
from bond_engine.pricing import (
    compute_risk_metrics,
    compute_yield_to_put,
    compute_yield_to_worst,
    evaluate_bond,
    price_from_curve,
    price_from_yield,
    solve_ytm,
    solve_z_spread,
)
from bond_engine.schedule import (
    compute_accrued_interest_decimal,
    generate_schedule,
    project_floating_forward_rates,
)

__all__ = [
    "AmortizationRule",
    "BatchPricingResult",
    "BondSpec",
    "BondType",
    "BusinessCalendar",
    "BusinessDayConvention",
    "CallPutOption",
    "CashFlow",
    "CompiledPortfolio",
    "DayCountConvention",
    "DemandCurve",
    "DemandCurveSpec",
    "ElasticityResult",
    "Frequency",
    "InterpolationMethod",
    "ParInstrument",
    "PricingResult",
    "RiskMetrics",
    "StepCouponRule",
    "StubType",
    "TreasuryAuctionRecord",
    "YieldCurve",
    "add_months",
    "compile_portfolio",
    "compute_accrued_interest_decimal",
    "compute_risk_metrics",
    "compute_yield_to_put",
    "compute_yield_to_worst",
    "evaluate_bond",
    "evaluate_market_clearing",
    "generate_schedule",
    "get_calendar",
    "load_treasury_par_curve",
    "load_treasury_securities",
    "price_batch_from_curve",
    "price_batch_from_yields",
    "price_from_curve",
    "price_from_curve_decimal",
    "price_from_yield",
    "price_from_yield_decimal",
    "project_floating_forward_rates",
    "solve_ytm",
    "solve_ytm_batch",
    "solve_z_spread",
    "year_fraction",
    "year_fraction_decimal",
]
