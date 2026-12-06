"""High-throughput vectorized NumPy CSR batch pricing and YTM solver."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from bond_engine.market_data import YieldCurve
from bond_engine.models import BondSpec, Frequency
from bond_engine.pricing import solve_ytm
from bond_engine.schedule import (
    active_cashflow_times,
    compute_accrued_interest_decimal,
    generate_schedule,
)


@dataclass(frozen=True, slots=True)
class CompiledPortfolio:
    """Flattened CSR-layout cash-flow representation for vectorized portfolio valuation."""

    bond_ids: tuple[str, ...]
    specs: tuple[BondSpec, ...]
    active_indices: np.ndarray    # int32, shape (N,) original input indices
    settlement_date: date
    cf_times: np.ndarray          # float64, shape (M,)
    cf_amounts: np.ndarray        # float64, shape (M,)
    cf_bond_idx: np.ndarray       # int32, shape (M,)
    bond_offsets: np.ndarray      # int32, shape (N,) strictly increasing
    compounding_freqs: np.ndarray # float64, shape (N,)
    accrued_interests: np.ndarray # float64, shape (N,)
    coupon_rates: np.ndarray      # float64, shape (N,)

    @property
    def num_bonds(self) -> int:
        return len(self.bond_ids)

    @property
    def num_cashflows(self) -> int:
        return int(len(self.cf_times))


@dataclass(frozen=True, slots=True)
class BatchPricingResult:
    """Vectorized valuation and analytical risk outputs across N bonds."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interests: np.ndarray
    modified_durations: np.ndarray
    macaulay_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


def compile_portfolio(
    specs: Sequence[BondSpec],
    settlement_date: date,
) -> CompiledPortfolio:
    """Compile heterogeneous BondSpecs into contiguous CSR NumPy arrays."""
    bond_ids: list[str] = []
    kept_specs: list[BondSpec] = []
    active_idx_list: list[int] = []
    times_list: list[float] = []
    amounts_list: list[float] = []
    bond_idx_list: list[int] = []
    offsets_list: list[int] = []
    freqs_list: list[float] = []
    accrued_list: list[float] = []
    coupons_list: list[float] = []

    cursor = 0
    for orig_idx, spec in enumerate(specs):
        cfs = generate_schedule(spec, settlement_date=settlement_date)
        local_times: list[float] = []
        local_amounts: list[float] = []
        for cf, t in active_cashflow_times(spec, settlement_date, cfs):
            amt = cf.principal_amount if cf.is_ex_dividend else cf.total_amount
            if amt == 0.0:
                continue
            local_times.append(t)
            local_amounts.append(amt)

        if not local_times:
            continue

        b_idx = len(bond_ids)
        bond_ids.append(spec.bond_id)
        kept_specs.append(spec)
        active_idx_list.append(orig_idx)
        offsets_list.append(cursor)

        n_cf = len(local_times)
        times_list.extend(local_times)
        amounts_list.extend(local_amounts)
        bond_idx_list.extend([b_idx] * n_cf)
        cursor += n_cf

        m = float(spec.frequency.value if spec.frequency != Frequency.AT_MATURITY else 1)
        freqs_list.append(m)
        accrued_list.append(float(compute_accrued_interest_decimal(spec, settlement_date, schedule=cfs)))
        coupons_list.append(spec.coupon_rate)

    return CompiledPortfolio(
        bond_ids=tuple(bond_ids),
        specs=tuple(kept_specs),
        active_indices=np.asarray(active_idx_list, dtype=np.int32),
        settlement_date=settlement_date,
        cf_times=np.asarray(times_list, dtype=np.float64),
        cf_amounts=np.asarray(amounts_list, dtype=np.float64),
        cf_bond_idx=np.asarray(bond_idx_list, dtype=np.int32),
        bond_offsets=np.asarray(offsets_list, dtype=np.int32),
        compounding_freqs=np.asarray(freqs_list, dtype=np.float64),
        accrued_interests=np.asarray(accrued_list, dtype=np.float64),
        coupon_rates=np.asarray(coupons_list, dtype=np.float64),
    )


def price_batch_from_yields(
    portfolio: CompiledPortfolio,
    yields: np.ndarray | Sequence[float],
) -> BatchPricingResult:
    """Price and compute analytical risk metrics for N bonds in a single vectorized pass."""
    n = portfolio.num_bonds
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty, empty)

    y_arr = np.asarray(yields, dtype=np.float64)
    if y_arr.shape != (n,):
        raise ValueError(f"Expected yields shape ({n},), got {y_arr.shape}")

    bases = 1.0 + y_arr / portfolio.compounding_freqs
    if np.any(bases <= 0.0):
        raise ValueError("One or more yields produce non-positive compounding factor (1 + y/m <= 0)")

    cf_bases = bases[portfolio.cf_bond_idx]
    cf_m = portfolio.compounding_freqs[portfolio.cf_bond_idx]
    dfs = np.power(cf_bases, -cf_m * portfolio.cf_times)
    pv = portfolio.cf_amounts * dfs

    dp_terms = -pv * portfolio.cf_times / cf_bases
    d2p_terms = pv * portfolio.cf_times * (portfolio.cf_times + 1.0 / cf_m) / (cf_bases * cf_bases)

    dirty = np.add.reduceat(pv, portfolio.bond_offsets)
    dp_dy = np.add.reduceat(dp_terms, portfolio.bond_offsets)
    d2p_dy2 = np.add.reduceat(d2p_terms, portfolio.bond_offsets)

    clean = dirty - portfolio.accrued_interests
    mod_dur = -dp_dy / dirty
    mac_dur = mod_dur * bases
    convexity = d2p_dy2 / dirty
    dv01 = np.abs(dp_dy) * 1e-4

    return BatchPricingResult(
        dirty_prices=dirty,
        clean_prices=clean,
        accrued_interests=portfolio.accrued_interests.copy(),
        modified_durations=mod_dur,
        macaulay_durations=mac_dur,
        convexities=convexity,
        dv01s=dv01,
    )


def price_batch_from_curve(
    portfolio: CompiledPortfolio,
    curve: YieldCurve,
    z_spreads: np.ndarray | Sequence[float] | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discount all portfolio cash flows along a YieldCurve + optional per-bond Z-spreads."""
    n = portfolio.num_bonds
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    base_dfs = curve.discount_factors(portfolio.cf_times)
    if np.ndim(z_spreads) == 0:
        z_val = float(z_spreads)
        dfs = base_dfs if z_val == 0.0 else base_dfs * np.exp(-z_val * portfolio.cf_times)
    else:
        z_arr = np.asarray(z_spreads, dtype=np.float64)
        if z_arr.shape != (n,):
            raise ValueError(f"Expected z_spreads shape ({n},), got {z_arr.shape}")
        dfs = base_dfs * np.exp(-z_arr[portfolio.cf_bond_idx] * portfolio.cf_times)

    pv = portfolio.cf_amounts * dfs
    dirty = np.add.reduceat(pv, portfolio.bond_offsets)
    clean = dirty - portfolio.accrued_interests
    return dirty, clean, portfolio.accrued_interests.copy()


def solve_ytm_batch(
    portfolio: CompiledPortfolio,
    target_prices: np.ndarray | Sequence[float],
    is_clean: bool = True,
    tol: float = 1e-12,
    max_iter: int = 35,
) -> np.ndarray:
    """Solve YTM across N bonds via safeguarded vectorized Newton-Raphson with scalar fallback."""
    n = portfolio.num_bonds
    if n == 0:
        return np.empty(0, dtype=np.float64)

    p_arr = np.asarray(target_prices, dtype=np.float64)
    if p_arr.shape != (n,):
        raise ValueError(f"Expected target_prices shape ({n},), got {p_arr.shape}")

    target_dirty = p_arr + portfolio.accrued_interests if is_clean else p_arr
    y = np.maximum(portfolio.coupon_rates, 0.05)
    min_y = np.maximum(-0.95 * portfolio.compounding_freqs, -0.98)

    cf_m = portfolio.compounding_freqs[portfolio.cf_bond_idx]
    for _ in range(max_iter):
        bases = 1.0 + y / portfolio.compounding_freqs
        cf_bases = bases[portfolio.cf_bond_idx]
        dfs = np.power(cf_bases, -cf_m * portfolio.cf_times)
        pv = portfolio.cf_amounts * dfs
        dp_terms = -pv * portfolio.cf_times / cf_bases

        dirty = np.add.reduceat(pv, portfolio.bond_offsets)
        dp_dy = np.add.reduceat(dp_terms, portfolio.bond_offsets)
        diff = dirty - target_dirty

        if np.max(np.abs(diff)) <= tol:
            break

        # Damped step keeping (1 + y/m) strictly positive.
        safe_dp = np.where(np.abs(dp_dy) > 1e-15, dp_dy, -1e-15)
        step = np.clip(diff / safe_dp, -0.5, 0.5)
        y_next = y - step
        y = np.maximum(y_next, min_y)

    # Verify convergence; run safeguarded scalar Newton-Brent on any unconverged indices.
    final_res = price_batch_from_yields(portfolio, y)
    err = np.abs(final_res.dirty_prices - target_dirty)
    unconverged = np.where(err > max(tol * 10.0, 1e-10))[0]
    for idx in unconverged:
        y[idx] = solve_ytm(
            portfolio.specs[idx],
            portfolio.settlement_date,
            float(target_dirty[idx]),
            is_clean=False,
            tol=tol,
        )

    return y
