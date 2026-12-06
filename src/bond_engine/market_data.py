"""Term-structure yield curves, bootstrapping, and arbitrage-safe interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from bond_engine.models import InterpolationMethod


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute Fritsch-Carlson monotone cubic Hermite derivatives."""
    n = len(x)
    slopes = np.zeros(n, dtype=np.float64)
    if n < 2:
        return slopes

    h = np.diff(x)
    delta = np.diff(y) / h

    if n == 2:
        slopes[0] = delta[0]
        slopes[1] = delta[0]
        return slopes

    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0.0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            slopes[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        else:
            slopes[k] = 0.0

    # Endpoint derivatives (one-sided three-point formula clamped to monotonicity).
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if np.sign(d0) != np.sign(delta[0]):
        d0 = 0.0
    elif np.sign(delta[0]) != np.sign(delta[1]) and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    slopes[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if np.sign(dn) != np.sign(delta[-1]):
        dn = 0.0
    elif np.sign(delta[-1]) != np.sign(delta[-2]) and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    slopes[-1] = dn

    return slopes


def _eval_pchip(x_knots: np.ndarray, y_knots: np.ndarray, slopes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Evaluate monotone piecewise cubic Hermite polynomial with linear extrapolation."""
    out = np.empty_like(x_eval, dtype=np.float64)
    n = len(x_knots)
    if n == 1:
        out.fill(y_knots[0])
        return out

    low_mask = x_eval <= x_knots[0]
    high_mask = x_eval >= x_knots[-1]
    mid_mask = ~(low_mask | high_mask)

    if np.any(low_mask):
        out[low_mask] = y_knots[0] + slopes[0] * (x_eval[low_mask] - x_knots[0])
    if np.any(high_mask):
        out[high_mask] = y_knots[-1] + slopes[-1] * (x_eval[high_mask] - x_knots[-1])
    if np.any(mid_mask):
        xm = x_eval[mid_mask]
        idx = np.clip(np.searchsorted(x_knots, xm, side="right") - 1, 0, n - 2)
        h = x_knots[idx + 1] - x_knots[idx]
        t = (xm - x_knots[idx]) / h
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        out[mid_mask] = (
            h00 * y_knots[idx]
            + h10 * h * slopes[idx]
            + h01 * y_knots[idx + 1]
            + h11 * h * slopes[idx + 1]
        )
    return out


@dataclass(frozen=True)
class ParInstrument:
    """Market quote used to bootstrap a zero-coupon discount curve."""

    tenor_years: float
    par_rate: float
    frequency: int = 2  # 0 for zero-coupon/deposit


class YieldCurve:
    """Deterministic continuously-compounded zero-rate & discount-factor curve."""

    def __init__(
        self,
        tenors: Sequence[float],
        zero_rates: Sequence[float],
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> None:
        if len(tenors) == 0 or len(tenors) != len(zero_rates):
            raise ValueError("tenors and zero_rates must be non-empty and equal length")

        t_arr = np.asarray(tenors, dtype=np.float64)
        r_arr = np.asarray(zero_rates, dtype=np.float64)

        if np.any(t_arr <= 0.0) or np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("tenors must be strictly positive and strictly increasing")

        self.tenors = t_arr
        self.zero_rates = r_arr
        self.interpolation = interpolation
        self.neg_log_dfs = t_arr * r_arr  # -ln(DF(t)) = r(t) * t
        self._pchip_slopes = (
            _pchip_slopes(self.tenors, self.neg_log_dfs)
            if interpolation == InterpolationMethod.MONOTONE_CUBIC
            else None
        )

    @classmethod
    def from_discount_factors(
        cls,
        tenors: Sequence[float],
        discount_factors: Sequence[float],
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> "YieldCurve":
        """Construct YieldCurve directly from discount factors DF(t)."""
        t_arr = np.asarray(tenors, dtype=np.float64)
        df_arr = np.asarray(discount_factors, dtype=np.float64)
        if np.any(df_arr <= 0.0):
            raise ValueError("discount_factors must be strictly positive")
        zero_rates = -np.log(df_arr) / t_arr
        return cls(t_arr, zero_rates, interpolation=interpolation)

    @classmethod
    def bootstrap_par_curve(
        cls,
        instruments: Sequence[ParInstrument],
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> "YieldCurve":
        """Bootstrap zero rates sequentially from money-market deposits and par coupon bonds."""
        ordered = sorted(instruments, key=lambda inst: inst.tenor_years)
        if not ordered:
            raise ValueError("instruments cannot be empty")

        tenors: list[float] = []
        dfs: list[float] = []

        for inst in ordered:
            T = float(inst.tenor_years)
            r = float(inst.par_rate)
            freq = int(inst.frequency)

            if freq <= 0:
                df_T = 1.0 / (1.0 + r * T)
                tenors.append(T)
                dfs.append(df_T)
                continue

            dt = 1.0 / freq
            num_periods = round(T * freq)
            if abs(num_periods * dt - T) > 1e-6 or num_periods < 1:
                raise ValueError(f"Par bond tenor {T} incompatible with frequency {freq}")

            coupon = r / freq
            pv_earlier = 0.0
            if num_periods > 1:
                earlier_times = np.array([k * dt for k in range(1, num_periods)], dtype=np.float64)
                if not tenors:
                    # Flat initial guess if no short curve point exists before first coupon.
                    pv_earlier = float(np.sum(coupon * np.exp(-r * earlier_times)))
                else:
                    partial_curve = cls.from_discount_factors(tenors, dfs, interpolation=interpolation)
                    pv_earlier = float(np.sum(coupon * partial_curve.discount_factors(earlier_times)))

            df_T = (1.0 - pv_earlier) / (1.0 + coupon)
            if df_T <= 0.0:
                raise ValueError(f"Bootstrapping produced non-positive DF at tenor {T}")

            tenors.append(T)
            dfs.append(df_T)

        curve = cls.from_discount_factors(tenors, dfs, interpolation=interpolation)

        # Fixed-point refinement ensures global spline consistency (e.g. MONOTONE_CUBIC)
        # where later knots alter interior Hermite slopes at earlier coupon dates.
        for _ in range(25):
            max_delta = 0.0
            updated_dfs = list(dfs)
            for idx, inst in enumerate(ordered):
                if inst.frequency <= 0:
                    continue
                T = float(inst.tenor_years)
                r = float(inst.par_rate)
                freq = int(inst.frequency)
                dt = 1.0 / freq
                num_periods = round(T * freq)
                coupon = r / freq
                pv_earlier = 0.0
                if num_periods > 1:
                    earlier_times = np.array([k * dt for k in range(1, num_periods)], dtype=np.float64)
                    pv_earlier = float(np.sum(coupon * curve.discount_factors(earlier_times)))
                new_df = (1.0 - pv_earlier) / (1.0 + coupon)
                max_delta = max(max_delta, abs(new_df - updated_dfs[idx]))
                updated_dfs[idx] = new_df
            dfs = updated_dfs
            curve = cls.from_discount_factors(tenors, dfs, interpolation=interpolation)
            if max_delta < 1e-15:
                break

        return curve

    def discount_factors(self, t: np.ndarray | Sequence[float]) -> np.ndarray:
        """Vectorized discount factor evaluation DF(t) for an array of year-fractions."""
        t_arr = np.asarray(t, dtype=np.float64)
        out = np.ones_like(t_arr, dtype=np.float64)
        pos = t_arr > 0.0
        if not np.any(pos):
            return out

        tp = t_arr[pos]
        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            # Flat zero extrapolation at boundaries, linear interpolation of -ln(DF) inside.
            neg_log = np.empty_like(tp)
            left = tp <= self.tenors[0]
            right = tp >= self.tenors[-1]
            mid = ~(left | right)
            neg_log[left] = self.zero_rates[0] * tp[left]
            neg_log[right] = self.zero_rates[-1] * tp[right]
            if np.any(mid):
                neg_log[mid] = np.interp(tp[mid], self.tenors, self.neg_log_dfs)
            out[pos] = np.exp(-neg_log)
        elif self.interpolation == InterpolationMethod.LINEAR_ZERO:
            zr = np.interp(tp, self.tenors, self.zero_rates)
            out[pos] = np.exp(-zr * tp)
        elif self.interpolation == InterpolationMethod.MONOTONE_CUBIC:
            assert self._pchip_slopes is not None
            neg_log = _eval_pchip(self.tenors, self.neg_log_dfs, self._pchip_slopes, tp)
            out[pos] = np.exp(-neg_log)
        else:
            raise ValueError(f"Unsupported interpolation method: {self.interpolation}")

        return out

    def discount_factor(self, t: float) -> float:
        """Scalar discount factor DF(t)."""
        if t <= 0.0:
            return 1.0
        return float(self.discount_factors(np.array([t], dtype=np.float64))[0])

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate r(t) = -ln(DF(t)) / t."""
        if t <= 0.0:
            return float(self.zero_rates[0])
        return -float(np.log(self.discount_factor(t))) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate over [t1, t2]."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return float(np.log(df1 / df2)) / (t2 - t1)

    def parallel_bump(self, bump_bps: float) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by `bump_bps` basis points."""
        shift = bump_bps * 1e-4
        return YieldCurve(
            self.tenors,
            self.zero_rates + shift,
            interpolation=self.interpolation,
        )

    def key_rate_bump(self, key_tenor: float, bump_bps: float, left_tenor: float | None = None, right_tenor: float | None = None) -> "YieldCurve":
        """Apply a triangular tent bump around `key_tenor` for Key Rate Duration."""
        shift = bump_bps * 1e-4
        weights = np.zeros_like(self.tenors)
        for i, t in enumerate(self.tenors):
            if abs(t - key_tenor) < 1e-12:
                weights[i] = 1.0
            elif left_tenor is not None and left_tenor < t < key_tenor:
                weights[i] = (t - left_tenor) / (key_tenor - left_tenor)
            elif left_tenor is None and t < key_tenor:
                weights[i] = 1.0
            elif right_tenor is not None and key_tenor < t < right_tenor:
                weights[i] = (right_tenor - t) / (right_tenor - key_tenor)
            elif right_tenor is None and t > key_tenor:
                weights[i] = 1.0
        return YieldCurve(
            self.tenors,
            self.zero_rates + shift * weights,
            interpolation=self.interpolation,
        )
