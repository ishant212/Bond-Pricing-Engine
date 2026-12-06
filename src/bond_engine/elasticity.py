"""Price elasticity of demand modeling, market-clearing, and proceeds optimization."""

from __future__ import annotations

import math
from datetime import date

from bond_engine.models import BondSpec, DemandCurveSpec, ElasticityResult
from bond_engine.pricing import compute_risk_metrics, price_from_yield, solve_ytm


class DemandCurve:
    """Institutional fixed-income demand schedule Q(P) supporting clearing and elasticity."""

    def __init__(self, spec: DemandCurveSpec) -> None:
        self.spec = spec
        if spec.reference_price <= 0.0:
            raise ValueError("reference_price must be strictly positive")
        if spec.reference_quantity <= 0.0:
            raise ValueError("reference_quantity must be strictly positive")

        if spec.model_type == "CONSTANT_ELASTICITY":
            if spec.elasticity >= 0.0:
                raise ValueError("Price elasticity must be strictly negative (downward-sloping demand)")
        elif spec.model_type == "LOGISTIC":
            if spec.max_quantity is None or spec.max_quantity <= spec.reference_quantity:
                raise ValueError("LOGISTIC demand requires max_quantity > reference_quantity")
            k = spec.slope_steepness if spec.slope_steepness is not None else 0.25
            if k <= 0.0:
                raise ValueError("slope_steepness k must be strictly positive")
            self._k = k
            self._q_max = spec.max_quantity
            self._p_mid = spec.reference_price - (1.0 / k) * math.log(
                self._q_max / spec.reference_quantity - 1.0
            )
        elif spec.model_type == "PIECEWISE":
            if len(spec.order_book) < 2:
                raise ValueError("PIECEWISE demand requires at least 2 (price, quantity) points")
            # Sort descending by bid price so cumulative demand rises as price falls.
            sorted_bids = sorted(spec.order_book, key=lambda pair: pair[0], reverse=True)
            cum_qty = 0.0
            points: list[tuple[float, float]] = []
            for p, q in sorted_bids:
                if p <= 0.0 or q <= 0.0:
                    raise ValueError("Order-book prices and quantities must be strictly positive")
                cum_qty += q
                if points and abs(points[-1][0] - p) < 1e-12:
                    points[-1] = (p, cum_qty)
                else:
                    points.append((p, cum_qty))
            self._book_desc = points  # prices descending, cumulative qty ascending
        else:
            raise ValueError(f"Unsupported demand model_type: {spec.model_type}")

    def quantity_at_price(self, price: float) -> float:
        """Evaluate demanded quantity Q(P) at clean price P."""
        if price <= 0.0:
            raise ValueError("price must be strictly positive")

        m = self.spec.model_type
        if m == "CONSTANT_ELASTICITY":
            return self.spec.reference_quantity * (
                (price / self.spec.reference_price) ** self.spec.elasticity
            )

        if m == "LOGISTIC":
            exponent = min(max(self._k * (price - self._p_mid), -500.0), 500.0)
            return self._q_max / (1.0 + math.exp(exponent))

        # PIECEWISE linear interpolation on cumulative order book.
        pts = self._book_desc
        if price > pts[0][0]:
            return 0.0
        if price <= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            p_hi, q_lo = pts[i]
            p_lo, q_hi = pts[i + 1]
            if p_lo <= price <= p_hi:
                w = (p_hi - price) / (p_hi - p_lo)
                return q_lo + w * (q_hi - q_lo)
        return pts[-1][1]

    def clearing_price(self, target_quantity: float) -> tuple[float, float]:
        """Return (clearing_price, filled_quantity) for `target_quantity`."""
        if target_quantity <= 0.0:
            raise ValueError("target_quantity must be strictly positive")

        m = self.spec.model_type
        if m == "CONSTANT_ELASTICITY":
            p_star = self.spec.reference_price * (
                (target_quantity / self.spec.reference_quantity) ** (1.0 / self.spec.elasticity)
            )
            return p_star, target_quantity

        if m == "LOGISTIC":
            # Clamp to 99.9% of saturation capacity if target exceeds max_quantity.
            filled = min(target_quantity, self._q_max * 0.999)
            p_star = self._p_mid + (1.0 / self._k) * math.log(self._q_max / filled - 1.0)
            return max(p_star, 1e-6), filled

        pts = self._book_desc
        if target_quantity <= pts[0][1]:
            return pts[0][0], target_quantity
        if target_quantity >= pts[-1][1]:
            return pts[-1][0], pts[-1][1]
        for i in range(len(pts) - 1):
            p_hi, q_lo = pts[i]
            p_lo, q_hi = pts[i + 1]
            if q_lo <= target_quantity <= q_hi:
                w = (target_quantity - q_lo) / (q_hi - q_lo)
                return p_hi - w * (p_hi - p_lo), target_quantity
        return pts[-1][0], pts[-1][1]

    def point_price_elasticity(self, price: float) -> float:
        """Compute local point price elasticity of demand epsilon_P = (P/Q) * (dQ/dP)."""
        m = self.spec.model_type
        if m == "CONSTANT_ELASTICITY":
            return self.spec.elasticity
        if m == "LOGISTIC":
            q = self.quantity_at_price(price)
            return -self._k * price * (1.0 - q / self._q_max)

        # Piecewise symmetric finite-difference elasticity.
        q = self.quantity_at_price(price)
        if q <= 0.0:
            return 0.0
        dp = max(price * 1e-4, 1e-6)
        q_up = self.quantity_at_price(price + dp)
        q_dn = self.quantity_at_price(max(price - dp, 1e-6))
        dq_dp = (q_up - q_dn) / (2.0 * dp)
        return (price / q) * dq_dp

    def maximize_proceeds(
        self,
        price_low: float,
        price_high: float,
        max_supply: float | None = None,
    ) -> tuple[float, float]:
        """Find (optimal_price, optimal_quantity) maximizing P * min(Q(P), max_supply)."""
        def _proceeds(p: float) -> float:
            q = self.quantity_at_price(p)
            if max_supply is not None:
                q = min(q, max_supply)
            return p * q

        phi = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = price_low, price_high
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc, fd = _proceeds(c), _proceeds(d)
        for _ in range(60):
            if abs(b - a) < 1e-9:
                break
            if fc < fd:
                a = c
                c = d
                fc = fd
                d = a + phi * (b - a)
                fd = _proceeds(d)
            else:
                b = d
                d = c
                fd = fc
                c = b - phi * (b - a)
                fc = _proceeds(c)

        p_opt = 0.5 * (a + b)
        q_opt = self.quantity_at_price(p_opt)
        if max_supply is not None:
            q_opt = min(q_opt, max_supply)
        return p_opt, q_opt


def evaluate_market_clearing(
    spec: BondSpec,
    settlement_date: date,
    fair_yield: float,
    demand_spec: DemandCurveSpec,
    target_quantity: float,
) -> ElasticityResult:
    """Couple bond valuation with price-elasticity market clearing and yield impact."""
    fair_dirty, fair_clean, _ = price_from_yield(spec, settlement_date, fair_yield)
    curve = DemandCurve(demand_spec)

    p_star, q_filled = curve.clearing_price(target_quantity)
    y_star = solve_ytm(spec, settlement_date, p_star, is_clean=True)

    # Risk at clearing price connects price elasticity to yield elasticity via duration.
    risk_star = compute_risk_metrics(spec, settlement_date, y_star)
    dirty_star, _, _ = price_from_yield(spec, settlement_date, y_star)

    eps_p = curve.point_price_elasticity(p_star)
    # Chain rule: (y / Q)(dQ / dy) = eps_P * (y / P_clean) * (dP_dirty / dy)
    # where dP_dirty / dy = -dirty_star * modified_duration
    eps_y = -eps_p * y_star * (dirty_star / p_star) * risk_star.modified_duration

    p_opt, q_opt = curve.maximize_proceeds(
        price_low=max(fair_clean * 0.6, 1.0),
        price_high=fair_clean * 1.25,
        max_supply=target_quantity,
    )

    return ElasticityResult(
        fair_price=fair_clean,
        fair_yield=fair_yield,
        target_quantity=target_quantity,
        clearing_price=p_star,
        clearing_yield=y_star,
        filled_quantity=q_filled,
        liquidity_concession_price=p_star - fair_clean,
        liquidity_concession_bps=(y_star - fair_yield) * 1e4,
        point_price_elasticity=eps_p,
        point_yield_elasticity=eps_y,
        expected_proceeds=p_star * q_filled,
        proceeds_optimal_price=p_opt,
        proceeds_optimal_quantity=q_opt,
    )
