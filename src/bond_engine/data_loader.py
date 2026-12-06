"""Loaders for real U.S. Treasury auctions and daily par yield curve CSV datasets."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bond_engine.market_data import ParInstrument
from bond_engine.models import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)


_PAR_CURVE_COLUMNS: tuple[tuple[str, float, int], ...] = (
    ("BC_1MONTH", 1.0 / 12.0, 0),
    ("BC_2MONTH", 2.0 / 12.0, 0),
    ("BC_3MONTH", 3.0 / 12.0, 0),
    ("BC_4MONTH", 4.0 / 12.0, 0),
    ("BC_6MONTH", 6.0 / 12.0, 0),
    ("BC_1YEAR", 1.0, 2),
    ("BC_2YEAR", 2.0, 2),
    ("BC_3YEAR", 3.0, 2),
    ("BC_5YEAR", 5.0, 2),
    ("BC_7YEAR", 7.0, 2),
    ("BC_10YEAR", 10.0, 2),
    ("BC_20YEAR", 20.0, 2),
    ("BC_30YEAR", 30.0, 2),
)


@dataclass(frozen=True, slots=True)
class TreasuryAuctionRecord:
    """Real U.S. Treasury auction record mapped to a validated BondSpec."""

    cusip: str
    security_type: str
    auction_issue_date: date
    dated_date: date
    spec: BondSpec
    published_high_yield: float | None
    published_discount_rate: float | None
    published_price_per100: float


def resolve_data_dir() -> Path:
    """Resolve the bundled data/ directory across local, editable, and Docker layouts."""
    env_dir = os.environ.get("BOND_ENGINE_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    candidates = [
        Path(__file__).resolve().parents[2] / "data",
        Path.cwd() / "data",
        Path("/app/data"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("Could not locate bundled 'data/' directory containing Treasury CSVs.")


def load_treasury_par_curve(
    csv_path: Path | None = None,
    curve_date: date | None = None,
) -> tuple[date, list[ParInstrument]]:
    """Load real U.S. Treasury daily par yield curve quotes as ParInstrument objects."""
    path = csv_path if csv_path is not None else resolve_data_dir() / "treasury_par_yield_curve.csv"
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"No rows found in {path}")

    target_row: dict[str, str] | None = None
    if curve_date is None:
        target_row = max(rows, key=lambda r: r["date"])
    else:
        iso = curve_date.isoformat()
        for r in rows:
            if r["date"] == iso:
                target_row = r
                break
        if target_row is None:
            raise ValueError(f"Curve date {iso} not found in {path}")

    resolved_date = date.fromisoformat(target_row["date"])
    instruments = [
        ParInstrument(
            tenor_years=tenor,
            par_rate=float(target_row[col]) / 100.0,
            frequency=freq,
        )
        for col, tenor, freq in _PAR_CURVE_COLUMNS
        if target_row.get(col)
    ]
    return resolved_date, instruments


def load_treasury_securities(
    csv_path: Path | None = None,
    settlement_date: date | None = None,
    deduplicate_cusip: bool = False,
) -> list[TreasuryAuctionRecord]:
    """Load real U.S. Treasury Notes, Bonds, and Bills into validated BondSpecs."""
    path = csv_path if csv_path is not None else resolve_data_dir() / "treasury_auctions.csv"
    records: list[TreasuryAuctionRecord] = []
    seen_cusips: set[str] = set()

    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cusip = row["cusip"].strip()
            sec_type = row["security_type"].strip()
            issue_dt = date.fromisoformat(row["issue_date"].strip())
            dated_dt = date.fromisoformat(row["dated_date"].strip())
            mat_dt = date.fromisoformat(row["maturity_date"].strip())

            if settlement_date is not None and mat_dt <= settlement_date:
                continue
            if deduplicate_cusip and cusip in seen_cusips:
                continue
            if dated_dt >= mat_dt:
                continue

            seen_cusips.add(cusip)
            coupon = float(row["coupon_rate_pct"]) / 100.0
            hy = float(row["high_yield_pct"]) / 100.0 if row["high_yield_pct"] else None
            disc = float(row["high_discount_rate_pct"]) / 100.0 if row["high_discount_rate_pct"] else None
            px = float(row["price_per100"])

            if sec_type == "Bill":
                spec = BondSpec(
                    bond_id=f"{cusip}-{issue_dt.isoformat()}",
                    issue_date=issue_dt,
                    maturity_date=mat_dt,
                    face_value=100.0,
                    coupon_rate=0.0,
                    frequency=Frequency.AT_MATURITY,
                    day_count=DayCountConvention.ACT_360,
                    business_day_convention=BusinessDayConvention.UNADJUSTED,
                    calendar_name="US_NY",
                    bond_type=BondType.ZERO_COUPON,
                )
            else:
                spec = BondSpec(
                    bond_id=f"{cusip}-{issue_dt.isoformat()}",
                    issue_date=dated_dt,
                    maturity_date=mat_dt,
                    face_value=100.0,
                    coupon_rate=coupon,
                    frequency=Frequency.SEMI_ANNUAL,
                    day_count=DayCountConvention.ACT_ACT_ICMA,
                    business_day_convention=BusinessDayConvention.UNADJUSTED,
                    calendar_name="US_NY",
                    bond_type=BondType.FIXED,
                )

            records.append(
                TreasuryAuctionRecord(
                    cusip=cusip,
                    security_type=sec_type,
                    auction_issue_date=issue_dt,
                    dated_date=dated_dt,
                    spec=spec,
                    published_high_yield=hy,
                    published_discount_rate=disc,
                    published_price_per100=px,
                )
            )

    return records
