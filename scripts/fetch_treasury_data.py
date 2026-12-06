"""Download real U.S. Treasury auctions and daily par yield curve data into data/."""

from __future__ import annotations

import csv
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

AUCTIONS_URL = (
    "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
    "v1/accounting/od/auctions_query"
    "?filter=maturity_date:gt:2026-12-15,security_type:in:(Note,Bond,Bill)"
    "&sort=-issue_date&page[size]=500"
)

PAR_CURVE_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/"
    "interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value=2026"
)

PAR_TENOR_FIELDS = [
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
]


def fetch_auctions_csv(out_path: Path) -> int:
    req = urllib.request.Request(AUCTIONS_URL, headers={"User-Agent": "yubi-bond-engine/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    rows = []
    seen_keys: set[tuple[str, str]] = set()
    for rec in payload.get("data", []):
        cusip = (rec.get("cusip") or "").strip()
        sec_type = (rec.get("security_type") or "").strip()
        issue_dt = (rec.get("issue_date") or "").strip()
        dated_dt = (rec.get("dated_date") or "").strip()
        mat_dt = (rec.get("maturity_date") or "").strip()
        px = (rec.get("price_per100") or "").strip()
        int_rate = (rec.get("int_rate") or "").strip()
        high_yield = (rec.get("high_yield") or "").strip()
        high_disc = (rec.get("high_discnt_rate") or "").strip()

        if not cusip or not issue_dt or not mat_dt or not px or px in ("null", "0", "0.000000"):
            continue
        if sec_type in ("Note", "Bond") and (not int_rate or not high_yield or int_rate == "null" or high_yield == "null"):
            continue
        if sec_type == "Bill" and (not high_disc or high_disc == "null"):
            continue

        key = (cusip, issue_dt)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        rows.append(
            {
                "cusip": cusip,
                "security_type": sec_type,
                "issue_date": issue_dt,
                "dated_date": dated_dt if dated_dt and dated_dt != "null" else issue_dt,
                "maturity_date": mat_dt,
                "coupon_rate_pct": int_rate if int_rate and int_rate != "null" else "0.0",
                "high_yield_pct": high_yield if high_yield and high_yield != "null" else "",
                "high_discount_rate_pct": high_disc if high_disc and high_disc != "null" else "",
                "price_per100": px,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cusip",
        "security_type",
        "issue_date",
        "dated_date",
        "maturity_date",
        "coupon_rate_pct",
        "high_yield_pct",
        "high_discount_rate_pct",
        "price_per100",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def fetch_par_curve_csv(out_path: Path) -> int:
    req = urllib.request.Request(PAR_CURVE_URL, headers={"User-Agent": "yubi-bond-engine/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    entries = root.findall(".//{http://www.w3.org/2005/Atom}entry")
    rows = []
    for entry in entries:
        props = entry.find(".//{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties")
        if props is None:
            continue
        values: dict[str, str] = {}
        for child in props:
            tag = child.tag.split("}")[-1]
            values[tag] = (child.text or "").strip()

        raw_date = values.get("NEW_DATE", "")
        if not raw_date:
            continue
        curve_date = raw_date[:10]
        row: dict[str, str] = {"date": curve_date}
        valid = True
        for field_name, _, _ in PAR_TENOR_FIELDS:
            val = values.get(field_name, "")
            if not val:
                valid = False
                break
            row[field_name] = val
        if valid:
            rows.append(row)

    rows.sort(key=lambda r: r["date"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["date"] + [f for f, _, _ in PAR_TENOR_FIELDS]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    n_sec = fetch_auctions_csv(DATA_DIR / "treasury_auctions.csv")
    n_curves = fetch_par_curve_csv(DATA_DIR / "treasury_par_yield_curve.csv")
    print(f"Saved {n_sec} Treasury securities and {n_curves} daily par curves to {DATA_DIR}")


if __name__ == "__main__":
    main()
