#!/usr/bin/env python3
"""Add BAG addresses to door rows, looked up by building id from PDOK's BAG OGC API.

PDOK cannot filter addresses by building, so for each building we:
  1. fetch the pand (building) by its BAG id to get its outline,
  2. fetch the verblijfsobjecten (address-carrying units) inside that outline,
  3. keep those whose pand link points at this building.

Columns added:
  address          every address in the building, '; '-separated (apartment blocks can be long)
  n_addresses      how many addresses the building has (0 = e.g. a shed or garage)
  nearest_address  the address whose point is closest to the door hit (best guess for this door)
  postcode, woonplaats

Results are cached in data/bag_address_cache.json, so each building is only fetched once.

Usage to enrich an existing file (from the repo root):
  .venv/Scripts/python.exe src/bag_addresses.py data/output/v2_baseline/doors.csv
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = REPO_ROOT / "data" / "bag_address_cache.json"
BAG_API = "https://api.pdok.nl/kadaster/bag/ogc/v2/collections"


def _format(p):
    number = f"{p.get('huisnummer') or ''}{p.get('huisletter') or ''}"
    if p.get("toevoeging"):
        number += f"-{p['toevoeging']}"
    return f"{p.get('openbare_ruimte_naam', '')} {number}".strip()


def _iter_pages(url, params, session):
    while url:
        page = session.get(url, params=params, timeout=60)
        page.raise_for_status()
        page = page.json()
        yield from page.get("features", [])
        url = next((l["href"] for l in page.get("links", []) if l.get("rel") == "next"), None)
        params = None  # the next link carries the query


def _outline_points(geometry):
    coords = geometry["coordinates"]
    rings = coords if geometry["type"] == "Polygon" else [r for poly in coords for r in poly]
    return [pt for ring in rings for pt in ring]


def lookup_building(bag_id, session):
    """All addresses in one building: list of dicts with address, postcode, woonplaats, lon, lat."""
    pands = session.get(f"{BAG_API}/pand/items",
                        params={"f": "json", "identificatie": bag_id}, timeout=60)
    pands.raise_for_status()
    features = pands.json().get("features", [])
    if not features:
        return []
    pand = features[0]
    pts = _outline_points(pand["geometry"])
    bbox = ",".join(map(str, [min(p[0] for p in pts), min(p[1] for p in pts),
                              max(p[0] for p in pts), max(p[1] for p in pts)]))

    out = []
    for vbo in _iter_pages(f"{BAG_API}/verblijfsobject/items",
                           {"f": "json", "bbox": bbox, "limit": 1000}, session):
        props = vbo["properties"]
        if not any(pand["id"] in href for href in props.get("pand.href") or []):
            continue
        lon, lat = vbo["geometry"]["coordinates"][:2] if vbo.get("geometry") else (None, None)
        out.append(dict(address=_format(props), postcode=props.get("postcode"),
                        woonplaats=props.get("woonplaats_naam"), lon=lon, lat=lat))
    return sorted(out, key=lambda a: a["address"])


def _distance_m(lat1, lon1, lat2, lon2):
    """Approximate ground distance in metres (fine at building scale)."""
    dy = (lat2 - lat1) * 111_320
    dx = (lon2 - lon1) * 111_320 * math.cos(math.radians(lat1))
    return math.hypot(dx, dy)


def add_addresses(df, cache_path=CACHE_PATH, session=None):
    """Return df with address columns added, using building_id and latitude/longitude."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    session = session or requests.Session()

    ids = sorted({str(b).rsplit(".", 1)[-1] for b in df["building_id"].dropna()})
    todo = [b for b in ids if b not in cache]
    for i, bag_id in enumerate(todo, 1):
        try:
            cache[bag_id] = lookup_building(bag_id, session)
        except requests.RequestException as e:
            print(f"\n  address lookup failed for {bag_id}: {e}")
            continue
        print(f"\r  addresses {i}/{len(todo)} buildings", end="", flush=True)
        if i % 20 == 0:
            cache_path.write_text(json.dumps(cache))
    if todo:
        print()
        cache_path.write_text(json.dumps(cache))

    def per_row(r):
        if pd.isna(r.get("building_id")):
            return pd.Series(dict(address=None, n_addresses=None, nearest_address=None,
                                  postcode=None, woonplaats=None))
        addrs = cache.get(str(r["building_id"]).rsplit(".", 1)[-1])
        if addrs is None:  # lookup failed
            return pd.Series(dict(address=None, n_addresses=None, nearest_address=None,
                                  postcode=None, woonplaats=None))
        nearest = min((a for a in addrs if a["lat"] is not None),
                      key=lambda a: _distance_m(r["latitude"], r["longitude"], a["lat"], a["lon"]),
                      default=None)
        return pd.Series(dict(
            address="; ".join(a["address"] for a in addrs),
            n_addresses=len(addrs),
            nearest_address=nearest["address"] if nearest else None,
            postcode=nearest["postcode"] if nearest else None,
            woonplaats=nearest["woonplaats"] if nearest else None,
        ))

    if df.empty:
        return df
    extra = df.apply(per_row, axis=1)
    df = df.drop(columns=[c for c in extra.columns if c in df.columns])
    # Put the address columns right after building_id, where they are easy to find.
    pos = list(df.columns).index("building_id") + 1 if "building_id" in df else len(df.columns)
    for j, col in enumerate(["nearest_address", "postcode", "woonplaats", "n_addresses", "address"]):
        df.insert(pos + j, col, extra[col])
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="CSV files with building_id, latitude, longitude; updated in place")
    args = ap.parse_args()
    for path in args.csv:
        df = add_addresses(pd.read_csv(path))
        df.to_csv(path, index=False)
        have = df["n_addresses"].fillna(0).gt(0).sum() if "n_addresses" in df else 0
        print(f"{path}: {len(df)} rows, {have} on a building with an address")


if __name__ == "__main__":
    main()
