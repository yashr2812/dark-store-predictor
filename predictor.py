"""Turns the saved scores into a priority list, and compares existing stores with each other.

Nothing here uses AI. Every number comes from data/ or from the published store list.
"""

import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from stores import APART_KM, APPS, NEAR_KM, OWN_GAP_KM, to_km

DATA = Path(__file__).parent / "data"
AREAS = pd.read_parquet(DATA / "areas.parquet")
SPOTS = pd.read_csv(DATA / "store_spots.csv")
TEST = json.loads((DATA / "model_test.json").read_text(encoding="utf-8"))

# Orders of a single store are not public. These are averages for the whole company.
COMPANY_ORDERS = {
    "Blinkit": {"orders": "About 1,700", "when": "July to September 2026",
                "how": "worked out by MediaNama from Eternal's order numbers",
                "link": "https://www.medianama.com/2026/10/223-blinkit-instamart-order-numbers-profitability-gap/"},
    "Instamart": {"orders": "1,192", "when": "July to September 2026", "how": "reported by Swiggy, via MediaNama",
                  "link": "https://www.medianama.com/2026/10/223-blinkit-instamart-order-numbers-profitability-gap/"},
    "Zepto": {"orders": "2,140", "when": "January to March 2026", "how": "from Zepto's IPO filing, via Datum",
              "link": "https://daily.datumintell.com/daily-content/charts/qc-orders-per-store-q4fy26.html"},
}


def rivals_of(app):
    return [a for a in APPS if a != app]


def several(count, thing):
    return f"{'No' if count == 0 else count} {thing}{'' if count == 1 else 's'}"


def place_name(row):
    """'Domlur, near Kodihalli', or the position when no name is known."""
    if not isinstance(row["name"], str):
        return f"Unnamed area ({row['lat']:.3f}, {row['lon']:.3f})"
    name, near = row["name"], row["near"]
    if not isinstance(near, str) or near in name or name in near or SequenceMatcher(None, name, near).ratio() > 0.7:
        return name  # the second name is missing, or only another spelling of the first
    return f"{name}, near {near}"


def areas_for(app, city):
    """All small areas of a city, seen from one app's side."""
    table = AREAS[AREAS.city == city].copy()
    table["rivals"] = sum(table[f"{r}_stores"] for r in rivals_of(app))
    table["gap"], table["fit"] = table[f"{app}_gap"], table[f"{app}_fit"]
    table["busier_than"] = (table.places.rank(pct=True) * 100).round().clip(1, 99).astype(int)
    table["title"] = [place_name(row) for row in table[["name", "near", "lat", "lon"]].to_dict("records")]
    return table


def suggest(app, city, how_many, own_gap=OWN_GAP_KM):
    """The best areas in order. Each is away from the app's own stores and from the other suggestions."""
    table = areas_for(app, city)
    chosen = []
    for row in table[table.gap >= own_gap].sort_values("fit", ascending=False).to_dict("records"):
        if all(np.hypot(row["x"] - c["x"], row["y"] - c["y"]) >= APART_KM for c in chosen):
            chosen.append(row)
        if len(chosen) == how_many:
            break
    usual_rivals = int(table.rivals.median())
    many_rivals = table.rivals.quantile(0.9)
    for row in chosen:
        row["reasons"] = reasons(row, app, city, usual_rivals)
        row["watch"] = things_to_check(row, app, many_rivals)
    return chosen


def reasons(row, app, city, usual_rivals):
    split = [f"{r} {row[f'{r}_stores']}" for r in rivals_of(app) if row[f"{r}_stores"]]
    detail = f" ({', '.join(split)})" if split else ""
    if row["gap"] >= 21:
        own = f"There is no {app} store in {city} yet."
    else:
        own = f"The nearest {app} store is {row['gap']:.1f} km away."
    return [
        f"{several(row['rivals'], 'rival store')} within {NEAR_KM} km{detail}. A typical area in {city} has {usual_rivals}.",
        own,
        f"{row['places']:,} shops, offices and other places within {NEAR_KM} km, more than in {row['busier_than']}% of the city's areas.",
    ]


def things_to_check(row, app, many_rivals):
    notes = []
    if row["busier_than"] < 50:
        notes.append("It is quieter than most of the city, so check demand on the ground first.")
    if row["rivals"] >= many_rivals and row["rivals"] > 0:
        notes.append("It has more rivals than most areas, so winning orders will be harder.")
    if row["gap"] < 1.5:
        notes.append(f"It is close to an existing {app} store, so some orders may only move from that store.")
    if row["rivals"] == 0:
        notes.append("No rival has proved demand here yet.")
    return notes


def store_table(stores, app, city):
    """Every store of one app in one city, with what surrounds it."""
    mine = stores[(stores.app == app) & (stores.city == city)].merge(SPOTS, on="id", how="inner").reset_index(drop=True)
    if mine.empty:
        return mine
    at, others = to_km(mine.lat, mine.lon, city), stores[stores.app != app]
    rivals = to_km(others.lat, others.lon, city)
    away = np.hypot(at[:, None, 0] - rivals[None, :, 0], at[:, None, 1] - rivals[None, :, 1])
    mine["rivals"] = (away <= NEAR_KM).sum(1)
    mine["nearest_rival"] = away.min(1)
    own = to_km(*stores[stores.app == app][["lat", "lon"]].to_numpy().T, city)
    apart = np.sort(np.hypot(at[:, None, 0] - own[None, :, 0], at[:, None, 1] - own[None, :, 1]), axis=1)
    mine["nearest_own"] = apart[:, 1] if apart.shape[1] > 1 else np.nan
    busy, crowded = mine.places > mine.places.median(), mine.rivals > mine.rivals.median()
    mine["group"] = np.select([busy & ~crowded, busy & crowded, ~busy & ~crowded],
                              ["Busy area, fewer rivals", "Busy area, many rivals", "Quiet area, fewer rivals"],
                              "Quiet area, many rivals")
    titles = pd.Series([place_name(row) for row in mine[["name", "near", "lat", "lon"]].to_dict("records")])
    copy = titles.groupby(titles).cumcount() + 1
    repeated = titles.duplicated(keep=False)
    mine["title"] = np.where(repeated, titles + " · store " + copy.astype(str), titles)
    return mine


MEANING = {
    "Busy area, fewer rivals": "This is the best mix in this city: a lot going on around it, and no more rivals than usual.",
    "Busy area, many rivals": "There is a lot going on here, but rivals want the same customers. Speed and stock matter most.",
    "Quiet area, fewer rivals": "Less is going on here, but there are no more rivals than usual. It can hold the area if enough people order.",
    "Quiet area, many rivals": "This is the hardest mix in this city: less going on around it, and more rivals than usual.",
}


def stores_around(stores, lat, lon, city, km=NEAR_KM):
    """Existing stores near a point, closest first."""
    here, at = to_km([lat], [lon], city)[0], to_km(stores.lat, stores.lon, city)
    away = np.hypot(*(at - here).T)
    near = stores[away <= km].assign(away=away[away <= km])
    return near.merge(SPOTS[["id", "name", "near"]], on="id", how="left").sort_values("away")
