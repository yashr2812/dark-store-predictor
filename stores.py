"""Loads the published dark store list and turns map positions into kilometres.

The list was collected and published by Jatin Banga (github.com/jatin-dot-py/darkstores).
It is read from the author's repository each time the app starts, and is not copied here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

VERSION = "a4c93e3acfc976eb53162a2b783d8b6d03997be9"
SOURCE = f"https://raw.githubusercontent.com/jatin-dot-py/darkstores/{VERSION}/public/"
FILES = {"Blinkit": "blinkit.json", "Zepto": "zepto.json", "Instamart": "swiggy.json"}
APPS = list(FILES)
CITY_REACH_KM = 20
NEAR_KM = 1.5      # what "nearby" means everywhere in this project
OWN_GAP_KM = 1.2   # a new store stays this far from the app's own stores, close to the reach of a typical Zepto store
APART_KM = 1.5     # two suggested stores stay this far from each other
CITIES = json.loads((Path(__file__).parent / "data" / "cities.json").read_text(encoding="utf-8"))


def to_km(lat, lon, city):
    """Kilometres east and north of the city centre."""
    centre = CITIES[city]
    east = (np.asarray(lon, float) - centre["lon"]) * 111.32 * np.cos(np.radians(centre["lat"]))
    north = (np.asarray(lat, float) - centre["lat"]) * 110.57
    return np.column_stack([east, north])


def nearest_city(lat, lon):
    """The closest of our cities for each point, or None if none is within reach."""
    away = np.column_stack([np.hypot(*to_km(lat, lon, city).T) for city in CITIES])
    names = np.array(list(CITIES), dtype=object)[away.argmin(1)]
    return np.where(away.min(1) < CITY_REACH_KM, names, None)


def load_stores():
    """One row for each store in or near our cities: id, app, lat, lon, city and Zepto's delivery zone."""
    rows = []
    for app, file in FILES.items():
        reply = requests.get(SOURCE + file, timeout=30)
        reply.raise_for_status()
        for store in reply.json():
            lat, lon = store.get("coordinates") or (store["lat"], store["lng"])
            rows.append((f"{app}-{store['id']}", app, float(lat), float(lon), store.get("zone")))
    stores = pd.DataFrame(rows, columns=["id", "app", "lat", "lon", "zone"])
    stores["city"] = nearest_city(stores.lat, stores.lon)
    return stores
