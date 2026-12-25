"""Step 2. Score every small area of every city, and test the scores honestly.

For each app the model learns where that app already puts its stores. It is always trained on
other cities, never on the city it is scoring. Run it after collect_places.py with:
    python pipeline/build.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "pipeline")]
from area_names import AreaNames  # noqa: E402
from stores import (APART_KM, APPS, CITIES, CITY_REACH_KM, NEAR_KM, OWN_GAP_KM,  # noqa: E402
                    load_stores, nearest_city, to_km)

CELL_KM = 0.5
MIN_PLACES = 150         # leaves out farmland and lakes; 98% of real stores are in what remains
MIN_STORES_TO_TEST = 8
HIDE = 0.2               # share of an app's stores hidden in each test
HIT_KM = 1.0
ROUNDS = 5
FOOD = {"restaurant", "casual_eatery", "cafe", "coffee_shop", "fast_food_restaurant", "bakery"}
OFFICES = {"corporate_or_business_office", "professional_service", "technical_service",
           "information_technology_service"}


def count_near(points, others, km):
    if len(others) == 0:
        return np.zeros(len(points), int)
    return cKDTree(others).query_ball_point(points, km, return_length=True)


def distance_to(points, others, limit=6.0):
    if len(others) == 0:
        return np.full(len(points), limit)
    return np.minimum(cKDTree(others).query(points)[0], limit)


def make_city(city, stores, places):
    """The city's small areas, the places around them, and every store that could matter."""
    edge = np.arange(-CITY_REACH_KM, CITY_REACH_KM, CELL_KM) + CELL_KM / 2
    grid = np.array([(x, y) for x in edge for y in edge])
    centre = CITIES[city]
    lat = centre["lat"] + grid[:, 1] / 110.57
    lon = centre["lon"] + grid[:, 0] / (111.32 * np.cos(np.radians(centre["lat"])))
    mine = nearest_city(lat, lon) == city
    grid, lat, lon = grid[mine], lat[mine], lon[mine]

    at = to_km(places.lat, places.lon, city)
    here = (np.abs(at) < CITY_REACH_KM + 1.4).all(1)
    at, kind, address = at[here], places.category[here], places.address[here]
    counts = count_places(grid, {"at": at, "kind": kind})
    keep = counts[:, 0] >= MIN_PLACES

    where = to_km(stores.lat, stores.lon, city)
    close = (np.abs(where) < CITY_REACH_KM + 5).all(1)
    return {"grid": grid[keep], "lat": lat[keep], "lon": lon[keep], "places": counts[keep],
            "at": at, "kind": kind, "address": list(address),
            # Stores just across a city border still compete, so they are counted too.
            "stores": {app: where[close & (stores.app == app)] for app in APPS},
            "own_city": {app: (stores.city[close & (stores.app == app)] == city).to_numpy() for app in APPS},
            "ids": {app: stores.id[close & (stores.app == app)].to_numpy() for app in APPS}}


def describe(points, places, own, rivals):
    """What the model is told about a spot."""
    everyone = np.vstack(rivals)
    near = count_near(points, everyone, NEAR_KM)
    return np.column_stack([
        distance_to(points, own), count_near(points, own, 3),
        count_near(points, everyone, 1), near, count_near(points, everyone, 3),
        sum((count_near(points, r, NEAR_KM) > 0).astype(int) for r in rivals), distance_to(points, everyone),
        places, places[:, 0] / (1 + near),
    ])


def choose(points, score, how_many, apart=APART_KM):
    """Takes the best spot, then the next best that isn't too close to it, and so on."""
    score, chosen = score.astype(float).copy(), []
    for _ in range(how_many):
        best = int(score.argmax())
        if not np.isfinite(score[best]):
            break
        chosen.append(best)
        score[np.hypot(*(points - points[best]).T) < apart] = -np.inf
    return chosen


def hide_and_describe(town, app, rng):
    """Hides some of the app's stores in this city, then describes every area without them."""
    own, movable = town["stores"][app], np.flatnonzero(town["own_city"][app])
    if len(movable) < MIN_STORES_TO_TEST:
        return None
    hidden = rng.choice(movable, max(2, round(len(movable) * HIDE)), replace=False)
    left = np.delete(own, hidden, axis=0)
    x = describe(town["grid"], town["places"], left, [town["stores"][a] for a in APPS if a != app])
    return x, own[hidden]


def new_model(seed):
    return HistGradientBoostingClassifier(max_depth=4, max_iter=120, learning_rate=0.06, random_state=seed)


def train(examples, towns, seed):
    x = np.vstack([e[0] for e in examples.values()])
    y = np.concatenate([cKDTree(hidden).query(towns[c]["grid"])[0] <= 0.7 for c, (_, hidden) in examples.items()])
    return new_model(seed).fit(x, y)


def main():
    stores = load_stores()
    places = pd.read_parquet(ROOT / "raw" / "places.parquet")
    towns = {city: make_city(city, stores, places) for city in CITIES}
    print("areas:", sum(len(t["grid"]) for t in towns.values()), flush=True)

    names = np.array(list(CITIES))
    regions = np.array([CITIES[c]["region"] for c in names])  # neighbouring cities stay on the same side of a test
    rng = np.random.default_rng(1)
    score = {(c, a): np.zeros(len(towns[c]["grid"])) for c in names for a in APPS}
    store_score = {(c, a): np.zeros(int(towns[c]["own_city"][a].sum())) for c in names for a in APPS}
    tests, today, today_stores = [], {}, {}
    for city, town in towns.items():
        for app in APPS:
            rivals = [town["stores"][a] for a in APPS if a != app]
            today[city, app] = describe(town["grid"], town["places"], town["stores"][app], rivals)
            today_stores[city, app] = describe_stores(town, app, rivals)

    for seed in range(ROUNDS):
        folds = list(GroupKFold(5, shuffle=True, random_state=seed).split(names, groups=regions))
        for app in APPS:
            examples = {c: e for c in names if (e := hide_and_describe(towns[c], app, rng))}
            for learn, check in folds:
                model = train({c: e for c, e in examples.items() if c in names[learn]}, towns, seed)
                for city in names[check]:
                    town = towns[city]
                    score[city, app] += model.predict_proba(today[city, app])[:, 1] / ROUNDS
                    if today_stores[city, app] is not None:
                        store_score[city, app] += model.predict_proba(today_stores[city, app])[:, 1] / ROUNDS
                    if city not in examples:
                        continue
                    x, hidden = examples[city]
                    free = x[:, 0] >= OWN_GAP_KM
                    methods = {"model": model.predict_proba(x)[:, 1],
                               "most rivals": x[:, 3] * np.minimum(x[:, 0], 3) + x[:, 7] * 1e-7,
                               "random": rng.random(len(x))}
                    for method, value in methods.items():
                        picked = choose(town["grid"], np.where(free, value, -np.inf), len(hidden))
                        found = (cKDTree(town["grid"][picked]).query(hidden)[0] <= HIT_KM).sum()
                        tests.append((method, city, app, int(found), len(hidden)))

    save(towns, score, store_score, pd.DataFrame(tests, columns=["method", "city", "app", "found", "hidden"]))


def count_places(points, town):
    """Places, food places and offices near each point."""
    kinds = [np.ones(len(town["at"]), bool), town["kind"].isin(FOOD).to_numpy(), town["kind"].isin(OFFICES).to_numpy()]
    return np.column_stack([count_near(points, town["at"][kind], NEAR_KM) for kind in kinds])


def describe_stores(town, app, rivals):
    """Describes each existing store's spot as if that store weren't there."""
    own, mine = town["stores"][app], np.flatnonzero(town["own_city"][app])
    if len(mine) == 0:
        return None
    nearby = count_places(own[mine], town)
    return np.vstack([describe(own[i:i + 1], nearby[n:n + 1], np.delete(own, i, axis=0), rivals)
                      for n, i in enumerate(mine)])


def save(towns, score, store_score, tests):
    areas, spots = [], []
    for city, town in towns.items():
        area_names = AreaNames(town["at"], town["address"], [city, *CITIES[city]["also"], *CITIES])
        name, near = area_names.name(town["grid"])
        table = pd.DataFrame({"city": city, "lat": town["lat"].round(5), "lon": town["lon"].round(5),
                              "x": town["grid"][:, 0], "y": town["grid"][:, 1], "name": name, "near": near,
                              "places": town["places"][:, 0], "food": town["places"][:, 1], "offices": town["places"][:, 2]})
        for app in APPS:
            table[f"{app}_stores"] = count_near(town["grid"], town["stores"][app], NEAR_KM)
            table[f"{app}_gap"] = distance_to(town["grid"], town["stores"][app], 99).round(2)
            table[f"{app}_fit"] = (pd.Series(score[city, app]).rank(pct=True) * 100).round(2).to_numpy()
            mine = town["own_city"][app]
            if mine.any():
                at = town["stores"][app][mine]
                store_name, store_near = area_names.name(at)
                ordered = np.sort(score[city, app])
                around = count_places(at, town)
                spots.append(pd.DataFrame({
                    "id": town["ids"][app][mine], "name": store_name, "near": store_near,
                    "places": around[:, 0], "food": around[:, 1], "offices": around[:, 2],
                    "fit": (np.searchsorted(ordered, store_score[city, app]) / len(ordered) * 100).round(1)}))
        areas.append(table)
    pd.concat(areas, ignore_index=True).to_parquet(ROOT / "data" / "areas.parquet", index=False)
    pd.concat(spots, ignore_index=True).to_csv(ROOT / "data" / "store_spots.csv", index=False)

    def rate(by):
        total = tests.groupby(by)[["found", "hidden"]].sum()
        return (total.found / total.hidden * 100).round(1).unstack("method")

    overall = tests.groupby("method")[["found", "hidden"]].sum()
    by_city, by_app = rate(["city", "method"]), rate(["app", "method"])
    by_city["hidden_each_round"] = tests[tests.method == "model"].groupby("city").hidden.sum() / ROUNDS
    by_city_app = rate(["city", "app", "method"]).reset_index()
    result = {"overall": (overall.found / overall.hidden * 100).round(1).to_dict(),
              "hidden_total": int(overall.hidden["model"]), "rounds": ROUNDS,
              "cities_better_than_random": int((by_city.model > by_city.random).sum()), "cities_tested": len(by_city),
              "by_app": by_app.to_dict("index"), "by_city": by_city.to_dict("index"),
              "by_city_app": {f"{r.city}|{r.app}": {"model": r.model, "random": r.random} for r in by_city_app.itertuples()}}
    (ROOT / "data" / "model_test.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_city", "by_city_app")}, indent=1))
    print(by_city.sort_values("hidden_each_round", ascending=False).to_string())


if __name__ == "__main__":
    main()
