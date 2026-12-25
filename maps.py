"""The two maps, drawn with pydeck."""

import numpy as np
import pydeck as pdk

from stores import CITIES, NEAR_KM

OWN, RIVAL, PICK = [35, 35, 33], [140, 139, 133], [235, 104, 52]
BLUES = [[158, 197, 244], [85, 152, 231], [28, 92, 171]]  # good, better, best areas
HALF_CELL_KM = 0.25


def dots(table, color, size):
    return pdk.Layer("ScatterplotLayer", table, get_position=["lon", "lat"], get_fill_color=color,
                     get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=1.5,
                     get_radius=60, radius_min_pixels=size, radius_max_pixels=size + 4, pickable=True)


def numbers(rows):
    table = [{"lat": r["lat"], "lon": r["lon"], "label": str(i), "tip": f"{i}. {r['title']}"} for i, r in enumerate(rows, 1)]
    pins = pdk.Layer("ScatterplotLayer", table, get_position=["lon", "lat"], get_fill_color=PICK,
                     get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=2.5, radius_min_pixels=15,
                     radius_max_pixels=15, get_radius=100, pickable=True)
    text = pdk.Layer("TextLayer", table, get_position=["lon", "lat"], get_text="label", get_size=16,
                     get_color=[255, 255, 255], font_weight=700)
    return [pins, text]


def draw(layers, lat, lon, zoom):
    return pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    map_style="light", tooltip={"text": "{tip}"})


def with_tips(stores):
    return stores.assign(tip=stores.app + " store")[["lat", "lon", "app", "tip"]]


def opening_map(areas, stores, app, city, picks):
    """Areas shaded by score, the app's own stores, its rivals and the numbered suggestions."""
    top = areas[areas.fit >= 80]
    dy = HALF_CELL_KM / 110.57
    dx = HALF_CELL_KM / (111.32 * np.cos(np.radians(CITIES[city]["lat"])))
    cells = [{"shape": [[lo - dx, la - dy], [lo + dx, la - dy], [lo + dx, la + dy], [lo - dx, la + dy]],
              "color": BLUES[(fit >= 90) + (fit >= 97)] + [115], "tip": f"{title}: scores above {int(fit)}% of areas"}
             for la, lo, fit, title in zip(top.lat, top.lon, top.fit, top.title)]
    shading = pdk.Layer("PolygonLayer", cells, get_polygon="shape", get_fill_color="color", stroked=False, pickable=True)
    here = with_tips(stores[stores.city == city])
    own = here.app == app
    lat, lon = np.mean([p["lat"] for p in picks]), np.mean([p["lon"] for p in picks])
    return draw([shading, dots(here[~own], RIVAL, 3), dots(here[own], OWN, 4), *numbers(picks)], lat, lon, 10.6)


def store_map(store, around, app, zone=None):
    """One store with everything close to it, and its real delivery area when that is known."""
    layers = []
    if zone:
        layers.append(pdk.Layer("PolygonLayer", [{"shape": [[lon, lat] for lat, lon in zone], "tip": "Delivery area of this store"}],
                                get_polygon="shape", get_fill_color=[85, 152, 231, 45], get_line_color=[28, 92, 171],
                                line_width_min_pixels=2, pickable=True))
    ring = [{"lat": store["lat"], "lon": store["lon"], "tip": f"{NEAR_KM} km around the store"}]
    layers.append(pdk.Layer("ScatterplotLayer", ring, get_position=["lon", "lat"], get_radius=NEAR_KM * 1000, filled=False,
                            stroked=True, get_line_color=[120, 119, 113], line_width_min_pixels=1.5))
    others = with_tips(around[around.id != store["id"]])
    own = others.app == app
    layers += [dots(others[~own], RIVAL, 6), dots(others[own], OWN, 6)]
    layers.append(dots([{"lat": store["lat"], "lon": store["lon"], "tip": "This store"}], PICK, 10))
    return draw(layers, store["lat"], store["lon"], 13)
