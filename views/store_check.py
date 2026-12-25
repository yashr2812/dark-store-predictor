"""Page 2: how well an existing store is placed, next to the app's other stores in the city."""

import altair as alt
import pandas as pd
import streamlit as st

from maps import store_map
from predictor import COMPANY_ORDERS, MEANING, store_table, stores_around
from stores import APPS, CITIES, NEAR_KM

stores = st.session_state["stores"]
for name, start in {"check_app": "Blinkit", "check_city": "Bengaluru"}.items():
    st.session_state[name] = st.session_state.get(name, start)

st.title("How well is a store placed?")
st.write("Pick an existing store to see what surrounds it and how it compares with the app's other stores in the city.")

one, two, three = st.columns([1, 1, 2])
app = one.selectbox("App", APPS, key="check_app")
city = two.selectbox("City", list(CITIES), key="check_city")
table = store_table(stores, app, city)
if table.empty:
    st.info(f"{app} has no store in {city} in the March 2026 list.")
    st.stop()
table = table.sort_values("title").set_index("id", drop=False)
if st.session_state.get("check_store") not in table.index:
    st.session_state["check_store"] = table.index[0]
chosen = three.selectbox("Store", table.index, key="check_store", format_func=lambda i: table.title[i])
store = table.loc[chosen]

st.subheader(store["title"])
st.markdown(f"**{store['group']}.** {MEANING[store['group']]}")
typical = table[["rivals", "nearest_rival", "nearest_own", "places"]].median()
tiles = st.columns(4)
tiles[0].metric(f"Rival stores within {NEAR_KM} km", int(store["rivals"]), help="Stores of the other two apps")
tiles[0].caption(f"Usual for {app} here: {typical['rivals']:.0f}")
tiles[1].metric("Nearest rival", "Under 0.1 km" if store["nearest_rival"] < 0.1 else f"{store['nearest_rival']:.1f} km")
tiles[1].caption(f"Usual: {typical['nearest_rival']:.1f} km")
own = "None nearby" if pd.isna(store["nearest_own"]) else f"{store['nearest_own']:.1f} km"
tiles[2].metric(f"Nearest {app} store", own)
tiles[2].caption("Only one store" if pd.isna(typical["nearest_own"]) else f"Usual: {typical['nearest_own']:.1f} km")
tiles[3].metric("Places around it", f"{store['places']:,}", help=f"Shops, offices and other places within {NEAR_KM} km")
tiles[3].caption(f"Usual: {typical['places']:,.0f}")

left, right = st.columns(2, gap="large")
with left:
    zone = store["zone"] if isinstance(store["zone"], list) else None
    around = stores_around(stores, store["lat"], store["lon"], city, 3)
    st.pydeck_chart(store_map(store, around, app, zone), height=430)
    st.caption(f"Orange: this store. Black: other {app} stores. Grey: rivals. The circle reaches {NEAR_KM} km in every direction."
               + (" The blue shape is its real delivery area." if zone else ""))
with right:
    st.markdown(f"**All {len(table)} {app} stores in {city}**")
    chart = pd.DataFrame({"Store": table.title, "Rival stores nearby": table.rivals, "Places around it": table.places,
                          "Picked": table.index == chosen})
    across = {"title": "Rival stores nearby", "scale": alt.Scale(domain=[-0.5, int(table.rivals.max()) + 0.5])}
    up = {"title": "Places around it", "axis": alt.Axis(gridColor="#e4e3dd")}
    axes = {"x": alt.X("Rival stores nearby:Q", axis=alt.Axis(values=list(range(int(table.rivals.max()) + 1)), format="d", grid=False), **across),
            "y": alt.Y("Places around it:Q", **up)}
    tips = ["Store", "Rival stores nearby", alt.Tooltip("Places around it", format=",")]
    line = {"color": "#8c8b85", "strokeDash": [4, 4]}
    st.altair_chart(alt.layer(
        alt.Chart(chart).mark_rule(**line).encode(x=alt.X("median(Rival stores nearby):Q", **across)),
        alt.Chart(chart).mark_rule(**line).encode(y=alt.Y("median(Places around it):Q", **up)),
        alt.Chart(chart[~chart.Picked]).mark_circle(size=70, color="#2a78d6", opacity=0.55).encode(**axes, tooltip=tips),
        alt.Chart(chart[chart.Picked]).mark_circle(size=230, color="#eb6834", stroke="white", strokeWidth=2, opacity=1).encode(**axes, tooltip=tips),
    ).properties(height=390), width="stretch")
    st.caption("Top left is the best mix: busy, with fewer rivals. Dashed lines show the middle store. Orange is the store you picked.")

facts = COMPANY_ORDERS[app]
with st.container(border=True):
    st.markdown(f"**What about its orders?** No company publishes orders for a single store, so this page doesn't guess them. "
                f"Across all of India, {app} averaged **{facts['orders']} orders a day per store** in {facts['when']} "
                f"([{facts['how']}]({facts['link']})). That is a company average, not this store.")

st.subheader("Compare every store")
st.dataframe(table.sort_values(["group", "places"], ascending=[True, False])[
    ["title", "group", "rivals", "nearest_rival", "nearest_own", "places", "food", "offices", "fit"]], hide_index=True, width="stretch",
    column_config={"title": "Store", "group": "Position", "rivals": "Rivals nearby",
                   "nearest_rival": st.column_config.NumberColumn("Nearest rival", format="%.1f km"),
                   "nearest_own": st.column_config.NumberColumn(f"Nearest {app}", format="%.1f km"),
                   "places": st.column_config.NumberColumn("Places around", format="localized"),
                   "food": st.column_config.NumberColumn("Food places", format="localized"),
                   "offices": st.column_config.NumberColumn("Offices", format="localized"),
                   "fit": st.column_config.NumberColumn("Location score", format="%.0f", help="If this store weren't there, the model would score its spot above this % of the city's areas.")})
