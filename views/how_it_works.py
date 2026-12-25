"""Page 3: the method, the test and the limits, in plain words."""

import altair as alt
import pandas as pd
import streamlit as st

from predictor import TEST
from stores import OWN_GAP_KM

best, rivals, luck = (TEST["overall"][k] for k in ("model", "most rivals", "random"))

st.title("How it works")
st.markdown(f"""
1. **Cut each city into small squares**, 0.5 km wide. The 30 cities have 41,450 squares with enough going on in them.
2. **Describe each square**: rival stores nearby, the app's own nearest store, and the shops, offices and food places around it.
3. **Learn from the other cities.** For each app, the model studies where that app already has stores. It never studies the city it is scoring.
4. **Rank the squares.** Suggestions stay {OWN_GAP_KM} km from the app's own stores unless you change that, and 1.5 km from each other.
5. **Explain.** The AI reads the question and puts the reasons into words. It never picks a location, and an answer with a number that isn't in the data is thrown away.
""")

st.subheader("Does it work?")
st.write(f"Some real stores were hidden, and each method had to find them again. This was repeated {TEST['rounds']} times, "
         f"with {TEST['hidden_total']:,} hidden stores in total.")
chart = pd.DataFrame({"Method": ["This model", "Go where rivals are", "Random areas"], "Found": [best, rivals, luck]})
bars = alt.Chart(chart).encode(y=alt.Y("Method:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
                               x=alt.X("Found:Q", title="Hidden stores found within 1 km, out of 100", axis=alt.Axis(grid=False, tickCount=5), scale=alt.Scale(domain=[0, 40])))
st.altair_chart((bars.mark_bar(color="#2a78d6", height=24, cornerRadiusEnd=4) + bars.mark_text(align="left", dx=6, fontSize=14).encode(text=alt.Text("Found:Q", format=".0f")))
                .properties(height=170), width="stretch")
st.write(f"The model beat random areas in {TEST['cities_better_than_random']} of {TEST['cities_tested']} cities. It is weaker where an app has few stores.")
with st.expander("Results for every city"):
    cities = pd.DataFrame(TEST["by_city"]).T.sort_values("hidden_each_round", ascending=False)
    st.dataframe(cities.rename(columns={"model": "This model", "most rivals": "Go where rivals are", "random": "Random areas",
                                        "hidden_each_round": "Stores hidden each time"}), width="stretch")

st.subheader("What it can't tell you")
st.markdown("""
- **Orders, rent and profit.** No company publishes them for a single store. A high score means "stores like this usually open in places like this", not "this will make money".
- **Stores opened after March 2026.** Check the apps before acting on a suggestion.
- **Flipkart Minutes.** Its stores aren't in the list yet.
- **People living nearby.** Two open population maps were tried, but they showed almost nobody in south and east Bengaluru. So the model uses shops, offices and food places instead.
""")

st.subheader("Where the data comes from")
st.markdown("""
- **Dark stores:** [Jatin Banga's published list](https://github.com/jatin-dot-py/darkstores), March 2026: Blinkit, Zepto and Swiggy Instamart. It is loaded from the author's page and not copied here.
- **Shops, offices and food places:** [Overture Maps](https://docs.overturemaps.org/guides/places/), December 2026 release.
- **The 30 cities:** those with the most dark stores in [QuickCommerceMap's city table](https://quickcommercemap.com/dark-stores-by-city).
""")
