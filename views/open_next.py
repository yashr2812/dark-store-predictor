"""Page 1: a priority list of areas for the next dark stores."""

import streamlit as st

import ask
from ai_access import ask_ai, has_key
from maps import opening_map
from predictor import TEST, areas_for, reasons, stores_around, suggest
from stores import APPS, CITIES, OWN_GAP_KM

EXAMPLES = ["2 new Blinkit stores in Bangalore", "3 Zepto stores in Pune", "Next Instamart store in Noida"]
stores = st.session_state["stores"]
for name, start in {"app_choice": "Blinkit", "city_choice": "Bengaluru", "count_choice": 3, "gap_choice": OWN_GAP_KM}.items():
    st.session_state[name] = st.session_state.get(name, start)  # also keeps choices when the visitor changes page


def understand(question):
    """Sets the three choices from the visitor's own words, and notes anything it couldn't use."""
    question = question.strip()[:300]
    if not question:
        return
    found, notes = ask.read_question(question), []
    if has_key() and not (found["city"] and (found["app"] or found["not_ready"])):
        reply, _ = ask_ai("read", question=question)
        found = {k: found.get(k) or (reply or {}).get(k) for k in ("app", "city", "how_many", "not_ready", "other_city")}
    if found["not_ready"]:
        notes.append(f"{found['not_ready']} isn't in the store list yet, so I can't score it. Showing {st.session_state['app_choice']} instead.")
    elif found["app"]:
        st.session_state["app_choice"] = found["app"]
    else:
        notes.append(f"You didn't name an app I know, so this is for {st.session_state['app_choice']}.")
    if found["city"]:
        st.session_state["city_choice"] = found["city"]
    else:
        notes.append(f"I couldn't find one of the 30 cities in your question, so this is for {st.session_state['city_choice']}.")
    if found["how_many"]:
        st.session_state["count_choice"] = min(max(found["how_many"], 1), ask.MOST_STORES)
        if found["how_many"] > ask.MOST_STORES:
            notes.append(f"I can list up to {ask.MOST_STORES} areas at a time.")
    st.session_state.update(notes=notes, explain=True, follow_up=None)


def from_box():
    understand(st.session_state["question"])


def from_example():
    if picked := st.session_state["example"]:
        st.session_state["question"] = picked
        understand(picked)
        st.session_state["example"] = None


def chosen_by_hand():
    st.session_state.update(notes=[], explain=False, follow_up=None)


def open_store_check(app, city, store_id):
    st.session_state.update(check_app=app, check_city=city, check_store=store_id, go_to_check=True)


if st.session_state.pop("go_to_check", False):
    st.switch_page("views/store_check.py")

st.title("Where should the next dark store open?")
with st.form("ask", border=False):
    box, button = st.columns([5, 1], vertical_alignment="bottom")
    box.text_input("Ask in your own words", key="question", placeholder="I want to open 2 new Blinkit stores in Bangalore")
    button.form_submit_button("Find areas", type="primary", on_click=from_box, width="stretch")
st.pills("Try one of these", EXAMPLES, key="example", on_change=from_example)

one, two, three, four = st.columns(4)
app = one.selectbox("App", APPS, key="app_choice", on_change=chosen_by_hand,
                    help="Flipkart Minutes isn't in the store list yet, so it can't be scored.")
city = two.selectbox("City", list(CITIES), key="city_choice", on_change=chosen_by_hand)
how_many = three.number_input("New stores", 1, ask.MOST_STORES, key="count_choice", on_change=chosen_by_hand)
own_gap = four.slider(f"Distance from {app}'s own stores", 0.8, 4.0, step=0.2, format="%.1f km", key="gap_choice",
                      on_change=chosen_by_hand, help="A larger distance avoids taking orders from the app's own stores.")
for note in st.session_state.get("notes", []):
    st.info(note)

areas = areas_for(app, city)
picks = suggest(app, city, how_many, own_gap)
if not picks:
    st.warning(f"Every area in {city} is closer than {own_gap:.1f} km to a {app} store. Try a smaller distance.")
    st.stop()
if len(picks) < how_many:
    st.info(f"Only {len(picks)} areas fit that distance.")
facts = ask.facts_for(app, city, picks)

cards, chart = st.columns([1, 1.15], gap="large")
with chart:
    st.pydeck_chart(opening_map(areas, stores, app, city, picks), height=560)
    st.caption(f"Orange: suggested areas. Black: {app} stores. Grey: rival stores. Blue squares: areas that score well, darker is better. "
               "Store list from March 2026.")

with cards:
    st.subheader(f"Priority list for {app} in {city}")
    if has_key():
        if st.session_state.get("explain") or st.button("Explain this list with AI", icon=":material/auto_awesome:"):
            with st.spinner("Writing a short explanation"):
                answer, problem = ask_ai("explain", facts)
            st.write(answer or problem)
    for number, pick in enumerate(picks, 1):
        with st.container(border=True):
            st.markdown(f"**{number}. {pick['title']}**")
            st.markdown("\n".join(f"- {line}" for line in pick["reasons"]))
            for line in pick["watch"]:
                st.caption(f":material/warning: {line}")
            around = stores_around(stores, pick["lat"], pick["lon"], city)
            if len(around):
                with st.expander(f"See the {len(around)} store{'s' * (len(around) > 1)} already here"):
                    for store in around.itertuples():
                        text, link = st.columns([3, 1], vertical_alignment="center")
                        area = store.name if isinstance(store.name, str) else "unnamed area"
                        text.write(f"{store.app}, {area}, {store.away:.1f} km away")
                        if store.city:
                            link.button("Check", key=f"check-{number}-{store.id}", on_click=open_store_check,
                                        args=(store.app, store.city, store.id))

result = TEST["by_city_app"].get(f"{city}|{app}")
if result:
    st.caption(f"How far to trust this: with some real {app} stores in {city} hidden, the model found {result['model']:.0f} in 100 of them "
               f"within 1 km. Random picks found {result['random']:.0f}. It can't see orders, rent or profit.")
else:
    st.caption(f"{app} has too few stores in {city} to test the model there, so treat this list as a first idea.")

if has_key():
    st.divider()
    with st.form("follow_up_form", border=False, clear_on_submit=True):
        box, button = st.columns([5, 1], vertical_alignment="bottom")
        words = box.text_input("Ask about this list", placeholder="Why not Whitefield?", max_chars=300)
        if button.form_submit_button("Ask", width="stretch") and words.strip():
            usual = int(areas.rivals.median())
            more = ask.facts_about(words, areas, app, lambda row: reasons(row, app, city, usual))
            with st.spinner("Checking the numbers"):
                answer, problem = ask_ai("follow_up", f"{facts}\n{more}", words.strip())
            st.session_state["follow_up"] = (words.strip(), answer or problem)
    if st.session_state.get("follow_up"):
        st.markdown(f"**{ask.plain(st.session_state['follow_up'][0])}**")
        st.write(st.session_state["follow_up"][1])
