"""Run with:  pytest   (needs internet, because the store list is read from GitHub)"""

import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import ask  # noqa: E402
import predictor  # noqa: E402
from stores import APART_KM, APPS, CITIES, load_stores  # noqa: E402


@pytest.fixture(scope="module")
def stores():
    return load_stores()


@pytest.mark.parametrize("question, app, city, count", [
    ("I want to open 2 new Blinkit stores in Bangalore", "Blinkit", "Bengaluru", 2),
    ("mujhe pune me zepto ke teen store kholne hai", "Zepto", "Pune", 3),
    ("next instamart store in greater noida", "Instamart", "Greater Noida", None),
    ("swiggy ahmedabd two new dark stores", "Instamart", "Ahmedabad", 2),
    ("blinkit in kochi", "Blinkit", None, None),
    ("open a zepto store in gurugram within 2 km of the metro", "Zepto", "Gurgaon", 1),
])
def test_questions_are_understood(question, app, city, count):
    found = ask.read_question(question)
    assert (found["app"], found["city"], found["how_many"]) == (app, city, count)


def test_flipkart_is_not_swapped_silently():
    found = ask.read_question("5 flipkart minutes stores in delhi")
    assert found["app"] is None and found["not_ready"] == "Flipkart Minutes"


@pytest.mark.parametrize("city", CITIES)
def test_suggestions_keep_their_distance(city):
    for app in APPS:
        picks = predictor.suggest(app, city, 10)
        assert picks and all(p["gap"] >= 1.2 for p in picks)
        assert [p["fit"] for p in picks] == sorted((p["fit"] for p in picks), reverse=True)
        for i, a in enumerate(picks):
            assert all(np.hypot(a["x"] - b["x"], a["y"] - b["y"]) >= APART_KM for b in picks[:i])


def test_reasons_match_the_store_list(stores):
    """Counts the rivals again from the raw list, rather than trusting the saved numbers."""
    for app, city in [("Blinkit", "Bengaluru"), ("Zepto", "Noida"), ("Instamart", "Thane")]:
        for pick in predictor.suggest(app, city, 5):
            around = predictor.stores_around(stores, pick["lat"], pick["lon"], city)
            assert (around.app != app).sum() == pick["rivals"]
            assert (around.app == app).sum() == 0 or pick["gap"] < 1.5


def test_made_up_numbers_are_caught():
    facts = "3 rival stores within 1.5 km. 4,594 places."
    assert not ask.made_up_numbers("It has 3 rivals within 1.5 km and 4,594 places.", facts)
    assert ask.made_up_numbers("It would get 1,300 orders a day.", facts) == {"1300"}


class StandInAI:
    """Replies like Gemini would, so the checks can be tested without a key."""

    def __init__(self, *replies):
        self.replies, self.interactions = list(replies), self

    def create(self, **_):
        return type("Reply", (), {"output_text": self.replies.pop(0)})()


def test_ai_gets_one_more_try_then_is_dropped():
    good, bad = '{"answer": "It has 3 rivals."}', '{"answer": "It gets 900 orders."}'
    assert ask.write_answer(StandInAI(bad, good), "", "3 rivals") == "It has 3 rivals."
    assert ask.write_answer(StandInAI(bad, bad), "", "3 rivals") is None


def test_follow_up_finds_the_named_area():
    areas = predictor.areas_for("Blinkit", "Bengaluru")
    facts = ask.facts_about("why not whitefield?", areas, "Blinkit", lambda row: predictor.reasons(row, "Blinkit", "Bengaluru", 2))
    assert facts.startswith("Best spot in Whitefield")


def test_every_store_has_a_position(stores):
    for app in APPS:
        for city in CITIES:
            table = predictor.store_table(stores, app, city)
            assert table.empty or (table.group.isin(predictor.MEANING).all() and table.title.is_unique)


@pytest.mark.parametrize("page", [None, "views/store_check.py", "views/how_it_works.py"])
def test_pages_open(page):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    if page:
        app.switch_page(page).run()
    assert not app.exception


def test_question_changes_the_list():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.text_input(key="question").set_value("4 zepto stores in kolkata")
    app.button[0].click().run()
    assert not app.exception
    assert app.selectbox(key="app_choice").value == "Zepto" and app.number_input(key="count_choice").value == 4
    assert app.subheader[0].value == "Priority list for Zepto in Kolkata"


def test_ai_answers_reach_the_page(monkeypatch):
    import ai_access
    replies = StandInAI('{"answer": "Domlur is a strong option."}', '{"answer": "Whitefield scores lower."}')
    monkeypatch.setattr(ai_access, "client", lambda: replies)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.secrets["GEMINI_API_KEY"] = "stand-in"
    app.run()
    app.text_input(key="question").set_value("2 blinkit stores in bangalore")
    app.button[0].click().run()
    assert "Domlur is a strong option." in [m.value for m in app.markdown]
    app.text_input[1].set_value("Why not Whitefield?")
    next(b for b in app.button if b.label == "Ask").click().run()
    assert not app.exception and "Whitefield scores lower." in [m.value for m in app.markdown]


def test_page_still_works_when_the_ai_fails(monkeypatch):
    import ai_access
    monkeypatch.setattr(ai_access, "client", lambda: StandInAI())
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.secrets["GEMINI_API_KEY"] = "stand-in"
    app.run()
    app.text_input(key="question").set_value("3 zepto stores in jaipur")
    app.button[0].click().run()
    assert not app.exception and app.subheader[0].value == "Priority list for Zepto in Jaipur"
