"""The Gemini key, and limits that keep the free quota from running out."""

from datetime import date

import streamlit as st
from google import genai

import ask

PER_VISITOR, PER_DAY = 15, 200


def has_key():
    try:
        return bool(st.secrets.get("GEMINI_API_KEY"))
    except FileNotFoundError:  # no secrets file on this computer
        return False


@st.cache_resource
def day_counter():
    """One count of today's AI requests, shared by all visitors."""
    return {"day": None, "used": 0}


def client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"], http_options={"retry_options": {"attempts": 1}})


@st.cache_data(show_spinner=False, max_entries=500)
def saved_reply(kind, facts, question):
    """The same request a second time costs nothing. Failures raise an error, so they are never saved."""
    day_counter()["used"] += 1
    st.session_state["ai_used"] = st.session_state.get("ai_used", 0) + 1
    if kind == "read":
        return ask.read_with_ai(client(), question)
    rules = ask.EXPLAIN_RULES if kind == "explain" else ask.FOLLOW_UP_RULES
    answer = ask.write_answer(client(), rules, facts, question)
    if answer is None:
        raise ValueError("the reply kept using numbers that are not in the data")
    return answer


def ask_ai(kind, facts="", question=""):
    """Returns (reply, problem). One of them is always None."""
    counter = day_counter()
    if counter["day"] != date.today():
        counter.update(day=date.today(), used=0)
    if st.session_state.get("ai_used", 0) >= PER_VISITOR or counter["used"] >= PER_DAY:
        return None, "The free AI limit is used up for now. The list and its reasons still work."
    try:
        return saved_reply(kind, facts, question), None
    except Exception as problem:
        print("Gemini request failed:", type(problem).__name__, problem)  # visible only in the app's logs
        return None, "The AI couldn't answer that just now. The list and its reasons still work."
