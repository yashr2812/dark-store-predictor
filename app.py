"""Dark store predictor. Run it with:  streamlit run app.py"""

import requests
import streamlit as st

from stores import load_stores

st.set_page_config(page_title="Dark store predictor", page_icon=":material/storefront:", layout="wide")
st.html("<style>.block-container { padding-top: 4rem; }</style>")  # less empty space above the title


@st.cache_data(ttl="1d", show_spinner="Loading the store list")
def stores_today():
    return load_stores()


try:
    st.session_state["stores"] = stores_today()
except requests.RequestException:
    st.error("The store list couldn't be loaded from GitHub. Please refresh in a minute.")
    st.stop()

st.navigation([
    st.Page("views/open_next.py", title="Where to open next", icon=":material/add_location_alt:", default=True),
    st.Page("views/store_check.py", title="Store check", icon=":material/storefront:"),
    st.Page("views/how_it_works.py", title="How it works", icon=":material/science:"),
], position="top").run()
