"""Tiny Streamlit front end for Triage77. Run: streamlit run app.py"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.router import TicketRouter

st.set_page_config(page_title="Triage77 - Banking Support Router", page_icon=":speech_balloon:", layout="centered")


@st.cache_resource
def get_router() -> TicketRouter:
    return TicketRouter()


st.title("Triage77")
st.caption("Routes a banking support message to one of 77 intents, or sends it to a person when the model is unsure.")

examples = [
    "My card has not arrived and it has been two weeks",
    "Why is there a pending charge on my account?",
    "I want to change the PIN on my card",
    "Can you send me a statement for last month?",
]
text = st.text_area("Customer message", value=examples[0], height=110)
if st.button("Route ticket", type="primary") and text.strip():
    try:
        router = get_router()
    except Exception as exc:  # keeps the demo usable when the artifact is missing
        st.error(f"Model could not be loaded: {exc}")
        st.stop()
    result = router.predict(text.strip())[0]
    if result["route"] == "auto_route":
        st.success(f"Auto-route to **{result['label']}** ({result['confidence']:.1%} confidence)")
    else:
        st.warning(f"Send to human review - best guess **{result['label']}** ({result['confidence']:.1%})")
    st.dataframe(
        pd.DataFrame(result["top_k"]).rename(columns={"label": "intent", "confidence": "probability"}),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Auto-route threshold: {router.threshold:.0%}. Low-confidence tickets should be reviewed, not guessed.")
