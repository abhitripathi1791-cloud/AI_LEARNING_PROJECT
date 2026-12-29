import json
import os
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st

api_base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="AI Learning Project")
st.title("AI Learning Project")
st.write(
    "A learning project for building an AI chatbot with document RAG, "
    "bounded agents, machine learning, and multimodal features."
)

st.subheader("Backend connection")
st.caption(f"API: {api_base_url}")

try:
    with urlopen(f"{api_base_url}/health", timeout=5) as response:
        health = json.load(response)
    if health.get("status") == "ok":
        st.success("FastAPI backend is available.")
    else:
        st.error(f"Unexpected health response: {health}")
except URLError as error:
    st.error(f"Could not connect to the API: {error}")

st.info("The chatbot and other AI features will be added in later milestones.")
