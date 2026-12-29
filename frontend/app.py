import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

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

st.subheader("AI Chat")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Send a message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = json.dumps(
        {"messages": st.session_state.messages[-20:]}
    ).encode("utf-8")
    request = Request(
        f"{api_base_url}/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
        reply = result["reply"]
        st.session_state.messages.append(
            {"role": "assistant", "content": reply}
        )
        with st.chat_message("assistant"):
            st.markdown(reply)
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body)["detail"]
        except (json.JSONDecodeError, KeyError, TypeError):
            detail = error.reason
        st.error(f"Chat request failed ({error.code}): {detail}")
    except URLError as error:
        st.error(f"Could not connect to the API: {error}")
