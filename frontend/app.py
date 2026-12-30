import os

import requests
import streamlit as st

api_base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _show_request_error(action: str, error: requests.RequestException) -> None:
    response = error.response
    if response is None:
        st.error(f"{action}: {error}")
        return

    try:
        payload = response.json()
    except ValueError:
        detail = response.text or response.reason
    else:
        detail = (
            payload.get("detail", response.text)
            if isinstance(payload, dict)
            else response.text
        )
    st.error(f"{action} (HTTP {response.status_code}): {detail}")


st.set_page_config(page_title="AI Learning Project")
st.title("AI Learning Project")
st.write(
    "A learning project for building an AI chatbot with document RAG, "
    "bounded agents, machine learning, and multimodal features."
)

st.subheader("Backend connection")
st.caption(f"API: {api_base_url}")

try:
    health_response = requests.get(f"{api_base_url}/health", timeout=5)
    health_response.raise_for_status()
    health = health_response.json()
    if health.get("status") == "ok":
        st.success("FastAPI backend is available.")
    else:
        st.error(f"Unexpected health response: {health}")
except requests.RequestException as error:
    _show_request_error("Could not check the API health", error)

st.subheader("Document Q&A")
uploaded_file = st.file_uploader(
    "Upload a UTF-8 text or Markdown document",
    type=["txt", "md"],
)
if st.button("Upload and index", disabled=uploaded_file is None):
    if uploaded_file is not None:
        try:
            response = requests.post(
                f"{api_base_url}/documents",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    )
                },
                timeout=120,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            _show_request_error("Could not upload the document", error)
        else:
            document = response.json()
            st.success(
                f"Indexed {document['filename']} "
                f"({document['chunk_count']} text chunks)."
            )
            st.rerun()

try:
    documents_response = requests.get(f"{api_base_url}/documents", timeout=10)
    documents_response.raise_for_status()
    documents = documents_response.json()
except requests.RequestException as error:
    _show_request_error("Could not load documents", error)
    documents = []

if documents:
    selected_document = st.selectbox(
        "Choose a document",
        documents,
        format_func=lambda document: (
            f"{document['filename']} ({document['chunk_count']} chunks)"
        ),
    )
    with st.form("document-question-form"):
        question = st.text_input("Ask a question about this document")
        question_submitted = st.form_submit_button("Ask")

    if question_submitted:
        if not question.strip():
            st.error("Enter a question first.")
        else:
            try:
                answer_response = requests.post(
                    f"{api_base_url}/documents/"
                    f"{selected_document['document_id']}/questions",
                    json={"question": question},
                    timeout=90,
                )
                answer_response.raise_for_status()
                answer_result = answer_response.json()
            except requests.RequestException as error:
                _show_request_error("Could not answer the question", error)
            else:
                st.markdown(answer_result["answer"])
                with st.expander("Retrieved sources"):
                    if not answer_result["sources"]:
                        st.write("No relevant sources were found.")
                    for source in answer_result["sources"]:
                        st.markdown(
                            f"{source['reference']} **{source['filename']}** "
                            f"(chunk {source['chunk_index'] + 1}, "
                            f"similarity {source['score']:.3f})"
                        )
                        st.text(source["excerpt"])

    st.subheader("Document research agent")
    st.caption(
        "The agent can search this document with a read-only tool "
        "and summarize the evidence."
    )
    with st.form("document-agent-form"):
        agent_task = st.text_area(
            "What should the agent find or summarize?",
            max_chars=1000,
            placeholder="Summarize the main points about ...",
        )
        agent_submitted = st.form_submit_button("Run agent")

    if agent_submitted:
        if not agent_task.strip():
            st.error("Enter a task for the agent.")
        else:
            try:
                agent_response = requests.post(
                    f"{api_base_url}/agent/tasks",
                    json={
                        "document_id": selected_document["document_id"],
                        "task": agent_task,
                    },
                    timeout=120,
                )
                agent_response.raise_for_status()
                agent_result = agent_response.json()
            except requests.RequestException as error:
                _show_request_error("Document agent task failed", error)
            else:
                st.markdown(agent_result["answer"])
                with st.expander("Agent activity and sources"):
                    for step in agent_result["trace"]:
                        st.write(
                            f"Step {step['step']}: {step['tool_name']} "
                            f"found {step['result_count']} passage(s)"
                        )
                    for source in agent_result["sources"]:
                        st.markdown(
                            f"{source['reference']} **{source['filename']}** "
                            f"(chunk {source['chunk_index'] + 1})"
                        )
                        st.text(source["excerpt"])

    confirm_delete = st.checkbox(
        f"Confirm permanent deletion of {selected_document['filename']}"
    )
    if st.button("Delete selected document", disabled=not confirm_delete):
        try:
            delete_response = requests.delete(
                f"{api_base_url}/documents/{selected_document['document_id']}",
                timeout=10,
            )
            delete_response.raise_for_status()
        except requests.RequestException as error:
            _show_request_error("Could not delete the document", error)
        else:
            st.success("Document and its indexed chunks were deleted.")
            st.rerun()
else:
    st.info("Upload a .txt or .md document to start asking questions.")

st.divider()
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

    try:
        response = requests.post(
            f"{api_base_url}/chat",
            json={"messages": st.session_state.messages[-20:]},
            timeout=90,
        )
        response.raise_for_status()
        reply = response.json()["reply"]
    except requests.RequestException as error:
        _show_request_error("Chat request failed", error)
    else:
        st.session_state.messages.append(
            {"role": "assistant", "content": reply}
        )
        with st.chat_message("assistant"):
            st.markdown(reply)
