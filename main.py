"""Streamlit interface for the Python documentation RAG assistant."""

import hmac
import logging
import time

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from config import (
    APP_ENV,
    APP_PASSWORD,
    MAX_QUESTION_LENGTH,
    MAX_QUESTIONS_PER_MINUTE,
)
from ingestion import ingest_documents
from rag_chain import QuestionValidationError, create_rag_chain
from vector_store import create_vector_store


LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def get_rag_chain():
    """Cache the model and retriever until the index is rebuilt."""
    return create_rag_chain()


def require_login() -> None:
    """Require the configured password in production or when one is set."""
    if not APP_PASSWORD:
        return
    if st.session_state.get("authenticated"):
        return

    st.title("Python Documentation RAG")
    with st.form("login"):
        password = st.text_input("Application password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(password, APP_PASSWORD):
            st.session_state.authenticated = True
            st.rerun()
        st.error("The password is incorrect.")
    st.stop()


st.set_page_config(
    page_title="Python Documentation RAG",
    page_icon="🐍",
)

if APP_ENV == "production" and not APP_PASSWORD:
    st.error("Set APP_PASSWORD before starting the app in production mode.")
    st.stop()

require_login()

st.title("🐍 Python Documentation RAG")
st.write("Ask questions using your local Python documentation.")


with st.sidebar:
    st.header("Knowledge Base")

    if st.button("Build Vector Store"):
        try:
            with st.spinner("Loading and processing documents..."):
                chunks = ingest_documents()
                create_vector_store(chunks)
            get_rag_chain.clear()
            st.success(f"Vector store created with {len(chunks)} chunks.")
        except Exception:
            LOGGER.exception("Vector store build failed")
            st.error(
                "Could not build the knowledge base. Check the PDF files, "
                "NVIDIA configuration, and server logs."
            )


if "messages" not in st.session_state:
    st.session_state.messages = []
if len(st.session_state.messages) > 100:
    st.session_state.messages = st.session_state.messages[-100:]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input(
    "Ask a Python question...",
    max_chars=MAX_QUESTION_LENGTH,
)

if question:
    if not question.strip():
        st.warning("Enter a question before submitting.")
        st.stop()
    if len(question) > MAX_QUESTION_LENGTH:
        st.warning(f"Questions must be {MAX_QUESTION_LENGTH} characters or fewer.")
        st.stop()

    now = time.monotonic()
    request_times = [
        timestamp
        for timestamp in st.session_state.get("request_times", [])
        if now - timestamp < 60
    ]
    if len(request_times) >= MAX_QUESTIONS_PER_MINUTE:
        st.warning("You have reached the question limit. Wait a minute and try again.")
        st.stop()
    request_times.append(now)
    st.session_state.request_times = request_times

    history = [
        HumanMessage(content=message["content"])
        if message["role"] == "user"
        else AIMessage(content=message["content"])
        for message in st.session_state.messages
        if message["role"] in {"user", "assistant"}
    ][-8:]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    try:
        with st.spinner("Searching documentation..."):
            answer = get_rag_chain().invoke(
                {"question": question, "chat_history": history}
            )

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        with st.chat_message("assistant"):
            st.markdown(answer)
    except FileNotFoundError:
        st.warning("Build the vector store before asking questions.")
    except QuestionValidationError as error:
        st.warning(str(error))
    except Exception:
        LOGGER.exception("Question answering failed")
        st.error("The question could not be answered. Check server logs and try again.")
