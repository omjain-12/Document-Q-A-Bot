import asyncio
import os
import time
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_SYSTEM_MESSAGE,
    MODEL_OPTIONS,
    RETRIEVER_K,
    build_prompt_template,
)
from src.data_loader import load_and_chunk_document
from src.embeddings import get_embeddings
from src.qa import get_chat_model, stream_answer
from src.vector_store import build_retriever


load_dotenv()

try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "document_name" not in st.session_state:
        st.session_state.document_name = None


def configure_page():
    st.set_page_config(
        page_title="Document RAG Assistant",
        page_icon="📄",
        layout="centered",
    )
    st.title("Document RAG Assistant")
    st.caption("Upload a PDF or text file and chat with its contents.")


def sidebar_controls():
    st.sidebar.header("Configuration")
    api_key = st.sidebar.text_input(
        "Google Gemini API key",
        type="password",
        placeholder="Enter your key",
        value=st.session_state.get("api_key", ""),
    )
    if api_key:
        st.session_state.api_key = api_key
        os.environ["GOOGLE_API_KEY"] = api_key

    model = st.sidebar.selectbox("Generation model", MODEL_OPTIONS, index=0)
    st.session_state.model = model

    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.messages = [SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)]
        st.experimental_rerun()

    st.sidebar.divider()
    st.sidebar.metric(
        "Messages", max(len(st.session_state.messages) - 1, 0)
    )
    st.sidebar.metric(
        "Document",
        "Ready" if st.session_state.retriever else "Not processed",
    )

    if len(st.session_state.messages) > 1:
        chat_text = ""
        for msg in st.session_state.messages[1:]:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            chat_text += f"{role}: {msg.content}\n\n"
        st.sidebar.download_button(
            "Download chat",
            chat_text,
            f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "text/plain",
            use_container_width=True,
        )

    st.sidebar.divider()
    uploaded_file = st.sidebar.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        help="Process one document at a time.",
    )
    return api_key, model, uploaded_file


def process_document(uploaded_file, api_key):
    if not api_key:
        st.error("Add your Google Gemini API key in the sidebar before processing.")
        return
    if not uploaded_file:
        st.error("Upload a PDF or TXT file first.")
        return

    with st.spinner("Processing document..."):
        try:
            chunks = load_and_chunk_document(
                uploaded_file, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
            )
            embeddings = get_embeddings(api_key)
            retriever = build_retriever(chunks, embeddings, k=RETRIEVER_K)

            st.session_state.retriever = retriever
            st.session_state.document_name = uploaded_file.name
            st.session_state.messages = [
                SystemMessage(content=DEFAULT_SYSTEM_MESSAGE)
            ]
            st.success("Document ready for questions.")
            time.sleep(0.4)
            st.experimental_rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to process document: {exc}")


def display_chat_history():
    for message in st.session_state.messages[1:]:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(message.content)


def handle_chat(chat_model, prompt_template):
    user_prompt = st.chat_input("Ask about the document...")
    if not user_prompt:
        return
    if not st.session_state.retriever:
        st.warning("Process a document before asking questions.")
        return

    st.session_state.messages.append(HumanMessage(content=user_prompt))
    with st.chat_message("user"):
        st.write(user_prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        try:
            for chunk in stream_answer(
                question=user_prompt,
                retriever=st.session_state.retriever,
                chat_model=chat_model,
                prompt_template=prompt_template,
            ):
                if chunk.strip():
                    full_response += chunk
                    placeholder.markdown(full_response + "▌")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Generation failed: {exc}")
            st.session_state.messages.append(AIMessage(content=str(exc)))
            return

        if full_response.strip():
            placeholder.markdown(full_response)
            st.session_state.messages.append(AIMessage(content=full_response))
        else:
            placeholder.warning("No response received. Try another question or model.")

    st.experimental_rerun()


def main():
    init_session_state()
    configure_page()

    api_key, model, uploaded_file = sidebar_controls()

    col1, col2 = st.columns(2)
    with col1:
        if uploaded_file:
            st.success(f"File ready: {uploaded_file.name}")
    with col2:
        if st.button("Process document", use_container_width=True):
            process_document(uploaded_file, api_key)

    chat_model = None
    if api_key:
        chat_model = get_chat_model(model, api_key)

    display_chat_history()

    if chat_model is None:
        st.info("Enter your API key to start chatting.")
        return

    prompt_template = build_prompt_template()
    handle_chat(chat_model, prompt_template)


if __name__ == "__main__":
    main()
