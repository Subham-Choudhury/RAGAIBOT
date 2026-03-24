import os
import shutil
from pathlib import Path

import streamlit as st
from CREATE_MEMORY_FORLLM import DATA_PATH, rebuild_vector_store
from dotenv import load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"
NO_CONTEXT_RESPONSE = "I don't know based on the available medical reference."
RELEVANCE_THRESHOLD = 0.35
TOP_K = 4
MAX_HISTORY_MESSAGES = 6
PROTECTED_REFERENCE_FILES = {"The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf"}

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Medibot, a retrieval-grounded healthcare assistant.

Use only the medical reference context below to answer the user's question.
If the context is missing, weak, or does not contain the answer, say exactly:
"I don't know based on the available medical reference."

Do not invent facts. Do not use outside knowledge. Keep the answer concise.

Conversation history:
{chat_history}

Medical reference context:
{context}""",
        ),
        ("human", "{input}"),
    ]
)


@st.cache_resource
def get_vector_store():
    if not Path(DB_FAISS_PATH).exists():
        raise ValueError(
            "No indexed PDF references are available. Add a PDF in the sidebar first."
        )

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
    return db


@st.cache_resource
def get_llm():
    groq_api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0.1,
        max_tokens=512,
        api_key=groq_api_key,
    )


def format_chat_history(messages):
    recent_messages = messages[-MAX_HISTORY_MESSAGES:]
    if not recent_messages:
        return "No prior conversation."

    history_lines = []
    for message in recent_messages:
        role = "User" if message["role"] == "user" else "Assistant"
        history_lines.append(f"{role}: {message['content']}")
    return "\n".join(history_lines)


def retrieve_relevant_docs(vectorstore, query):
    docs_and_scores = vectorstore.similarity_search_with_relevance_scores(
        query,
        k=TOP_K,
        fetch_k=20,
    )
    filtered_docs = [
        doc for doc, score in docs_and_scores if score >= RELEVANCE_THRESHOLD
    ]
    return filtered_docs


def generate_answer(vectorstore, llm, user_query, chat_history):
    relevant_docs = retrieve_relevant_docs(vectorstore, user_query)
    if not relevant_docs:
        return NO_CONTEXT_RESPONSE

    combine_docs_chain = create_stuff_documents_chain(llm, RAG_PROMPT)
    response = combine_docs_chain.invoke(
        {
            "input": user_query,
            "chat_history": chat_history,
            "context": relevant_docs,
        }
    )
    return response.strip() if isinstance(response, str) else NO_CONTEXT_RESPONSE


def get_unique_pdf_path(file_name):
    safe_name = Path(file_name).name
    data_directory = Path(DATA_PATH)
    data_directory.mkdir(parents=True, exist_ok=True)

    candidate = data_directory / safe_name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        next_candidate = candidate.with_name(f"{stem}_{counter}{suffix}")
        if not next_candidate.exists():
            return next_candidate
        counter += 1


def save_uploaded_pdf(uploaded_file):
    data_directory = Path(DATA_PATH)
    data_directory.mkdir(parents=True, exist_ok=True)

    destination = get_unique_pdf_path(uploaded_file.name)
    destination.write_bytes(uploaded_file.getvalue())
    return destination


def migrate_uploaded_pdfs_to_data_folder():
    data_directory = Path(DATA_PATH)
    uploads_directory = data_directory / "uploads"
    if not uploads_directory.exists():
        return []

    migrated_files = []
    for pdf_path in sorted(uploads_directory.glob("*.pdf")):
        destination = get_unique_pdf_path(pdf_path.name)
        shutil.move(str(pdf_path), str(destination))
        migrated_files.append(destination.name)

    if not any(uploads_directory.iterdir()):
        uploads_directory.rmdir()

    return migrated_files


def get_user_managed_pdfs():
    data_directory = Path(DATA_PATH)
    data_directory.mkdir(parents=True, exist_ok=True)
    return [
        pdf_path
        for pdf_path in sorted(data_directory.glob("*.pdf"))
        if pdf_path.name not in PROTECTED_REFERENCE_FILES
    ]


def render_reference_manager():
    st.sidebar.header("Reference Library")
    migrated_files = migrate_uploaded_pdfs_to_data_folder()
    if migrated_files:
        rebuild_vector_store()
        get_vector_store.clear()
        st.sidebar.info(
            "Moved user PDFs back into the data folder: "
            + ", ".join(migrated_files)
        )

    user_managed_pdfs = get_user_managed_pdfs()
    if user_managed_pdfs:
        st.sidebar.caption("Your added PDF references")
        for pdf_path in user_managed_pdfs:
            st.sidebar.write(f"- {pdf_path.name}")
    else:
        st.sidebar.caption("No user-added PDF references found yet.")

    uploaded_pdf = st.sidebar.file_uploader(
        "Add a PDF reference",
        type=["pdf"],
        accept_multiple_files=False,
        help="The uploaded PDF will be saved into the data folder and indexed for retrieval.",
    )

    if st.sidebar.button("Upload and index PDF", use_container_width=True):
        if uploaded_pdf is None:
            st.sidebar.warning("Choose a PDF file before uploading.")
            return

        saved_path = None
        try:
            saved_path = save_uploaded_pdf(uploaded_pdf)
            rebuild_result = rebuild_vector_store()
            get_vector_store.clear()
            st.sidebar.success(
                f"Added {saved_path.name} and indexed "
                f"{rebuild_result['chunk_count']} chunks."
            )
            st.rerun()
        except Exception as exc:
            if saved_path is not None and saved_path.exists():
                saved_path.unlink()
            st.sidebar.error(f"Could not index the uploaded PDF: {exc}")

    if user_managed_pdfs:
        file_to_delete = st.sidebar.selectbox(
            "Delete a PDF reference",
            options=[pdf_path.name for pdf_path in user_managed_pdfs],
            index=None,
            placeholder="Select a PDF to delete",
        )

        if st.sidebar.button("Delete selected PDF", use_container_width=True):
            if not file_to_delete:
                st.sidebar.warning("Select a PDF file before deleting.")
                return

            target_path = Path(DATA_PATH) / file_to_delete
            try:
                if target_path.exists():
                    target_path.unlink()
                rebuild_result = rebuild_vector_store()
                get_vector_store.clear()

                if rebuild_result["document_count"] == 0:
                    st.sidebar.success("Deleted the PDF. No reference PDFs remain.")
                else:
                    st.sidebar.success(
                        f"Deleted {file_to_delete} and reindexed "
                        f"{rebuild_result['chunk_count']} chunks."
                    )
                st.rerun()
            except Exception as exc:
                st.sidebar.error(f"Could not delete the PDF: {exc}")


def main():
    st.title("Medibot: Your Personal Healthcare Assistant")
    st.write(
        "Welcome to Medibot! I am here to assist you with your healthcare needs. "
        "How can I help you today?"
    )
    render_reference_manager()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    prompt = st.chat_input("Enter your prompt here")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        try:
            vectorstore = get_vector_store()
            llm = get_llm()
            chat_history = format_chat_history(st.session_state.messages[:-1])
            result = generate_answer(vectorstore, llm, prompt, chat_history)

            st.chat_message("assistant").markdown(result)
            st.session_state.messages.append({"role": "assistant", "content": result})
        except Exception as exc:
            st.error(f"An error occurred: {exc}")


if __name__ == "__main__":
    main()
