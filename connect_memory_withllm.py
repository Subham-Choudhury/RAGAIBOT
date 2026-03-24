import os

from dotenv import find_dotenv, load_dotenv
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.utils.secret_handling import SecretStr
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(find_dotenv())

DB_FAISS_PATH = "vectorstore/db_faiss"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"
NO_CONTEXT_RESPONSE = "I don't know based on the available medical reference."
RELEVANCE_THRESHOLD = 0.35
TOP_K = 4

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are Medibot, a retrieval-grounded healthcare assistant.

            Use only the medical reference context below to answer the user's question.
            If the context is missing, weak, or does not contain the answer, say exactly:
            "I don't know based on the available medical reference."
            
            Do not invent facts. Do not use outside knowledge. Keep the answer concise.
            
            Medical reference context:
            {context}""",
        ),
        ("human", "{input}"),
    ]
)


def get_vector_store():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embedding_model,
        allow_dangerous_deserialization=True,
    )
    return db


def get_llm():
    groq_api_key = os.environ.get("GROQ_API_KEY")
    return ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0.1,
        max_tokens=512,
        api_key=SecretStr(groq_api_key),
    )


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


def answer_question(user_query):
    vectorstore = get_vector_store()
    relevant_docs = retrieve_relevant_docs(vectorstore, user_query)
    if not relevant_docs:
        return NO_CONTEXT_RESPONSE, []

    combine_docs_chain = create_stuff_documents_chain(get_llm(), RAG_PROMPT)
    answer = combine_docs_chain.invoke(
        {
            "input": user_query,
            "context": relevant_docs,
        }
    )
    if not isinstance(answer, str):
        answer = NO_CONTEXT_RESPONSE
    return answer.strip(), relevant_docs


if __name__ == "__main__":
    user_query = input("Ask your question: ")
    answer, docs = answer_question(user_query)
    print("Answer:", answer)
    print("Source documents:")
    for doc in docs:
        print(f"\n*** -{doc.metadata} -> {doc.page_content[:500]}....\n")
