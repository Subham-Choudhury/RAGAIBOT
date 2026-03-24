from pathlib import Path
import shutil

from dotenv import find_dotenv, load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(find_dotenv())

DATA_PATH = Path("data")
DB_FAISS_PATH = "vectorstore/db_faiss"


def load_pdf_files(data_path=DATA_PATH):
    loader = DirectoryLoader(str(data_path), glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents


def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks


def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def clear_vector_store(db_path=DB_FAISS_PATH):
    vectorstore_path = Path(db_path)
    if vectorstore_path.exists():
        shutil.rmtree(vectorstore_path)


def rebuild_vector_store(data_path=DATA_PATH, db_path=DB_FAISS_PATH):
    data_path = Path(data_path)
    data_path.mkdir(parents=True, exist_ok=True)

    documents = load_pdf_files(data_path=data_path)
    if not documents:
        clear_vector_store(db_path=db_path)
        return {
            "document_count": 0,
            "chunk_count": 0,
            "db_path": str(Path(db_path)),
        }

    text_chunks = create_chunks(extracted_data=documents)
    if not text_chunks:
        raise ValueError("No text chunks could be created from the PDF files.")

    vectorstore_path = Path(db_path)
    vectorstore_path.parent.mkdir(parents=True, exist_ok=True)

    db = FAISS.from_documents(text_chunks, get_embedding_model())
    db.save_local(str(vectorstore_path))

    return {
        "document_count": len(documents),
        "chunk_count": len(text_chunks),
        "db_path": str(vectorstore_path),
    }


if __name__ == "__main__":
    result = rebuild_vector_store()
    print("length of documents:", result["document_count"])
    print("length of chunks:", result["chunk_count"])
