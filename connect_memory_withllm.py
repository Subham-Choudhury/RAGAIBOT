import os

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS 



#setup llm(mistral with huggingface endpoint)
HF_TOKEN = os.environ.get("HF_TOKEN") 
huggingface_repo_id = "mistralai/Mistral-7B-Instruct-v0.3"


def load_llm(huggingface_repo_id):
    llm = HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        temperature=0.7,
        model_kwargs=
        {
            "tokern": HF_TOKEN,
            "max_new_tokens": 512,
        }
    )
    return llm


#connect llm with vector store and create chain

custom_prompt_template = """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, say you don't know, don't try to make up an answer. 
Context: {context}
Question: {question}

start answer with "Answer: " and then provide the answer."""

def set_custom_prompt_template(custom_prompt_template):
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=custom_prompt_template
    )
    return prompt


#load database
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)


# the chain is degraded
qa_chain = RetrievalQA.from_chain_type(
    llm=load_llm(huggingface_repo_id),
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt":set_custom_prompt_template(custom_prompt_template)}
)

#test the chain
user_query = input("Ask your question: ")
response = qa_chain.invoke({"query": user_query})
print("Answer:", response["result"])
print("Source documents:", response['source_documents'])


