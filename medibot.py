from connect_memory_withllm import HF_TOKEN
import streamlit as st


from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEndpoint

DB_FAISS_PATH = "vectorstore/db_faiss"
@st.cache_resource
def get_vector_store():
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

def set_custom_prompt_template(custom_prompt_template):
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=custom_prompt_template
    )
    return prompt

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

def main():
    st.title("Medibot: Your Personal Healthcare Assistant")
    st.write("Welcome to Medibot! I am here to assist you with your healthcare needs. How can I help you today?")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        if message["role"] == "user":
            st.chat_message("user").markdown(message["content"])
        else:
            st.chat_message("assistant").markdown(message["content"])

    prompt=st.chat_input("enter your prompt here")
    
    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        custom_prompt_template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, say you don't know, don't try to make up an answer. 
        Context: {context}
        Question: {question}

        start answer with "Answer: " and then provide the answer."""

        huggingface_repo_id = "mistralai/Mistral-7B-Instruct-v0.3"

        llm=load_llm(huggingface_repo_id=huggingface_repo_id,HF_TOKEN=HF_TOKEN)

        try:
            vectorestore = get_vector_store()
            if vectorestore is None:
                st.error("Vector store not found. Please create the vector store first.")
            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm(huggingface_repo_id=huggingface_repo_id,HF_TOKEN=HF_TOKEN),
                chain_type="stuff",
                retriever=vectorestore.as_retriever(search_kwargs={"k": 3}),
                return_source_documents=True,
                chain_type_kwargs={"prompt":set_custom_prompt_template(custom_prompt_template)}
            )
            response = qa_chain.invoke({"query": prompt})
            result = response["result"]
            source_documents = response['source_documents']
            result_to_show= result+"\n\n\n Sources: \n"+str(source_documents)
            # response = "hi i am medibot, how can i help you?"  # Placeholder response, replace with actual response from your model
            st.chat_message("assistant").markdown(result_to_show)
            st.session_state.messages.append({"role": "assistant", "content": result_to_show})
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":    
    main()

