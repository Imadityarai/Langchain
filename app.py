import asyncio
import nest_asyncio
import streamlit as st
import os
from dotenv import load_dotenv

# LangChain imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS

from langchain.chains import RetrievalQA, LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain.prompts import PromptTemplate

# Fix for Streamlit asyncio
try:
    asyncio.get_running_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
nest_asyncio.apply()

# Step 1: Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Step 2: Initialize LLM and Embeddings
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step 3: Streamlit UI
st.set_page_config(page_title="RAG with LangChain", page_icon='😊', layout='centered')
st.title("RAG App with LangChain")

uploaded_file = st.file_uploader(label="Upload your file", type=['.pdf', '.txt', '.docx'])

if uploaded_file:
    with st.spinner('File uploading... wait'):
        file_path = f"temp_{uploaded_file.name}"
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.read())

    # Step 4: Load documents
    if uploaded_file.name.endswith(".pdf"):
        loader = PyMuPDFLoader(file_path=file_path)
    elif uploaded_file.name.endswith(".docx"):
        loader = Docx2txtLoader(file_path=file_path)
    else:
        loader = TextLoader(file_path)

    docs = loader.load()

    # Step 5: Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Step 6: Create FAISS vector store
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever()

    # Step 7: Build LLMChain and CombineDocumentsChain
    prompt = PromptTemplate(
        template="Use the following context to answer the question:\n\n{context}\n\nQuestion: {question}\nAnswer:",
        input_variables=["context", "question"]
    )

    llm_chain = LLMChain(llm=llm, prompt=prompt)
    combine_documents_chain = StuffDocumentsChain(
    llm_chain=llm_chain,
    document_variable_name="context"  # THIS IS THE VARIABLE IN YOUR PROMPT THAT RECEIVES THE DOCUMENT
)

    # Step 8: Create RetrievalQA chain
    qa = RetrievalQA(
        retriever=retriever,
        combine_documents_chain=combine_documents_chain,
        return_source_documents=True
    )

    st.success("File processed successfully! You can now ask questions using the RAG model.")

    #user query
    user_query=st.text_input(label="enter your query...")
    if user_query:
            if st.button(label="submit the query"):
             with st.spinner("Fetching Answer...wait for sometime"):
                response=qa(user_query)
                st.subheader("Answer")
                st.write(response['result'])  # <-- correct key

