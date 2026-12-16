import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA, LLMChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
import os

# --- Streamlit Page Config ---
st.set_page_config(
    page_icon="🤖",
    page_title="AI Coding Assistant",
    layout="centered"
)

st.title("🤖 AI Coding Assistant")

# --- Sidebar ---
st.sidebar.title("Set Your Assistant Mode")
modes = ["general", "generate", "explain", "debug"]
mode = st.sidebar.selectbox("Select your mode", options=modes)
file = st.sidebar.file_uploader("Upload a text or code file",)

# --- Load API Key ---
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")


# --- Initialize LLM & Embeddings ---
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- Read File Content ---
file_contents = None
if file:
    file_contents = file.read().decode("utf-8")
    st.subheader("📄 File Preview")
    st.code(file_contents[:1500])  # show first part for readability

# --- Query Input ---
query = st.text_input("💬 Enter your query")
# --- Process and Build RAG Pipeline ---
if file_contents:
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(file_contents)

    # Create FAISS vector store
    vector_store = FAISS.from_texts(texts=chunks, embedding=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "You are an AI coding assistant. The user has selected the mode: '{mode}'.\n\n"
        "Here is some context from the uploaded file:\n{context}\n\n"
        "Now answer this question helpfully:\n{question}"
    ),
    partial_variables={"mode": mode}  # mode is fixed per run via partial
)

llm_chain = LLMChain(llm=llm, prompt=prompt)
combine_chain = StuffDocumentsChain(llm_chain=llm_chain, document_variable_name="context")

qa = RetrievalQA(
    retriever=retriever,
    combine_documents_chain=combine_chain
)

button=st.button(label="submit your query")
if query and button:
    with st.spinner("🤔 Thinking..."):
        response = qa.invoke({"query": query})
        st.subheader("🧠 Assistant Response:")
        st.write(response["result"])
