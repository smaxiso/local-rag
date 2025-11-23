import streamlit as st
import json
import pathlib
import os
import tempfile
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# --- PAGE CONFIG ---
st.set_page_config(page_title="Local RAG Knowledge Base", layout="wide")
st.title("📚 Chat with Multiple PDFs (Local Knowledge Base)")

# --- STATE MANAGEMENT ---
# Persistent storage paths
DATA_DIR = pathlib.Path(".rag_data")
DATA_DIR.mkdir(exist_ok=True)
CHAT_PATH = DATA_DIR / "chat_history.json"
DOCS_PATH = DATA_DIR / "documents.json"

# Load chat history from disk
def load_chat_history():
    try:
        with open(CHAT_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return []

# Save chat history to disk
def save_chat_history(messages):
    with open(CHAT_PATH, "w") as f:
        json.dump(messages, f)

# Load document store from disk
def load_document_store():
    try:
        with open(DOCS_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}

# Save document store to disk
def save_document_store(doc_store):
    with open(DOCS_PATH, "w") as f:
        json.dump(doc_store, f)
if "messages" not in st.session_state:
    st.session_state.messages = load_chat_history()
if "recent_queries" not in st.session_state:
    st.session_state.recent_queries = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "document_store" not in st.session_state:
    st.session_state.document_store = load_document_store()

# --- HELPER FUNCTIONS ---
@st.cache_resource(show_spinner=False)
def get_vector_store_from_docs(doc_store):
    """Rebuilds the entire vector store from the current document list."""
    if not doc_store:
        return None
    all_chunks = []
    for filename, file_bytes in doc_store.items():
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = tmp_file.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = filename
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            file_chunks = splitter.split_documents(docs)
            all_chunks.extend(file_chunks)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    if not all_chunks:
        return None
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = FAISS.from_documents(all_chunks, embeddings)
    return vector_store

# --- SIDEBAR: CONFIGURATION ---
with st.sidebar:
    tabs = st.tabs(["⚙️ Settings", "📂 Documents"])
    with tabs[0]:
        st.header("Settings 🛈")
        model_name = st.selectbox(
            "Choose Model 🛈", ["llama3.2", "gemma:2b"], index=0,
            help="Select which LLM to use for answering questions."
        )
        st.write("---")
        st.subheader("Recent Queries 🛈")
        if st.session_state.recent_queries:
            for q in st.session_state.recent_queries[-10:][::-1]:
                st.caption(f"🔎 {q}")
        else:
            st.caption("No recent queries yet.")
        st.write("---")
        chat_text = "\n".join([
            f"{msg['role'].capitalize()}: {msg['content']}" for msg in st.session_state.messages
        ])
        st.download_button(
            label="Download Chat History",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain",
            help="Download all chat messages as a text file."
        )
    with tabs[1]:
        st.subheader("Manage Documents 🛈")
        st.caption("Upload PDFs, TXT, or Markdown files. Remove or clear documents as needed.")
        uploaded_files = st.file_uploader(
            "Upload New PDF(s), TXT, or Markdown", 
            type=["pdf", "txt", "md"], 
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, Markdown."
        )
        if uploaded_files:
            new_files_found = False
            for file in uploaded_files:
                if file.name not in st.session_state.document_store:
                    st.session_state.document_store[file.name] = file.getvalue()
                    new_files_found = True
            if new_files_found:
                save_document_store(st.session_state.document_store)
                with st.spinner("🔄 Updating Knowledge Base..."):
                    st.session_state.vector_store = get_vector_store_from_docs(st.session_state.document_store)
                    st.toast(f"✅ Uploaded {len(uploaded_files)} new document(s)")
                    st.rerun()
        st.write("---")
        st.write(f"**Loaded Documents ({len(st.session_state.document_store)}):**")
        if st.session_state.document_store:
            doc_names = list(st.session_state.document_store.keys())
            for doc_name in doc_names:
                col1, col2 = st.columns([0.85, 0.15])
                with col1:
                    st.caption(f"📄 {doc_name}")
                with col2:
                    if st.button("❌", key=f"del_{doc_name}", help=f"Remove {doc_name}"):
                        del st.session_state.document_store[doc_name]
                        st.session_state.messages = []
                        if st.session_state.document_store:
                            with st.spinner("♻️ Re-indexing remaining documents..."):
                                st.session_state.vector_store = get_vector_store_from_docs(st.session_state.document_store)
                        else:
                            st.session_state.vector_store = None
                        st.rerun()
        else:
            st.info("No documents loaded.")
        if st.session_state.document_store:
            if st.button("🗑️ Clear All Docs", type="primary"):
                st.session_state.document_store = {}
                st.session_state.vector_store = None
                st.session_state.messages = []
                save_document_store(st.session_state.document_store)
                save_chat_history(st.session_state.messages)
                st.toast("🗑️ All documents cleared!")
                st.rerun()

# --- CHAT INTERFACE ---
st.write("---")

# Display Chat History
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"]):
        st.markdown(f"{avatar} {message['content']}")

# Chat Input

prompt = st.chat_input("Ask about your documents...")
if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.recent_queries.append(prompt)
    save_chat_history(st.session_state.messages)
    if st.session_state.vector_store is None:
        st.error("⚠️ Knowledge Base is empty. Please upload a PDF.")
        st.toast("⚠️ Knowledge Base is empty. Please upload a PDF.", icon="⚠️")
    else:
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Thinking...")
            try:
                start_time = time.time()
                llm = ChatOllama(model=model_name, temperature=0.3)
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    retriever=st.session_state.vector_store.as_retriever(search_kwargs={"k": 5}),
                    return_source_documents=True
                )
                response = qa_chain.invoke({"query": prompt})
                answer = response['result']
                score = response.get('score')
                source_docs = response['source_documents']
                source_snippets = "\n".join([
                    f"**{doc.metadata['source']}**: {doc.page_content[:120]}..." for doc in source_docs
                ])
                elapsed = round(time.time() - start_time, 2)
                full_response = f"{answer}\n\n---\n**Sources Used:**\n{source_snippets}\n"
                if score is not None:
                    full_response += f"\n**Confidence Score:** {score:.2f}\n"
                full_response += f"\n*⏱️ {elapsed}s*"
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                save_chat_history(st.session_state.messages)
            except Exception as e:
                message_placeholder.error(f"Error: {e}")
                st.toast(f"❌ Error: {e}", icon="❌")

# Suggested Queries
st.markdown("**💡 Suggested Queries:**")
suggestions = [
    "What is this document about?",
    "Summarize page 1",
    "List key points",
    "Show sources for this answer",
    "What are the main topics?"
]
for q in suggestions:
    if st.button(q, key=f"suggest_{q}"):
        st.session_state.chat_input = q