import streamlit as st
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
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# We store the actual file content in memory so we can re-index if a file is removed
# Structure: { "filename.pdf": bytes_data, ... }
if "document_store" not in st.session_state:
    st.session_state.document_store = {}

# --- HELPER FUNCTIONS ---
def get_vector_store_from_docs(doc_store):
    """Rebuilds the entire vector store from the current document list."""
    if not doc_store:
        return None
    
    all_chunks = []
    
    # Loop through every file in our session state
    for filename, file_bytes in doc_store.items():
        # Create temp file for processing
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = tmp_file.name
        
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            
            # Add metadata so we know which chunk belongs to which file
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
    
    # Create Vector Store
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vector_store = FAISS.from_documents(all_chunks, embeddings)
    return vector_store

# --- SIDEBAR: CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.selectbox("Choose Model", ["llama3.2", "gemma:2b"], index=0)
    
    # --- FILE UPLOAD SECTION ---
    st.subheader("📂 Manage Documents")
    uploaded_files = st.file_uploader(
        "Upload New PDF(s)", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    # Process new uploads
    if uploaded_files:
        new_files_found = False
        for file in uploaded_files:
            if file.name not in st.session_state.document_store:
                # Save file bytes to memory
                st.session_state.document_store[file.name] = file.getvalue()
                new_files_found = True
        
        if new_files_found:
            with st.spinner("🔄 Updating Knowledge Base..."):
                st.session_state.vector_store = get_vector_store_from_docs(st.session_state.document_store)
                st.rerun() # Refresh to show new list

    # --- LIST OF LOADED FILES WITH REMOVE BUTTONS ---
    st.write("---")
    st.write(f"**Loaded Documents ({len(st.session_state.document_store)}):**")
    
    if st.session_state.document_store:
        # Create a list of keys to iterate over safely
        doc_names = list(st.session_state.document_store.keys())
        
        for doc_name in doc_names:
            col1, col2 = st.columns([0.85, 0.15])
            
            with col1:
                st.caption(f"📄 {doc_name}")
            
            with col2:
                # The visual "Cross" button
                if st.button("❌", key=f"del_{doc_name}", help=f"Remove {doc_name}"):
                    # Remove from store
                    del st.session_state.document_store[doc_name]
                    
                    # Clear Chat History (Context has changed!)
                    st.session_state.messages = []
                    
                    # Rebuild Vector Store
                    if st.session_state.document_store:
                        with st.spinner("♻️ Re-indexing remaining documents..."):
                            st.session_state.vector_store = get_vector_store_from_docs(st.session_state.document_store)
                    else:
                        st.session_state.vector_store = None
                    
                    st.rerun()
    else:
        st.info("No documents loaded.")

    # Clear All Button
    if st.session_state.document_store:
        if st.button("🗑️ Clear All Docs", type="primary"):
            st.session_state.document_store = {}
            st.session_state.vector_store = None
            st.session_state.messages = []
            st.rerun()

# --- CHAT INTERFACE ---
st.write("---")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask about your documents..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    if st.session_state.vector_store is None:
        st.error("⚠️ Knowledge Base is empty. Please upload a PDF.")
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
                    return_source_documents=True # Get sources to show which doc was used
                )
                
                response = qa_chain.invoke({"query": prompt})
                answer = response['result']
                source_docs = response['source_documents']
                
                # Extract unique source filenames
                sources = set([doc.metadata['source'] for doc in source_docs])
                source_str = ", ".join(sources)
                
                elapsed = round(time.time() - start_time, 2)
                full_response = f"{answer}\n\n---\n*📚 Sources: {source_str}* | *⏱️ {elapsed}s*"
                
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                
            except Exception as e:
                message_placeholder.error(f"Error: {e}")