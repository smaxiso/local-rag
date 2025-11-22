import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# --- CONFIGURATION ---
PDF_PATH = "sample.pdf"
VECTOR_DB_NAME = "faiss_index_local"
EMBEDDING_MODEL = "nomic-embed-text"

def create_vector_db():
    if not os.path.exists(PDF_PATH):
        print(f"❌ Error: File '{PDF_PATH}' not found.")
        return

    print(f"📄 Loading {PDF_PATH}...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    
    print(f"✂️  Splitting {len(documents)} pages into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} chunks.")

    print(f"🧠 Creating embeddings using {EMBEDDING_MODEL}...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print("💾  Building Vector DB (this might take a moment)...")
    vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local(VECTOR_DB_NAME)
    print(f"🎉 Success! Vector DB saved to folder '{VECTOR_DB_NAME}'")

if __name__ == "__main__":
    create_vector_db()