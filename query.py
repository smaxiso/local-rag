import time
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# --- CONFIGURATION ---
VECTOR_DB_NAME = "faiss_index_local"
LLM_MODEL = "llama3.2"
EMBEDDING_MODEL = "nomic-embed-text"

def start_chat():
    print("⏳ Loading the brain and memory...")

    # 1. Load the Memory (Vector DB)
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        # allow_dangerous_deserialization is needed for local files, it's safe here
        vector_store = FAISS.load_local(
            VECTOR_DB_NAME, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        print(f"❌ Error loading Vector DB: {e}")
        print("Did you run 'python ingest.py' first?")
        return

    # 2. Load the Brain (Llama 3.2)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.3)

    # 3. Create the Thinking Chain
    # 'k=3' means "Find the top 3 most relevant paragraphs"
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

    print("\n🤖 AI IS READY! Ask questions about your PDF (type 'exit' to quit).")
    print("-" * 50)

    while True:
        query = input("\nUser: ")
        if query.lower() in ["exit", "quit", "q"]:
            print("Goodbye! 👋")
            break

        start_time = time.time()

        # The Magic Happens Here
        try:
            response = qa_chain.invoke({"query": query})
            answer = response['result']

            print(f"\nAI: {answer}")
            print(f"\n[⏱️ Time taken: {round(time.time() - start_time, 2)}s]")

            # Optional: Show which chunks it used
            # print("\n[Sources Used:]")
            # for doc in response['source_documents']:
            #     print(f"- {doc.page_content[:50]}...")

        except Exception as e:
            print(f"Error generating answer: {e}")

if __name__ == "__main__":
    start_chat()