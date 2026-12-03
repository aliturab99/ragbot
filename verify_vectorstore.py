from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

load_dotenv()

vectorstore_path = Path(__file__).parent / "faiss_index"

embedding_model = os.getenv("EMBEDDING_MODEL") if os.getenv("EMBEDDING_MODEL") else "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_DIMENSION = 384

def Verify_Vector_Store():
    try:
        print("========== FAISS VERIFICATION ==========")

        print("Checking Database Files...")
        faiss_file = vectorstore_path / "index.faiss"
        pickle_file = vectorstore_path / "index.pkl"

        if not faiss_file.exists():
            raise FileNotFoundError("index.faiss is missing!")

        if not pickle_file.exists():
            raise FileNotFoundError("index.pkl is missing!")
        
        print("index.faiss: Found")
        print("index.pkl: Found")

        print("Verifying Embedding dimensions...")

        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        test_embedding = embeddings.embed_query("Test embedding compatibility.")
        dimension = len(test_embedding)
        print(f"Embedding dimensions: {dimension}")

        if dimension != EXPECTED_DIMENSION:
            raise ValueError( f"Expected {EXPECTED_DIMENSION} dimensions, " f"received {dimension}" )

        print("\n[3/4] Loading FAISS database...")

        vectorstore = FAISS.load_local(vectorstore_path, embeddings, allow_dangerous_deserialization=True)
        total_vectors = vectorstore.index.ntotal
        if total_vectors == 0:
            raise ValueError("FAISS database is empty!")
        print("FAISS database loaded successfully!")
        print(f"Total vectors: {total_vectors}")

        print("\n[4/4] Testing semantic retrieval...")

        query = "What information does this document contain?"

        results = vectorstore.similarity_search(query, k=min(3, total_vectors))
        
        if not results:
            raise ValueError("No documents retrieved!")

        print(f"\nQuery: {query}")
        print(f"Retrieved chunks: {len(results)}")

        for i, document in enumerate(results, start=1):

            print(f"\n--- Result {i} ---")
            print("Content:")
            print(document.page_content[:400])
            print("\nMetadata:")
            print(document.metadata)

        # Final verification
        print("\n========== VERIFICATION SUMMARY ==========")

        print("Database files: PASSED")
        print("Embedding compatibility: PASSED")
        print("Database loading: PASSED")
        print("Semantic retrieval: PASSED")

    except Exception as e:
        print(f"Error verifying vector store: {e}")
        return

if __name__ == "__main__":
    Verify_Vector_Store()