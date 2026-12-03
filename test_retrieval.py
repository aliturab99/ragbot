from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

load_dotenv()

vectorstore_path = Path(__file__).parent / "faiss_index"
embadding_model = os.getenv("EMBEDDING_MODEL") if os.getenv("EMBEDDING_MODEL") else "sentence-transformers/all-MiniLM-L6-v2"

default_k = 3

def loading_vectorstore():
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
            model_name=embadding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        test_embedding = embeddings.embed_query("Test embedding compatibility.")
        dimension = len(test_embedding)
        print(f"Embedding dimensions: {dimension}")

        print("Loading FAISS database...")

        vectorstore = FAISS.load_local(
            folder_path=str(vectorstore_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )

        print(f"Database loaded: {vectorstore.index.ntotal} vectors")

        return vectorstore

    except Exception as e:
        print(f"Error loading vectorstore: {e}")


def create_retriever(vectorstore, k=default_k):
    try:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

        return retriever
    except Exception as e:
        print(f"Error creating retriever: {e}")



def retrive_documents(retriever, query):
    try:
        print("\nSearching relevant document chunks...")
        results = retriever.invoke(query)
        
        if not results:
            print("No relevant documents found.")
            return
        
        print(f"\nRetrieved {len(results)} chunks")

        print("\n========== RETRIEVED DOCUMENTS ==========")

        for i, document in enumerate(results, start=1):

            print(f"\n--- RESULT {i} ---")

            # Display content
            print("\nContent:")
            print(document.page_content)

            # Display source metadata
            print("\nSource information:")

            print("Source:", document.metadata.get("source", "Unknown"))

            page = document.metadata.get("page")

            if page is not None:
                print("Page:", page + 1)
            else:
                print("Page: Unknown")

        print("\n==========================================")

    except Exception as e:
        print(f"Error retrieving documents: {e}")



def main():

    try:
        
        vectorstore = loading_vectorstore()

        print("\n========== SEMANTIC RETRIEVAL TEST ==========")

        print("Enter a question to search your PDF.")
        print("Type 'exit' to quit.")

        while True:
            print("\n" + "-" * 45)
            question = input("\nYour question: ").strip()

            if question.lower() in ["exit", "quit"]:
                print("\nRetrieval testing completed.")
                break

            if not question:
                print("Please enter a valid question.")
                continue

            k_input = input(f"Number of chunks to retrieve (default {default_k}): ").strip()

            if k_input:
                try:
                    k = int(k_input)
                    if k < 1:
                        print("Please enter a number greater than zero.")
                        continue

                except ValueError:
                    print("Invalid number. Using default k.")
                    k = default_k

            else:
                k = default_k

            k = min(k, vectorstore.index.ntotal)
            retriever = create_retriever(vectorstore,k=k)
            retrive_documents(retriever,question)

    except Exception as e:

        print("\nERROR:", e)


if __name__ == "__main__":
    main()