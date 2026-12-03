import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


load_dotenv()

embedding_model = os.getenv("EMBEDDING_MODEL") if os.getenv("EMBEDDING_MODEL") else "sentence-transformers/all-MiniLM-L6-v2"
chunk_size = 1000
chunk_overlap = 200

pdf_path = Path(__file__).parent / "data/feature_engineering.pdf"

VECTORSTORE_PATH = Path(__file__).parent / "faiss_index"

def Create_Vector_Store():

    try:
        print("Loading PDF...")

        print("\n========== VECTOR DATABASE CREATION ==========")

        print("\n========== Loading PDF ==========")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        if not documents:
            raise ValueError("No documents found in the PDF.")

        print(f"PDF Loaded... Total PDF pages: {len(documents)}")

        print("\n========== Splitting document ==========")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No chunks were generated from the documents.")
    
        print(f"Created Chunks... Total chunks generated: {len(chunks)}")
    
        print("\n========== Loading embedding model ==========")

        embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        print(f"Embedding model: {embedding_model} loaded successfully.")

        print("\n========== Creating vector store ==========")

        vectorstore = FAISS.from_documents(chunks, embeddings)

        print("FAISS database created successfully!")

        VECTORSTORE_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

        vectorstore.save_local(
            folder_path=str(VECTORSTORE_PATH)
        )

        # 8. Display final information
        print("\n========== VECTOR DATABASE SUMMARY ==========")

        print(f"PDF pages: {len(documents)}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Embedding model: {embedding_model}")
        print(f"Vector dimensions: {len(embeddings.embed_query('test'))}")
        print(f"FAISS vectors: {vectorstore.index.ntotal}")
        print(f"Saved location: {VECTORSTORE_PATH}")

        print("\nGenerated files:")

        for file in VECTORSTORE_PATH.iterdir():
            if file.is_file():
                print(f"- {file.name}")

        print("\nSUCCESS: FAISS vector database created!")

        print("==============================================")
    
    except Exception as e:
        print(f"Error loading PDF: {e}")
        return

if __name__ == "__main__":
    Create_Vector_Store()