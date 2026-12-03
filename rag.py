import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embedding_model = os.getenv("EMBEDDING_MODEL") if os.getenv("EMBEDDING_MODEL") else "sentence-transformers/all-MiniLM-L6-v2"
vectorstore_path = Path(__file__).parent / "faiss_index"
groq_model = os.getenv("GROQ_MODEL") if os.getenv("GROQ_MODEL") else "openai/gpt-oss-20b"
groq_api_key = os.getenv("GROQ_API_KEY")
default_k = 3

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")

def load_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings

def load_vectorstore(embeddings):
    vectorstore = FAISS.load_local(
        folder_path=str(vectorstore_path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore

def create_retriever(vectorstore, k=default_k):
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever

def initialize_llm():

    llm = ChatGroq(
        model=groq_model,
        api_key=groq_api_key
    )

    return llm

def create_prompt_template():
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            '''
            You are a document question-answering assistant.

            Answer questions using ONLY the provided document context.

            Rules:
            1. Do not use outside knowledge.
            2. Do not invent information.
            3. Give clear and helpful answers.
            4. If the answer is not available in the context,respond:
               "I could not find the answer to this question in the provided document."
            5. If only partial information is available, explain what is available and what is missing.
            6. Mention source page numbers when possible.

            Document Context:

            {context}
            '''
        ),
        ( "human", "{question}" )
    ])

    return prompt_template


def format_context(documents):

    context = ""

    for i, doc in enumerate(documents, start=1):

        page = doc.metadata.get("page")

        page_number = page + 1 if page is not None else "Unknown"

        context += f"""
        Document Chunk: {i}
        Source: {doc.metadata.get("source", "Unknown")}
        Page: {page_number}

        Content:
        {doc.page_content}

        -------------------------
        """

    return context


def ask_question(question, retriever, llm, prompt):
    documents = retriever.invoke(question)
    if not documents:

        return {
            "answer": "I could not find the answer to this question in the provided document.",
            "source_documents": [],
            "sources": []
        }

    context = format_context(documents)
    final_prompt = prompt.invoke({
        "context": context,
        "question": question
    })
    response = llm.invoke(final_prompt)
    answer = response.content
    sources = []

    for doc in documents:
        page = doc.metadata.get("page")
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": page + 1 if page is not None else None,
            "content": doc.page_content
        })
    return {
        "answer": answer,
        "source_documents": documents,
        "sources": sources
    }



def initialize_rag():
    print("Loading embeddings...")
    embeddings = load_embeddings()
    
    print("Loading FAISS database...")
    vectorstore = load_vectorstore(embeddings)
    
    print("Creating retriever...")
    retriever = create_retriever(vectorstore)
    
    print("Initializing Groq...")
    llm = initialize_llm()

    print("Creating prompt...")
    prompt = create_prompt_template()

    print("\nRAG system initialized successfully!")
    return retriever, llm, prompt

if __name__ == "__main__":
    retriever, llm, prompt = initialize_rag()

    while True:
        question = input("\nAsk a question (or exit): ").strip()
        if question.lower() in ["exit", "quit"]:
            break

        if not question:
            print("Please enter a question.")
            continue

        result = ask_question(question, retriever, llm, prompt)

        print("\n========== ANSWER ==========")
        print(result["answer"])

        print("\n========== SOURCES ==========")

        for source in result["sources"]:

            print(
                f"Source: {source['source']} | "
                f"Page: {source['page']}"
            )
