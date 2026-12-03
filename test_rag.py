
from rag import initialize_rag, ask_question


print("\nInitializing RAG application...")
retriever, llm, prompt = initialize_rag()

while True:
    question = input("\nEnter your question (or type 'exit'): ").strip()
    if question.lower() in ["exit", "quit"]:
        print("\nRAG application closed.")
        break

    if not question:
        print("Please enter a question.")
        continue

    print("\nSearching document and generating answer...")

    result = ask_question(
        question,
        retriever,
        llm,
        prompt
    )

    print("\n" + "=" * 50)
    print("ANSWER")
    print("=" * 50)
    print(result["answer"])
    print("\n" + "=" * 50)
    print("SOURCE DOCUMENTS")
    print("=" * 50)

    if result["sources"]:
        for index, source in enumerate(result["sources"], start=1):
            print(f"\nSource {index}")
            print(f"File: {source['source']}")
            print(f"Page: {source['page']}")
            print(f"Content:\n{source['content']}")

    else:
        print("No source documents found.")
