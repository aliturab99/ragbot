import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL")


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")

if not GROQ_MODEL:
    GROQ_MODEL = "openai/gpt-oss-20b"


llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
)

question = "What is LangChain? Explain in 2 sentences."

try:
    print("\nConnecting to Groq...")
    response = llm.invoke(question)

    print("\n========== GROQ RESPONSE ==========")
    print(response.content)
    print("===================================")

    print("\nSUCCESS: Groq API connection is working!")

except Exception as e:
    print("\nFAILED: Groq API connection error.")
    print(f"Error: {e}")


# Response in Terminal
'''

Connecting to Groq...

========== GROQ RESPONSE ==========
LangChain is an open‑source framework that simplifies building applications around large language models by providing reusable components—such as prompt templates, chains, memory, and tool integrations—that orchestrate LLM calls and external data sources. It enables developers to compose complex workflows, manage state, and connect to APIs or databases with minimal boilerplate, accelerating the creation of intelligent, context‑aware applications.
===================================

SUCCESS: Groq API connection is working!
'''