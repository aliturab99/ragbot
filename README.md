# RAGBot

RAGBot is a PDF question-answering app. It searches a local FAISS vector store for relevant document passages, then uses a Groq chat model to answer from that context and show source pages.

## Features

- Extracts text and page metadata from PDF files.
- Splits document text into overlapping chunks and embeds them with Sentence Transformers.
- Stores and searches embeddings locally with FAISS.
- Answers questions using retrieved context through the Groq API.
- Displays source documents and page numbers in a Streamlit chat interface.

## How it works

```text
PDF -> text extraction -> chunking -> sentence embeddings -> FAISS
                                                        |
Question -> similarity search -> relevant context -> Groq answer + sources
```

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`. The default Groq model is `openai/gpt-oss-20b`. Both can be changed with environment variables.

## Requirements

- Python 3.12
- A Groq API key
- Internet access the first time the embedding model is downloaded

## Setup

Create and activate a virtual environment from the project directory:

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, create and activate the environment with:

```powershell
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
# Optional overrides:
GROQ_MODEL=openai/gpt-oss-20b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Keep `.env` private; never commit API keys. For deployment, provide `GROQ_API_KEY` through the host's environment-variable or secret settings.

## Run the app

Start the Streamlit interface:

```bash
streamlit run app.py
```

Or use the command-line RAG interface:

```bash
python rag.py
```

Both use the vector store in `faiss_index/`. The repository includes `faiss_index/index.faiss` and `faiss_index/index.pkl`; make sure both files are present in deployments.

## Use a different PDF

The supplied source PDF is `data/feature_engineering.pdf`. The `data/` directory is ignored by Git, so provide the PDF locally or add it to your deployment if you want to rebuild the vector store.

1. Put the PDF at `data/feature_engineering.pdf`.
2. Run:

   ```bash
   python create_vectorstore.py
   ```

3. Keep the same `EMBEDDING_MODEL` setting when building and loading the index. Rebuild the vector store whenever you change the embedding model.

Only load FAISS index files that you trust: `index.pkl` uses Python pickle deserialization.

## Validation scripts

Run these from the project root with the virtual environment activated:

| Command | Purpose |
| --- | --- |
| `python test_groq.py` | Check the Groq API connection (requires a valid API key and makes an API request). |
| `python test_pdf.py` | Extract pages and metadata from the configured PDF. |
| `python test_chunking.py` | Show the PDF chunks and their metadata. |
| `python create_vectorstore.py` | Build or replace the FAISS index from the configured PDF. |
| `python test_retrieval.py` | Interactively search the index and inspect retrieved chunks. |
| `python verify_vectorstore.py` | Check the index files, embedding dimensions, and semantic retrieval. |
| `python test_rag.py` | Ask questions using the command-line RAG workflow. |

## Project layout

```text
app.py                  Streamlit chat interface
rag.py                  Embeddings, retrieval, prompt, and Groq response logic
create_vectorstore.py   Build the FAISS vector store from the PDF
test_*.py               PDF, chunking, Groq, retrieval, and RAG checks
verify_vectorstore.py   Validate the saved vector store
data/                   Local source PDF (not tracked by Git)
faiss_index/            Saved FAISS index and document store
screenshots/            Screenshots shown below
requirements.txt        Pinned Python dependencies
```

## Screenshots

### 01. Groq API test

![Groq API connection test](screenshots/01.png)

### 02. PDF extraction test

![PDF extraction test](screenshots/02.png)

### 03. Chunking test

![PDF chunking test](screenshots/03.png)

### 04. Vector store creation

![FAISS vector store creation](screenshots/04.png)

### 05. Retrieval test

![Semantic retrieval test](screenshots/05.png)

### 06. RAG command-line run

![RAG command-line question and answer](screenshots/06.png)

### 07. Streamlit RAG app

![RAGBot Streamlit user interface](screenshots/07.png)
