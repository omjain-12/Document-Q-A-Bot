# Document RAG Assistant

Minimal Streamlit app to chat with a single PDF or TXT document using Retrieval-Augmented Generation (RAG) with Google Gemini for embeddings and responses.

## Features
- Upload one document (PDF/TXT), chunk it, embed with Gemini, and query via FAISS retriever.
- Streamed answers in the chat UI; chat transcript export.
- Small, modular code in `src/` for reuse.

## Requirements
- Python 3.12+
- Google Gemini API key (`GOOGLE_API_KEY`)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# set your key (or use sidebar input)
export GOOGLE_API_KEY=your_key

streamlit run app.py
```

## Project layout
```
app.py                # Streamlit entrypoint
src/
        config.py           # constants and prompt template
        data_loader.py      # document loading and chunking
        embeddings.py       # Gemini embeddings wrapper
        qa.py               # retrieval + generation chain
        vector_store.py     # FAISS retriever builder
requirements.txt
pyproject.toml
.env.example
```

## Usage
1) Enter your Gemini API key in the sidebar (or via env var).
2) Upload a PDF or TXT file.
3) Click “Process document”.
4) Ask questions in the chat input.

## Notes
- Answers are restricted to the retrieved document context; if not found, the assistant should say it does not know.
- Keep one document loaded at a time for predictable behavior.

## License
MIT
```
