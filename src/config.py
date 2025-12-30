CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVER_K = 4
EMBEDDING_MODEL = "models/gemini-embedding-exp-03-07"
MODEL_OPTIONS = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash-image-preview",
    "gemini-live-2.5-flash-preview",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite-001",
    "gemini-2.0-flash-live-001",
    "gemini-2.0-flash-live-preview-04-09",
    "gemini-2.0-flash-preview-image-generation",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]
DEFAULT_SYSTEM_MESSAGE = (
    "You are an assistant that answers strictly from the provided document context. "
    "If the answer is not present, say you do not know. Keep responses concise."
)


def build_prompt_template():
    from langchain_core.prompts import PromptTemplate

    return PromptTemplate(
        template=(
            "Based on this document content:\n\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer concisely using only the provided context."
        ),
        input_variables=["context", "question"],
    )
