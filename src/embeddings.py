import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import EMBEDDING_MODEL


def get_embeddings(api_key: str | None):
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
