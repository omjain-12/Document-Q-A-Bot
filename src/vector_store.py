from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def build_retriever(documents: list[Document], embeddings, k: int):
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": k}
    )
