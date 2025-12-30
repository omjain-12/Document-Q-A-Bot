import os
from typing import Iterable

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def get_chat_model(model_name: str, api_key: str | None):
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model=model_name)


def stream_answer(question: str, retriever, chat_model, prompt_template) -> Iterable[str]:
    chain = RunnableParallel(
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
    ) | prompt_template | chat_model | StrOutputParser()

    return chain.stream(question)
