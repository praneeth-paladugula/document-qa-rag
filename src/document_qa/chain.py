from __future__ import annotations

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from document_qa.config import AppConfig
from document_qa.ingest import get_chat_model


def build_retrieval_chain(vectorstore, config: AppConfig):
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.retriever_k})
    llm = get_chat_model(config)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You answer questions using only the supplied context. "
                "If the answer is not in the context, say that you do not have enough information. "
                "Keep the answer concise. "
                "When you state a fact, cite it inline using this format: "
                "[file_name | page X or n/a | chunk chunk_id]. "
                "If multiple facts come from different chunks, cite each relevant sentence.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{input}"),
        ]
    )

    document_prompt = PromptTemplate.from_template(
        "file_name: {file_name}\n"
        "page: {page_label}\n"
        "chunk_id: {chunk_id}\n"
        "content:\n{page_content}"
    )

    document_chain = create_stuff_documents_chain(
        llm,
        prompt,
        document_prompt=document_prompt,
    )
    return create_retrieval_chain(retriever, document_chain)
