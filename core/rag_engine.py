
import os

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.vector_store import (
    build_vector_store,
    get_retriever,
    get_embeddings,
    Chroma,
    CHROMA_DIR,
    COLLECTION_NAME
)


# 1. Initialize Groq LLM
def get_llm():
    groq_api_key = os.getenv("GROQ_API_KEY")

    llm = init_chat_model(
        "groq:openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=0.3
    )

    return llm


# 2. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# 3. Build RAG chain from a new transcript
def build_rag_chain(transcript: str):

    # Build vector store
    vector_store = build_vector_store(transcript)

    # Create retriever
    retriever = get_retriever(vector_store, k=4)

    # Initialize LLM
    llm = get_llm()

    # Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant.

Answer the user's question based only on the meeting transcript
context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise.
If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""
        ),
        ("human", "{question}")
    ])

    # Full LCEL RAG pipeline
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# 4. Load RAG chain from an existing vector store
def load_rag_chain():

    # Load existing vector store
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR
    )

    # Create retriever
    retriever = get_retriever(vector_store, k=4)

    # Initialize LLM
    llm = get_llm()

    # Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant.

Answer the user's question based only on the meeting transcript
context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise.
If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""
        ),
        ("human", "{question}")
    ])

    # Full LCEL RAG pipeline
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# 5. Ask a question to the RAG chain
def ask_question(rag_chain, question: str) -> str:

    print(f"\nQuestion: {question}")

    answer = rag_chain.invoke(question)

    print(f"\nAnswer: {answer}")

    return answer
