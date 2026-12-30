
import os

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)


# Initialize LLM
model = init_chat_model(
    "groq:openai/gpt-oss-120b",
    temperature=0.3
)


# Get LLM
def get_llm():
    return model


# Split transcript into chunks
def split_transcript(transcript: str) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


# Summarize transcript
def summarize_transcript(transcript: str) -> str:

    llm = get_llm()

    # Map prompt
    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this portion of a meeting transcript concisely."
        ),
        ("human", "{text}")
    ])

    # Map chain
    map_chain = (
        map_prompt
        | llm
        | StrOutputParser()
    )

    # Split transcript
    chunks = split_transcript(transcript)

    # Summarize individual chunks
    chunk_summaries = [
        map_chain.invoke({"text": chunk})
        for chunk in chunks
    ]

    # Combine partial summaries
    combined = "\n\n".join(chunk_summaries)

    # Final summary prompt
    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting summarizer.
            Combine these partial summaries into one final
            professional meeting summary in bullet points.
            Avoid repetition and preserve important details."""
        ),
        ("human", "{text}")
    ])

    # Final summarization chain
    final_chain = (
        combined_prompt
        | llm
        | StrOutputParser()
    )

    return final_chain.invoke({"text": combined})
