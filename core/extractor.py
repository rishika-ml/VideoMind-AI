
import os

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


# Get LLM
def get_llm():

    return init_chat_model(
        "groq:openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


# Build reusable chain
def build_chain(system_prompt: str):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}")
    ])

    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# Extract action items
def extract_action_items(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

        From the meeting transcript, extract all action items.

        For each action item, provide:

        1. Task description
        2. Owner (who is responsible)
        3. Deadline (if mentioned, otherwise write 'Not specified')

        Format the output as a numbered list.

        If no action items are found, say:
        'No action items found.'
        """
    )

    return chain.invoke(transcript)


# Extract key decisions
def extract_key_decisions(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

        From the meeting transcript, extract all key decisions made.

        Format the output as a numbered list.

        Include only decisions that were actually made,
        not suggestions or discussions.

        If none are found, say:
        'No key decisions found.'
        """
    )

    return chain.invoke(transcript)


# Extract open questions
def extract_questions(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

        From the meeting transcript, extract all unsolved questions
        or topics needing follow-up.

        Format the output as a numbered list.

        If none are found, say:
        'No open questions found.'
        """
    )

    return chain.invoke(transcript)
