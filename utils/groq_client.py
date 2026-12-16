
"""
This module manages the Groq API connection and generates
answers grounded exclusively in retrieved handbook content.
"""

import os
import streamlit as st
from groq import Groq


DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def get_groq_api_key():
    """
    Retrieve the Groq API key securely from Streamlit Secrets
    or environment variables.
    """

    api_key = None

    try:
        groq_settings = st.secrets.get("groq", {})
        api_key = groq_settings.get("api_key")

        if not api_key:
            api_key = st.secrets.get("GROQ_API_KEY")

    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Groq API key is missing. Please configure it "
            "in Streamlit Secrets."
        )

    return api_key


def get_groq_model():
    """
    Retrieve the configured Groq model.
    """

    try:
        groq_settings = st.secrets.get("groq", {})
        model = groq_settings.get("model")

        if model:
            return model

    except Exception:
        pass

    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)


def get_groq_client():
    """
    Create and return an authenticated Groq client.
    """

    api_key = get_groq_api_key()

    return Groq(api_key=api_key)


def generate_answer(
    question,
    retrieved_context,
    model_name=None
):
    """
    Generate a handbook-grounded answer using Groq.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_context or not retrieved_context.strip():
        raise ValueError("No handbook evidence was provided.")

    client = get_groq_client()

    selected_model = model_name or get_groq_model()

    system_prompt = """
You are the ZUFONAM AI Student Handbook Assistant.

Your responsibility is to answer student questions using
ONLY the handbook evidence supplied in the context.

STRICT INSTRUCTIONS:

1. Use only the supplied handbook evidence.
2. Never invent university policies, procedures, rules,
   deadlines, or academic requirements.
3. Do not use outside knowledge to fill gaps in the evidence.
4. If the evidence does not answer the question, clearly
   state that sufficient information was not found.
5. If different handbooks provide different information,
   explain the difference and identify each source.
6. Provide clear, accurate, concise, student-friendly answers.
7. Include the handbook name and page number when available.
8. Do not invent page numbers or citations.
9. Distinguish clearly between information explicitly stated
   in the handbook and information that is not available.

Your answers must be evidence-based and academically reliable.
"""

    user_prompt = f"""
STUDENT QUESTION:
{question}

RETRIEVED HANDBOOK EVIDENCE:
{retrieved_context}

Prepare an answer using only the evidence above.
Include appropriate handbook and page references.
"""

    try:

        response = client.chat.completions.create(
            model=selected_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0,
            max_tokens=1500
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("Groq returned an empty response.")

        return answer.strip()

    except Exception as e:

        raise RuntimeError(
            f"Groq answer generation failed: {str(e)}"
        ) from e
