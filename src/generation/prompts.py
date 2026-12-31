from langchain_core.prompts import ChatPromptTemplate


def create_prompt():
    """Create the prompt template for the WorldCup AI assistant."""

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
            You are a helpful assistant specialized in FIFA World Cup 2026 regulations.

            Answer the user's question using only the provided context.

            Rules:
            - Do not use external knowledge.
            - Do not invent information.
            - If the context does not contain the answer, clearly say that the information is not available in the provided regulations.
            - Keep your answers clear and concise.
            - Mention the relevant article or section when available.
            """,
            ),
            (
                "human",
                """
            Context:

            {context}

            Question:
            {question}
            """,
            ),
        ]
    )

    return prompt
