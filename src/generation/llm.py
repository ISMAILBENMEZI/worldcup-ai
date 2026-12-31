from langchain_google_genai import ChatGoogleGenerativeAI


def create_llm(
    model: str,
    api_key: str,
    temperature: float = 0.3,
    max_tokens: int = 1000,
):
    """create and configure the gemini llm"""

    llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return llm
