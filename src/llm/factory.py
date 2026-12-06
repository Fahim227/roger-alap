from src.llm.gemini_llm_client import GeminiLLMClient


def _gemini(**p):
    return  GeminiLLMClient(**p)

PROVIDERS = {"gemini": _gemini}

def get_llm(provider: str, **params):
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown LLM provider '{provider}'. Options: {list(PROVIDERS)}")
    return PROVIDERS[provider](**params)