import os

from google import genai
from google.genai import types

from src.llm.llm_client import LLmClient
from src.prompts.chat_prompt import ChatPrompt
from src.utils.helpers import get_logger

log = get_logger("api")

class GeminiLLMClient(LLmClient):
    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 1024):
        super().__init__(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def generate(self, prompt: ChatPrompt) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt.user,
            config=types.GenerateContentConfig(
                system_instruction=prompt.system,  # Gemini's separate system field
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            ),
        )
        log.info(f"Generated ------ {response.text} ")
        if not response.text:  # blocked by safety filters, or empty
             return "Sorry, I couldn't generate an answer for that."
        return response.text or "Sorry, I couldn't generate an answer for that."



