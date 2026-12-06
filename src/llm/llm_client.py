from abc import ABC, abstractmethod

from src.prompts.chat_prompt import ChatPrompt


class LLmClient(ABC):

    def __init__(self,model:str):
        self.model = model

    @abstractmethod
    def generate(self,prompt: ChatPrompt) -> str:
        ...