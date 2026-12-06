from dataclasses import dataclass


@dataclass
class ChatPrompt:
    system: str
    user: str