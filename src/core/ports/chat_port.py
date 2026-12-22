from abc import ABC, abstractmethod

class ChatPort(ABC):

    @abstractmethod
    def answer(self, prompt: str) -> str:
        pass