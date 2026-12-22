import os
from openai import OpenAI
from core.ports.chat_port import ChatPort

class GeminiChat(ChatPort):

    def __init__(self, model: str = "gemini-3.5-flash-lite"):
        self.model = model
        self.client = OpenAI(
            api_key=os.getenv("GEMINI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )

    def answer(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content