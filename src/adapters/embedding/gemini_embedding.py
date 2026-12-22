from google import genai
from google.genai import types

from config import GEMINI_API_KEY
from core.ports.embendding_port import EmbeddingPort
import time

TAMANHO_LOTE = 90
PAUSA_SEGUNDOS = 65


class GeminiEmbedding(EmbeddingPort):

    def __init__(self, model: str = "gemini-embedding-2"):
        self.model = model
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vetores = []
        for inicio in range(0, len(texts), TAMANHO_LOTE):
            if inicio > 0:
                time.sleep(PAUSA_SEGUNDOS)
            lote = texts[inicio:inicio + TAMANHO_LOTE]
            vetores.extend(self._gerar([f"title: none | text: {texto}" for texto in lote]))
        return vetores

    def embed_query(self, text: str) -> list[float]:
        return self._gerar([f"task: question answering | query: {text}"])[0]

    def _gerar(self, textos: list[str]) -> list[list[float]]:
        resposta = self.client.models.embed_content(
            model=self.model,
            contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in textos],
        )
        return [e.values for e in resposta.embeddings]