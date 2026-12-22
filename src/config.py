import os
from dotenv import load_dotenv

load_dotenv()

# Aqui, você deve colocar no 2° parâmetro a chave da API que você obteve no site do OpenAI ou da OpenRouter.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", " ")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", " ")