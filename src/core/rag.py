from core.ports.chat_port import ChatPort
from core.prompt import template

INSTRUCOES = (
    "Você é um assistente virtual especializado em responder perguntas com base em documentos fornecidos. "
    "Use o contexto fornecido para responder à pergunta do usuário de forma clara e concisa. "
    "Retorne somente a resposta para a pergunta realizada, sem expor o contexto ou qualquer outra informação adicional."
)


def gerar_resposta(pergunta: str, db, chat: ChatPort) -> str:
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=3)
    documentos = [doc for doc, nota in resultados if nota >= 0.5]

    if not documentos:
        return "Eu não sou capaz de responder a essa pergunta."

    contexto = "\n\n".join(
        f"## Documento {i}\n{doc.page_content}\nSource: {doc.metadata.get('source', '')}"
        for i, doc in enumerate(documentos, start=1)
    )

    prompt = template.format(contexto=f"{INSTRUCOES}\n\n{contexto}", pergunta=pergunta)
    return chat.answer(prompt)