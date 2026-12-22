from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pypdf import PdfReader
from config import OPENAI_API_KEY
import os

def carregar_documentos():
    pasta_pdfs = os.path.join(os.getcwd(), "src/pdfs")
    documentos = []
    for nome_arquivo in os.listdir(pasta_pdfs):
        if nome_arquivo.lower().endswith(".pdf"):
            caminho_pdf = os.path.join(pasta_pdfs, nome_arquivo)
            for i, pagina in enumerate(PdfReader(caminho_pdf).pages):
                documentos.append(Document(
                    page_content=pagina.extract_text(),
                    metadata={"source": caminho_pdf, "page": i},
                ))
    return documentos

def gerar_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=500,
        length_function=len
    )
    return splitter.split_documents(documents)

def criar_vetores(chunks):
    db = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY),
        persist_directory="db"
    )
    return db