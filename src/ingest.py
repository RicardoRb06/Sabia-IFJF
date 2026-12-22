from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pypdf import PdfReader
import os

def carregar_documentos():
    pasta_pdfs = os.path.join(os.getcwd(), "pdfs")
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

def abrir_base(embedding):
    db = Chroma(persist_directory="db", embedding_function=embedding)
    if not db.get(limit=1)["ids"]:
        chunks = gerar_chunks(carregar_documentos())
        if not chunks:
            raise ValueError("Nenhum PDF com texto foi encontrado em src/pdfs.")
        db.add_documents(chunks)
    return db