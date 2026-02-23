import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

CHROMA_DB_PATH = "../chroma_db"

def data_load():
    documents = []

    # load text file
    text_loader = TextLoader("./data/sample_data.txt")
    documents.extend(text_loader.load())

    # load PDF file
    pdf_loader = PyPDFLoader("./data/sample_data.pdf")
    documents.extend(pdf_loader.load())

    # load Wikipedia article
    wiki_loader = WikipediaLoader(query="What is AI?", load_max_docs=2)
    documents.extend(wiki_loader.load())

    print("Data loading complete.")

    doc_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = doc_splitter.split_documents(documents)

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = Chroma.from_documents(docs, embedding, persist_directory=CHROMA_DB_PATH)
    db.persist()

    print("Data persistence complete.")


if __name__ == "__main__":
    data_load()