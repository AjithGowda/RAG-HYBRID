from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


CHROMA_DB_PATH = "../chroma_db"

def langchain_chat_template():
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_db = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embedding)
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})
    llm = ChatGroq(model="llama3-8b-8192", temperature=0.5)

    llm_prompt = """
                    You are a helpful assistant that answers questions based on the following retrieved documents
                    Context: {context}
                    Question: {question}
                    Answer:
                """

    prompt = ChatPromptTemplate.from_messages([
        ("system", llm_prompt), ("human", "{context} {question} {answer}")])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain  = (
        {
            "context": retriever | format_docs,
            "question" : lambda x: x,
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


