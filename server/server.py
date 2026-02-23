from fastapi import FastAPI
from langserve import add_routes
from server.langchain import langchain_chat_template

app = FastAPI(description="RAG Hybrid chat Bot",  version="1.0")
rag_chain = langchain_chat_template()

add_routes(app, rag_chain, path="/rag")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
