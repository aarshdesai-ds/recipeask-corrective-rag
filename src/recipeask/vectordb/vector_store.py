from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from recipeask.ingestion.loader import load_recipes
from recipeask.utils.config import config


def build_store():
    docs = load_recipes()
    embedding_model = OpenAIEmbeddings(model = config["embeddings"]["model"])
    ids = [doc.metadata['id'] for doc in docs]
    store = Chroma(
        collection_name = config["vectordb"]["collection_name"],
        embedding_function=embedding_model,
        persist_directory=config["vectordb"]["persist_directory"]
    )
    store.add_documents(docs, ids = ids)
    return store

def load_store():
    embedding_model = OpenAIEmbeddings(model = config["embeddings"]["model"])
    store = Chroma(
            collection_name = config["vectordb"]["collection_name"],
            embedding_function=embedding_model,
            persist_directory=config["vectordb"]["persist_directory"]
        )
    return store
