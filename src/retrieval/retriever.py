from dotenv import load_dotenv
from src.vectordb.vector_store import load_store
from src.utils.config import config

load_dotenv()

store = load_store()
retriever = store.as_retriever(search_kwargs = {"k" : config["retrieval"]["k"]})
