import string
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from recipeask.utils.config import config

load_dotenv()

tavily_tool = TavilySearch(max_results=config["web_search"]["max_results"])

def web_ids(count):
    return [f"web_{letter}" for letter in string.ascii_lowercase[:count]]
