from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from recipeask.prompts.prompt_templates import (
    answer_prompt,
    grading_prompt,
    refine_prompt,
    rewrite_prompt,
)
from recipeask.utils.config import config

load_dotenv()

llm = ChatOpenAI(model=config["llm"]["model"], temperature=config["llm"]["temperature"])
answer_chain = answer_prompt | llm


class DocScore(BaseModel):
    score: float = Field(
        ...,
        description="How well this recipe alone answers the question. 1.0: it answers it fully. 0.0: it's unrelated",
        ge=0,
        le=1,
    )
    reason: str = Field(..., description="One short line explaining the score")


grading_model = llm.with_structured_output(DocScore)
grading_chain = grading_prompt | grading_model


class WebQuery(BaseModel):
    query: str = Field(
        ..., description="4-10 keywords for a web search. No full sentence, and no answer"
    )


rewrite_model = llm.with_structured_output(WebQuery)
rewrite_chain = rewrite_prompt | rewrite_model


class KeptStrips(BaseModel):
    keep: list[int] = Field(
        ...,
        description="The numbers of the strips that directly help answer the question. An empty list if none do",
    )


refine_model = llm.with_structured_output(KeptStrips)
refine_chain = refine_prompt | refine_model
