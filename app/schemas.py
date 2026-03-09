from pydantic import BaseModel
from typing import List, Dict, Any


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    contexts: List[Dict[str, Any]]