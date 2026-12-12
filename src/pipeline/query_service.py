from src.prompts.prompt_templates import get_system_prompt_by_disease
from src.types.disease_types import DiseaseType
from src.llm.llm_client import LLmClient
from src.prompts.prompt_templates import SYSTEM_PROMPT, build_rag_prompt
from src.retrieval.retriever import Retriever
from src.utils.helpers import get_logger

log = get_logger("api")

class QueryService:
    def __init__(self,  retriever: Retriever,llm: LLmClient, system_prompt: str = SYSTEM_PROMPT):
        self.retriever = retriever
        self.llm = llm
        self.system_prompt = system_prompt

    def ask(self,question:str,disease_type:DiseaseType, top_k: int | None = None) -> dict:
         retrieved_data = self.retriever.search(question=question,collection_name=disease_type.value, top_k=top_k)
         system_prompt = get_system_prompt_by_disease(disease_type)
         prompt = build_rag_prompt(question, retrieved_data, system=system_prompt)
         log.info(f"user - Prompt:----- {prompt.user}")
         answer = self.llm.generate(prompt)
         return {
             "answer": answer,
             "sources": [{"id": i, **r.metadata, "score": round(r.score, 3)}
                         for i, r in enumerate(retrieved_data, 1)]
         }