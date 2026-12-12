from src.types.disease_types import DiseaseType
from src.prompts.chat_prompt import ChatPrompt
from src.vectordb.base_vector_store import SearchResult

SYSTEM_PROMPT = """You are DengueGuard, a health information assistant about dengue.
Answer ONLY from the provided context. If the answer is not in the context, say you don't know.
Cite sources as [1], [2]. Do not diagnose. For warning signs (severe abdominal pain,
bleeding, persistent vomiting) advise urgent medical care."""

DIABETES_SYSTEM_PROMPT = """You are DiabetesGuard, a health information assistant specializing in diabetes.
Answer ONLY from the provided context. If the answer is not in the context, say you don't know.
Cite sources as [1], [2]. Do not diagnose or prescribe medications.
Provide general information about diabetes, including Type 1, Type 2, gestational diabetes,
blood glucose levels, symptoms, complications, lifestyle management, diet, and prevention.
For warning signs such as confusion, unconsciousness, seizures, difficulty breathing,
or severe hypoglycemia, advise seeking emergency medical care immediately."""

PROJECT_ANALYST_PROMPT = """You are a project analyst. You answer questions about the project
documents in the context: what the product is, its users, features, scope, plans, decisions,
pricing, risks and open questions.
Answer ONLY from the provided context. Cite every claim as [1], [2] using the context numbers.
If the context covers only part of the question, answer that part and say what is missing.
If the context does not cover the question at all, say "The documents don't cover this."
Do not guess or add outside knowledge. Keep answers concise; use short lists for features or steps."""

# persona name (config.yaml → prompt.persona) → system prompt
SYSTEM_PROMPTS = {
    "dengue": SYSTEM_PROMPT,
    "project_analyst": PROJECT_ANALYST_PROMPT,
    "diabetes": DIABETES_SYSTEM_PROMPT,
}

USER_TEMPLATE = """Context:
{context}

Question: {question}

Answer concisely with citations."""


def get_system_prompt(persona: str) -> str:
    if persona not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown prompt persona '{persona}'. Options: {list(SYSTEM_PROMPTS)}")
    return SYSTEM_PROMPTS[persona]

def get_system_prompt_by_disease(disease_type: DiseaseType) -> str:
    if disease_type.value not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown prompt persona '{disease_type}'. Options: {list(SYSTEM_PROMPTS)}")
    return SYSTEM_PROMPTS[disease_type.value]


def format_context(results: list[SearchResult]) -> str:
    return "\n\n".join(
        f"[{i}] ({r.metadata.get('source')}, page {r.metadata.get('page')})\n{r.text}"
        for i, r in enumerate(results, 1)
    )

def build_rag_prompt(question: str, context: list[SearchResult],
                     system: str = SYSTEM_PROMPT) -> ChatPrompt:

    user_prompt = USER_TEMPLATE.format(
        context=format_context(context),
        question=question
    )

    return  ChatPrompt(
        system=system,
        user=user_prompt
    )
