from dataclasses import dataclass


@dataclass
class Config:
    # Number of pages to retrieve per query
    top_k: int = 4

    # Text relevance threshold — below this we fall back to image (Section 2.2.2)
    relevance_threshold: float = 0.45

    # OpenAI model for answer generation (paper uses GPT-4o)
    llm_model: str = "gpt-4o"
    max_tokens: int = 1024
