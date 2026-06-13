import base64
import io
import os

import numpy as np
from google import genai
from PIL import Image

from .config import Config

_EMBED_MODEL = "gemini-embedding-2"


class PageAnalyzer:
    """
    Page Content Analyzer + Text Relevance Scorer (Section 2.2.2).

    For pages routed to the 'text' path:
      1. Use PyMuPDF-extracted text stored at index time.
      2. Score semantic similarity between page text and query via Gemini embeddings.
      3. If similarity >= relevance_threshold, send text to LLM; otherwise send image.
    """

    def __init__(self, config: Config):
        self.config = config
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def get_context(self, result, query: str, intent: str) -> dict:
        # Image path — decode and return immediately
        if intent == "image":
            return {
                "modality": "image",
                "content": self._b64_to_image(result.base64),
                "page_num": result.page_num,
            }

        # Text path — check relevance before touching the image
        text = result.text
        score = self._relevance(text, query) if text else 0.0

        if text and score >= self.config.relevance_threshold:
            return {"modality": "text", "content": text, "page_num": result.page_num}

        # Text not relevant enough — fall back to image
        return {
            "modality": "image",
            "content": self._b64_to_image(result.base64),
            "page_num": result.page_num,
        }

    def _b64_to_image(self, b64: str) -> Image.Image:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

    def _relevance(self, text: str, query: str) -> float:
        def _embed(s: str) -> np.ndarray:
            r = self._client.models.embed_content(model=_EMBED_MODEL, contents=s)
            v = np.array(r.embeddings[0].values, dtype=np.float32)
            return v / (np.linalg.norm(v) + 1e-9)

        return float(_embed(text) @ _embed(query))
