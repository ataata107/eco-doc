import base64
import io
from pathlib import Path
from typing import Optional

from openai import OpenAI
from PIL import Image

from .analyzer import PageAnalyzer
from .classifier import QueryIntentClassifier
from .config import Config
from .indexer import Indexer


class EcoDoc:
    """
    Main EcoDoc orchestrator.

    Implements the two-phase pipeline from the paper:
      - Indexing: PDF → Gemini Embedding 2 (image embeddings) → numpy cosine store
      - Question Answering: retrieve top-k pages → classify query intent →
        select text or image modality per page → generate answer with LLM
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.indexer = Indexer(self.config)
        self.classifier = QueryIntentClassifier(self.config)
        self.analyzer = PageAnalyzer(self.config)
        self._client = OpenAI()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index(self, pdf_path: str | Path, index_name: str, overwrite: bool = False) -> None:
        print(f"Indexing '{pdf_path}' as '{index_name}'...")
        self.indexer.index(pdf_path, index_name, overwrite=overwrite)
        print("Indexing complete.")

    def load_index(self, index_name: str) -> None:
        self.indexer.load(index_name)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict:
        """
        Ask a question over the indexed document.

        Returns:
          {
            "question": str,
            "answer": str,
            "intent": "text" | "image",
            "pages": [int, ...],
            "modalities_used": ["text"|"image", ...],
          }
        """
        assert self.indexer.model is not None, "Call index() or load_index() first."

        intent = self.classifier.classify(question)
        results = self.indexer.search(question, k=self.config.top_k)
        contexts = [self.analyzer.get_context(r, question, intent) for r in results]
        answer = self._generate(question, contexts)

        return {
            "question": question,
            "answer": answer,
            "intent": intent,
            "pages": [r.page_num for r in results],
            "modalities_used": [c["modality"] for c in contexts],
            "_contexts": contexts,  # included for UI rendering
        }

    # ------------------------------------------------------------------
    # LLM answer generation
    # ------------------------------------------------------------------

    def _generate(self, question: str, contexts: list[dict]) -> str:
        content = []

        for i, ctx in enumerate(contexts):
            if ctx["modality"] == "image":
                b64 = self._image_to_b64(ctx["content"])
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                })
            else:
                content.append({
                    "type": "text",
                    "text": f"[Page {ctx['page_num']} – extracted text]\n{ctx['content']}",
                })

        content.append({"type": "text", "text": f"\nQuestion: {question}\nAnswer:"})

        response = self._client.chat.completions.create(
            model=self.config.llm_model,
            max_tokens=self.config.max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _image_to_b64(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
