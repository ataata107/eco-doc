import base64
import os
import pickle
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from google import genai
from google.genai import types

from .config import Config

_INDEX_ROOT = Path(".ecodoc_index")
_EMBED_MODEL = "gemini-embedding-2"


class SearchResult:
    def __init__(self, page_num: int, score: float, base64: str, text: str = ""):
        self.page_num = page_num
        self.score = score
        self.base64 = base64
        self.text = text


class Indexer:
    """
    PDF indexing using Gemini Embedding 2 — natively embeds page images,
    understanding visual layout, charts, and tables without OCR.
    """

    def __init__(self, config: Config):
        self.config = config
        self._gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._embeddings: np.ndarray | None = None
        self._pages: list[dict] | None = None

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index(self, pdf_path: str | Path, index_name: str, overwrite: bool = False) -> None:
        save_dir = _INDEX_ROOT / index_name
        if save_dir.exists() and not overwrite:
            self._load_from_disk(save_dir)
            return

        doc = fitz.open(str(pdf_path))
        pages = []
        embeddings = []

        for page in doc:
            # Render page as PNG image
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")
            b64 = base64.b64encode(img_bytes).decode()

            # Extract text for OCR fallback in analyzer
            text = page.get_text().strip()

            pages.append({"page_num": page.number + 1, "text": text, "base64": b64})

            # Embed the page image with Gemini
            emb = self._embed_image(img_bytes)
            embeddings.append(emb)

        emb_array = np.array(embeddings, dtype=np.float32)
        emb_array /= np.linalg.norm(emb_array, axis=1, keepdims=True) + 1e-9

        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_dir / "embeddings.npy", emb_array)
        with open(save_dir / "pages.pkl", "wb") as f:
            pickle.dump(pages, f)

        self._embeddings = emb_array
        self._pages = pages

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, index_name: str) -> None:
        save_dir = _INDEX_ROOT / index_name
        if not save_dir.exists():
            raise FileNotFoundError(f"No index found at {save_dir}")
        self._load_from_disk(save_dir)

    def _load_from_disk(self, save_dir: Path) -> None:
        self._embeddings = np.load(save_dir / "embeddings.npy")
        with open(save_dir / "pages.pkl", "rb") as f:
            self._pages = pickle.load(f)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        assert self._embeddings is not None, "Call index() or load() first."

        # Embed query as text — Gemini puts text + images in the same space
        q = self._embed_text(query)
        scores = np.dot(self._embeddings, q).flatten()  # always 1-D regardless of n_pages
        top_k = int(min(k, len(self._pages)))
        indices = np.argsort(scores)[::-1][:top_k]

        return [
            SearchResult(
                page_num=self._pages[i]["page_num"],
                score=float(scores[i]),
                base64=self._pages[i]["base64"],
                text=self._pages[i]["text"],
            )
            for i in indices
        ]

    # ------------------------------------------------------------------
    # Gemini embedding helpers
    # ------------------------------------------------------------------

    def _embed_image(self, img_bytes: bytes) -> np.ndarray:
        response = self._gemini.models.embed_content(
            model=_EMBED_MODEL,
            contents=types.Content(
                parts=[types.Part(
                    inline_data=types.Blob(mime_type="image/png", data=img_bytes)
                )]
            ),
        )
        return np.array(response.embeddings[0].values, dtype=np.float32)

    def _embed_text(self, text: str) -> np.ndarray:
        response = self._gemini.models.embed_content(
            model=_EMBED_MODEL,
            contents=text,
        )
        vec = np.array(response.embeddings[0].values, dtype=np.float32)
        vec /= np.linalg.norm(vec) + 1e-9
        return vec

    # ------------------------------------------------------------------
    # Compatibility shim
    # ------------------------------------------------------------------

    @property
    def model(self):
        return self if self._pages is not None else None
