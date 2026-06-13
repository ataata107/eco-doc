import os

import numpy as np
from google import genai

from .config import Config

_EMBED_MODEL = "gemini-embedding-2"

# Sample queries from Table 2 of the EcoDoc paper + financial domain extras
_TEXT_SAMPLES = [
    "What is the invoice number?",
    "What is the date of the document?",
    "Who is the sender of the letter?",
    "List all line items in the invoice.",
    "What is the total amount due?",
    "What is the shipping address?",
    "What are the terms and conditions?",
    "Who signed the contract?",
    "What is the total revenue for the year?",
    "What are the total assets reported?",
    "What is the earnings per share?",
    "List the key risk factors mentioned.",
    "What was the net income this quarter?",
    "What is the operating cash flow?",
    # Academic / technical document queries
    "What threshold value is used in this method?",
    "What hyperparameters were used during training?",
    "What is the accuracy reported on the benchmark?",
    "Which datasets were used to evaluate the model?",
    "What baseline methods were compared against?",
    "What is the latency reduction achieved?",
    "How many parameters does the model have?",
    "What loss function was used?",
    "What is the F1 score on the test set?",
    "Summarize the abstract of this paper.",
]

_IMAGE_SAMPLES = [
    "Is there a signature at the bottom of the page?",
    "What color is the chart in the top-right corner?",
    "How many tables are present in the document?",
    "Is there a company logo on the first page?",
    "What is the title at the top of the document?",
    "Which section is in bold and underlined?",
    "Does the document include any handwritten notes?",
    "What is the label directly above the chart?",
    "What does the bar chart show?",
    "What trend is shown in the revenue graph?",
    "Describe the pie chart on this page.",
    "What is the y-axis label on the chart?",
    "What watermark appears on the document?",
    "How many columns does the comparison table have?",
]


class QueryIntentClassifier:
    """
    Classifies a query as 'text' or 'image' using Gemini text embeddings
    and cosine similarity against pre-built sample query lists (Section 2.2.2).
    """

    def __init__(self, config: Config):
        self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._text_embs = self._encode(_TEXT_SAMPLES)
        self._image_embs = self._encode(_IMAGE_SAMPLES)

    def classify(self, query: str) -> str:
        q = self._encode([query])
        text_score = float(np.mean(q @ self._text_embs.T))
        image_score = float(np.mean(q @ self._image_embs.T))
        return "text" if text_score >= image_score else "image"

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            r = self._client.models.embed_content(model=_EMBED_MODEL, contents=t)
            v = np.array(r.embeddings[0].values, dtype=np.float32)
            v /= np.linalg.norm(v) + 1e-9
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)
