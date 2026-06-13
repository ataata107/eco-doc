# EcoDoc

Implementation of [EcoDoc: A Cost-Efficient Multimodal Document Processing System for Enterprises Using LLMs](https://aclanthology.org/2025.acl-industry.18/) (ACL 2025 Industry Track).

EcoDoc dynamically selects whether to process each retrieved document page as **text or image** when answering queries — achieving up to **10× cost reduction** and **2.29× latency improvement** over always-image baselines, with no meaningful accuracy loss.

## How it works

### Indexing (offline)
1. Each PDF page is rendered as an image
2. **Gemini Embedding 2** embeds each page image natively — capturing visual layout, charts, tables, and text in a single vector
3. Page embeddings + extracted text are saved to disk

### Query time
```
User query
    │
    ▼
1. Retrieve top-k pages via cosine similarity over page embeddings
    │
    ▼
2. Query-Intent Classifier
   Compares query embedding against pre-built text/image sample lists
   → "text" or "image" intent
    │
    ├── IMAGE → send page image to GPT-4o
    │
    └── TEXT → check text relevance score (Gemini embeddings, threshold = 0.45)
                  ≥ 0.45 → send extracted text to GPT-4o  (cheap)
                  < 0.45 → fall back to page image         (accurate)
    │
    ▼
GPT-4o generates answer
```

The key insight: most queries can be answered from plain text (fast, cheap). Only visually complex queries — figures, charts, layout-dependent tables — need image processing.

## Deviations from the paper

| Component | Paper | This implementation |
|---|---|---|
| Page indexing | ColPali (~5GB local VLM) | Gemini Embedding 2 API |
| Query retrieval | ColPali text encoder | Gemini Embedding 2 API |
| Text relevance scoring | sentence-transformers | Gemini Embedding 2 API |
| OCR | Tesseract | PyMuPDF (pre-extracted at index time) |
| Classifier samples | LLM-generated per document | Hardcoded generic samples |
| Answer generation | GPT-4o | GPT-4o ✓ |

## Setup

```bash
uv sync
```

Create a `.env` file:
```
OPENAI_API_KEY=your_openai_key
GEMINI_API_KEY=your_gemini_key
```

## Run

```bash
uv run streamlit run app.py
```

1. Upload a PDF in the sidebar → click **Index PDF**
2. Ask a question
3. See query intent (TEXT/IMAGE), pages retrieved, and modality split (e.g. `3T / 1I`)

## CLI

```bash
uv run demo.py index report.pdf --name my_doc
uv run demo.py query "What is the total revenue?" --name my_doc
```

## Stack

- **Gemini Embedding 2** — multimodal page embeddings (image + text in one space)
- **GPT-4o** — answer generation
- **PyMuPDF** — PDF → page images + text extraction
- **Streamlit** — UI
- **NumPy** — cosine similarity retrieval

## Reference

```bibtex
@inproceedings{rajendran2025ecodoc,
  title     = {EcoDoc: A Cost-Efficient Multimodal Document Processing System for Enterprises Using LLMs},
  author    = {Rajendran, Ravi K. and Debnath, Biplob and Sankaradas, Murugan and Chakradhar, Srimat T.},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Industry Track)},
  year      = {2025}
}
```
