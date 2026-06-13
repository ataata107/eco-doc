"""
EcoDoc – Streamlit UI

Run:  uv run streamlit run app.py
"""
import tempfile

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="EcoDoc", page_icon="📄", layout="wide")

st.title("📄 EcoDoc")
st.caption(
    "Cost-efficient multimodal document Q&A — dynamically routes each page "
    "to text or image processing based on query intent."
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "ecodoc" not in st.session_state:
    st.session_state.ecodoc = None
if "indexed_name" not in st.session_state:
    st.session_state.indexed_name = None
if "history" not in st.session_state:
    st.session_state.history = []


@st.cache_resource(show_spinner=False)
def build_ecodoc(top_k: int = 4):
    """Cached so models are loaded once across reruns."""
    from ecodoc.config import Config
    from ecodoc.pipeline import EcoDoc
    return EcoDoc(Config(top_k=top_k))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload & Index")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    index_name = st.text_input("Index name", value="my_doc")
    overwrite = st.checkbox("Overwrite existing index", value=False)

    if st.button("Index PDF", disabled=uploaded is None):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        with st.spinner("Indexing with Gemini Embedding 2… embedding each page as an image"):
            ecodoc = build_ecodoc()
            ecodoc.index(tmp_path, index_name, overwrite=overwrite)
            st.session_state.ecodoc = ecodoc
            st.session_state.indexed_name = index_name
            st.session_state.history = []

        st.success(f"Indexed **{uploaded.name}** as `{index_name}`")

    st.divider()
    st.header("2. Load existing index")
    load_name = st.text_input("Index name to load", value="my_doc", key="load_name")

    if st.button("Load Index"):
        try:
            with st.spinner("Loading index…"):
                ecodoc = build_ecodoc()
                ecodoc.load_index(load_name)
                st.session_state.ecodoc = ecodoc
                st.session_state.indexed_name = load_name
                st.session_state.history = []
            st.success(f"Loaded index `{load_name}`")
        except FileNotFoundError:
            st.error(f"No index named **{load_name}** found. Upload a PDF and index it first.")

    if st.session_state.indexed_name:
        st.divider()
        st.info(f"Active index: **{st.session_state.indexed_name}**")

    st.divider()
    top_k = st.slider("Pages to retrieve (top-k)", 1, 8, 4)

# ---------------------------------------------------------------------------
# Q&A
# ---------------------------------------------------------------------------
st.header("Ask a question")

with st.form("query_form", clear_on_submit=True):
    question = st.text_input(
        "Question",
        placeholder="e.g. What is total revenue?  /  What does the bar chart show?",
    )
    submitted = st.form_submit_button("Ask", disabled=st.session_state.ecodoc is None)

if submitted and question.strip():
    ecodoc = st.session_state.ecodoc
    ecodoc.config.top_k = top_k

    with st.spinner("Retrieving pages and generating answer…"):
        result = ecodoc.query(question)

    st.session_state.history.insert(0, result)

# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
for result in st.session_state.history:
    with st.container(border=True):
        st.markdown(f"**Q:** {result['question']}")
        st.markdown(f"**A:** {result['answer']}")

        col1, col2, col3 = st.columns(3)
        col1.metric("Query intent", result["intent"].upper())
        col2.metric("Pages retrieved", str(result["pages"]))
        col3.metric(
            "Modalities",
            f"{result['modalities_used'].count('text')}T "
            f"/ {result['modalities_used'].count('image')}I",
        )

        image_ctxs = [
            (ctx, pg)
            for ctx, pg in zip(result["_contexts"], result["pages"])
            if ctx["modality"] == "image"
        ]
        if image_ctxs:
            with st.expander("Retrieved page images"):
                cols = st.columns(len(image_ctxs))
                for col, (ctx, pg) in zip(cols, image_ctxs):
                    col.image(ctx["content"], caption=f"Page {pg}", use_container_width=True)

# ---------------------------------------------------------------------------
# Empty state hints
# ---------------------------------------------------------------------------
if st.session_state.ecodoc is None:
    st.warning("Upload and index a PDF (or load an existing index) using the sidebar.")
elif not st.session_state.history:
    st.info("Index ready. Type a question above.")
