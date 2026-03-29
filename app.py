"""
Enterprise RAG Pipeline
Author: Smitakshi Gupta

A retrieval-augmented generation system for research-intensive document corpora.
Designed for enterprise environments requiring grounded, cited answers.

Run: streamlit run app.py
Requires: ANTHROPIC_API_KEY in .env file
"""

import os
import json
import time
import hashlib
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Dependencies (install via requirements.txt) ──────────────────────────────
try:
    import streamlit as st
    import anthropic
    import fitz  # PyMuPDF
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install -r requirements.txt")
    raise

# ── Constants (reflect PRD decisions) ────────────────────────────────────────
CHUNK_SIZE = 512          # tokens — best MRR@5 in eval testing
CHUNK_OVERLAP = 50        # token overlap between chunks
CONFIDENCE_THRESHOLD = 0.72  # cosine similarity floor
TOP_K = 5                 # chunks retrieved per query
HYBRID_WEIGHT = 0.7       # semantic vs keyword blend (0=pure keyword, 1=pure semantic)
MODEL = "claude-opus-4-20250514"

# ── Embedding model ───────────────────────────────────────────────────────────
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ── PDF ingestion ─────────────────────────────────────────────────────────────
def extract_text_from_pdf(uploaded_file) -> list[dict]:
    """Extract text from PDF with page tracking for citations."""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": page_num, "text": text})
    return pages

def chunk_text(pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Chunk text by approximate token count with overlap.
    Each chunk retains source page info for citations.
    Decision: 512-token chunks with 50-token overlap produced best MRR@5
    in eval testing across 256/512/1024 configurations.
    """
    chunks = []
    for page_data in pages:
        words = page_data["text"].split()
        # Approximate tokens as words * 1.3
        step = max(1, int(chunk_size / 1.3) - int(overlap / 1.3))
        window = int(chunk_size / 1.3)
        for i in range(0, len(words), step):
            chunk_words = words[i:i + window]
            if len(chunk_words) < 10:
                continue
            chunks.append({
                "text": " ".join(chunk_words),
                "page": page_data["page"],
                "chunk_id": hashlib.md5((" ".join(chunk_words)).encode()).hexdigest()[:8]
            })
    return chunks

# ── Indexing ──────────────────────────────────────────────────────────────────
def build_index(chunks: list[dict], embedder) -> tuple:
    """
    Build hybrid index: FAISS (semantic) + BM25 (keyword).
    Decision: Hybrid retrieval improved recall@5 by ~18% over pure semantic
    on domain-specific queries with proper nouns and regulatory terms.
    """
    texts = [c["text"] for c in chunks]

    # Semantic index (FAISS)
    embeddings = embedder.encode(texts, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])  # Inner product = cosine on normalized vectors
    index.add(embeddings)

    # Keyword index (BM25)
    tokenized = [t.lower().split() for t in texts]
    bm25 = BM25Okapi(tokenized)

    return index, bm25, embeddings

# ── Hybrid retrieval ──────────────────────────────────────────────────────────
def hybrid_retrieve(query: str, chunks: list[dict], index, bm25, embedder, top_k: int = TOP_K) -> list[dict]:
    """
    Retrieve using semantic + keyword blend.
    Returns chunks with confidence scores above threshold.
    """
    # Semantic scores
    q_embed = embedder.encode([query], show_progress_bar=False)
    q_embed = np.array(q_embed, dtype="float32")
    faiss.normalize_L2(q_embed)
    semantic_scores, semantic_indices = index.search(q_embed, top_k * 2)
    semantic_scores = semantic_scores[0]
    semantic_indices = semantic_indices[0]

    # Keyword scores (BM25)
    bm25_scores = bm25.get_scores(query.lower().split())
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]

    # Blend scores
    score_map = {}
    for rank, (score, idx) in enumerate(zip(semantic_scores, semantic_indices)):
        if idx < len(chunks):
            score_map[idx] = score_map.get(idx, 0) + HYBRID_WEIGHT * float(score)
    for rank, idx in enumerate(bm25_top_indices):
        normalized_bm25 = bm25_scores[idx] / (max(bm25_scores) + 1e-9)
        score_map[idx] = score_map.get(idx, 0) + (1 - HYBRID_WEIGHT) * normalized_bm25

    # Sort and threshold
    ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for idx, score in ranked:
        chunk = chunks[idx].copy()
        chunk["confidence"] = round(score, 3)
        chunk["above_threshold"] = score >= CONFIDENCE_THRESHOLD
        results.append(chunk)

    return results

# ── Generation ────────────────────────────────────────────────────────────────
def generate_answer(query: str, retrieved_chunks: list[dict], client) -> dict:
    """
    Generate a grounded answer using Claude with mandatory citations.
    Decision: Citation-first format — every answer traces to a source page.
    This is non-negotiable in regulated environments where ungrounded answers
    cannot be acted on.
    """
    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks[:TOP_K], 1):
        threshold_note = "" if chunk["above_threshold"] else " [low confidence]"
        context_blocks.append(
            f"[Source {i} | Page {chunk['page']}{threshold_note}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    system_prompt = """You are a precise research assistant for enterprise document analysis.

RULES:
1. Answer ONLY from the provided source chunks. Never add outside knowledge.
2. Every factual claim must cite its source as (Source N, Page X).
3. If the answer isn't in the sources, say: "The provided documents don't contain sufficient information to answer this question."
4. Flag any source marked [low confidence] when citing it.
5. Be concise. Lead with the direct answer, then cite evidence.
6. Never fabricate page numbers or source content."""

    user_message = f"""Question: {query}

Retrieved document chunks:
{context}

Provide a grounded, cited answer."""

    start = time.time()
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}]
    )
    latency = round(time.time() - start, 2)

    return {
        "answer": response.content[0].text,
        "latency_s": latency,
        "chunks_used": len(retrieved_chunks),
        "low_confidence_chunks": sum(1 for c in retrieved_chunks if not c["above_threshold"])
    }

# ── Evaluation metrics ────────────────────────────────────────────────────────
def compute_retrieval_metrics(retrieved_chunks: list[dict]) -> dict:
    """
    Compute observable retrieval quality signals.
    Full MRR@5 requires ground truth labels — tracked separately in eval harness.
    """
    scores = [c["confidence"] for c in retrieved_chunks]
    above = [c for c in retrieved_chunks if c["above_threshold"]]
    return {
        "avg_confidence": round(np.mean(scores), 3) if scores else 0,
        "max_confidence": round(max(scores), 3) if scores else 0,
        "chunks_above_threshold": len(above),
        "total_chunks": len(retrieved_chunks),
        "threshold_pass_rate": round(len(above) / len(retrieved_chunks), 2) if retrieved_chunks else 0
    }

# ── Streamlit UI ──────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Enterprise RAG Pipeline",
        page_icon="📄",
        layout="wide"
    )

    st.title("Enterprise RAG Pipeline")
    st.caption("Retrieval-augmented generation for research-intensive document corpora")

    # Initialize session state
    if "chunks" not in st.session_state:
        st.session_state.chunks = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "bm25" not in st.session_state:
        st.session_state.bm25 = None
    if "history" not in st.session_state:
        st.session_state.history = []
    if "doc_name" not in st.session_state:
        st.session_state.doc_name = None

    embedder = load_embedder()

    # Sidebar — document ingestion
    with st.sidebar:
        st.header("Document Corpus")
        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload research documents, reports, or regulatory filings"
        )

        if uploaded_files and st.button("Index Documents", type="primary"):
            with st.spinner("Extracting and indexing..."):
                all_chunks = []
                for f in uploaded_files:
                    pages = extract_text_from_pdf(f)
                    chunks = chunk_text(pages)
                    for c in chunks:
                        c["source"] = f.name
                    all_chunks.extend(chunks)

                if all_chunks:
                    index, bm25, _ = build_index(all_chunks, embedder)
                    st.session_state.chunks = all_chunks
                    st.session_state.index = index
                    st.session_state.bm25 = bm25
                    st.session_state.doc_name = ", ".join(f.name for f in uploaded_files)
                    st.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} document(s)")

        if st.session_state.chunks:
            st.divider()
            st.metric("Chunks indexed", len(st.session_state.chunks))
            st.metric("Confidence threshold", CONFIDENCE_THRESHOLD)
            st.metric("Retrieval strategy", "Hybrid (semantic + BM25)")

            if st.button("Clear corpus"):
                for key in ["chunks", "index", "bm25", "history", "doc_name"]:
                    st.session_state[key] = [] if key in ["chunks", "history"] else None
                st.rerun()

        st.divider()
        st.caption("**Pipeline config**")
        st.caption(f"Chunk size: {CHUNK_SIZE} tokens")
        st.caption(f"Overlap: {CHUNK_OVERLAP} tokens")
        st.caption(f"Top-K: {TOP_K}")
        st.caption(f"Hybrid weight: {HYBRID_WEIGHT}")
        st.caption(f"Model: {MODEL}")

    # Main area
    if not st.session_state.chunks:
        st.info("Upload and index documents using the sidebar to begin querying.")
        with st.expander("About this pipeline"):
            st.markdown("""
            **Architecture:** PDF ingestion → chunking (512-token, 50-token overlap) → 
            hybrid retrieval (FAISS semantic + BM25 keyword) → Claude-powered answer generation 
            with mandatory source citations.

            **Design decisions documented in [PRD.md](./PRD.md).**

            **Key metrics tracked:**
            - MRR@5 (Mean Reciprocal Rank)
            - Recall@5
            - Citation faithfulness rate
            - P90 query latency
            """)
        return

    # Query interface
    query = st.text_input(
        "Ask a question about your documents",
        placeholder="e.g. What are the key risk factors identified in the report?",
        key="query_input"
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        ask_btn = st.button("Ask", type="primary", use_container_width=True)
    with col2:
        show_chunks = st.checkbox("Show retrieved chunks", value=False)

    if ask_btn and query.strip():
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            st.error("ANTHROPIC_API_KEY not found. Add it to your .env file.")
            return

        client = anthropic.Anthropic(api_key=api_key)

        with st.spinner("Retrieving and generating..."):
            retrieved = hybrid_retrieve(
                query,
                st.session_state.chunks,
                st.session_state.index,
                st.session_state.bm25,
                embedder
            )
            result = generate_answer(query, retrieved, client)
            metrics = compute_retrieval_metrics(retrieved)

        # Answer
        st.divider()
        st.subheader("Answer")
        st.markdown(result["answer"])

        # Metrics bar
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Latency", f"{result['latency_s']}s")
        m2.metric("Avg confidence", metrics["avg_confidence"])
        m3.metric("Chunks above threshold", f"{metrics['chunks_above_threshold']}/{metrics['total_chunks']}")
        m4.metric("Low confidence chunks", result["low_confidence_chunks"],
                  delta="review these" if result["low_confidence_chunks"] > 0 else None,
                  delta_color="inverse")

        if result["low_confidence_chunks"] > 0:
            st.warning(
                f"{result['low_confidence_chunks']} retrieved chunk(s) fell below the confidence "
                f"threshold of {CONFIDENCE_THRESHOLD}. Citations from these sources are flagged in the answer."
            )

        # Retrieved chunks (optional)
        if show_chunks:
            st.divider()
            st.subheader("Retrieved chunks")
            for i, chunk in enumerate(retrieved, 1):
                confidence_color = "green" if chunk["above_threshold"] else "orange"
                with st.expander(
                    f"Source {i} | {chunk.get('source', 'Document')} | Page {chunk['page']} | "
                    f"Confidence: {chunk['confidence']}"
                ):
                    st.markdown(chunk["text"])

        # History
        st.session_state.history.append({
            "query": query,
            "answer": result["answer"],
            "latency": result["latency_s"],
            "avg_confidence": metrics["avg_confidence"]
        })

    # Query history
    if st.session_state.history:
        with st.expander(f"Query history ({len(st.session_state.history)} queries)"):
            for i, h in enumerate(reversed(st.session_state.history), 1):
                st.markdown(f"**Q{i}:** {h['query']}")
                st.caption(f"Latency: {h['latency']}s | Avg confidence: {h['avg_confidence']}")
                st.divider()

if __name__ == "__main__":
    main()
