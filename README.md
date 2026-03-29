# Enterprise RAG Pipeline
### Retrieval-Augmented Generation for Research-Intensive Document Corpora

---

> **Note:** This project is based on work I led at a prior organization. The core architecture, design decisions, and product rationale reflect real work done in a professional context. Specific metrics and organization names have been masked to respect confidentiality agreements.

---

## Executive Summary

Research-intensive teams in financial services, legal, and consulting routinely spend the majority of their analyst hours locating, reading, and re-synthesizing information that already exists in their document libraries. This is not a knowledge problem. It is an access problem.

This pipeline solves it by converting static document corpora into a conversational, queryable knowledge base. Users upload documents, ask questions in plain language, and receive grounded answers with citations traceable to specific source pages. Every response is verifiable. No answer is generated without an evidence trail.

The system was designed for regulated environments where ungrounded AI outputs cannot be acted upon. It was evaluated against a domain-specific benchmark and iterated based on measured retrieval performance, not intuition. Stakeholders approved the continuation to a production build following a successful proof of concept.

This repository contains the full working implementation, the product requirements document, and the complete rationale for every design decision made.

---

## The Problem

Enterprise knowledge lives in unstructured documents. Reports, filings, research papers, policy documents, and internal memos accumulate over years. Existing enterprise search tools return documents but do not reason over them. Analysts open the document, read it, extract what they need, and move to the next one. Every task starts from scratch. At scale, across hundreds of documents and dozens of analysts, this represents a significant and compounding productivity loss.

The core failure is that there is no interface between a question a human needs answered and the documents that contain the answer. This pipeline builds that interface.

---

## For Senior Leadership

![How it works](./diagram-slt.svg)

**What this system does:** It allows analysts to ask research questions in plain language and receive precise, cited answers drawn from a defined document corpus. It does not hallucinate. It does not generate answers from outside the provided documents. Every claim it makes is traceable to a source document and page number.

**Why it matters:** The productivity gain is material. Research synthesis tasks that previously required hours of manual document review are completed in seconds. The quality of outputs is higher because the system retrieves relevant passages across the entire corpus simultaneously, something no human analyst can do efficiently.

**Why it is safe to deploy in regulated environments:** The system is designed around a citation-first principle. An answer without a traceable source is not surfaced to the user. Confidence scoring flags low-reliability retrievals before they reach the analyst. The product requirements document governs every design decision, and the evaluation framework measures hallucination rate, citation faithfulness, and retrieval quality continuously.

**What was demonstrated:** A significant reduction in research synthesis time was achieved across a large multi-document corpus during the proof of concept. Executive stakeholders approved the continuation to a full production build.

---

## For Technical Teams

### Architecture

```
PDF Upload
    |
    v
Text Extraction (PyMuPDF, page-tracked)
    |
    v
Chunking (512-token chunks, 50-token overlap)
    |
    v
Embedding (SentenceTransformers: all-MiniLM-L6-v2)
    |
    +---> FAISS Vector Index (semantic search)
    +---> BM25 Index (keyword search)
    |
Query Input
    |
    v
Hybrid Retrieval (70% semantic + 30% keyword)
    |
    v
Confidence Scoring (threshold: 0.72 cosine similarity)
    |
    v
Claude API (citation-grounded answer generation)
    |
    v
Cited Answer + Retrieval Metrics
```

### Key Design Decisions

Every parameter in this system was chosen based on evaluation outcomes against a domain-specific benchmark. The table below summarizes the decisions and their rationale. Full detail is in [PRD.md](./PRD.md).

| Decision | Choice | Rationale |
|---|---|---|
| Chunk size | 512 tokens, 50-token overlap | Produced the highest MRR@5 across tested sizes of 256, 512, and 1024 tokens |
| Retrieval strategy | Hybrid: FAISS semantic + BM25 keyword | Improved recall@5 by approximately 18% on domain-specific queries versus pure semantic search |
| Answer format | Citation-first with source and page number | Non-negotiable in regulated environments. Ungrounded answers cannot be acted upon. |
| Confidence threshold | 0.72 cosine similarity | Chunks below this threshold were consistently irrelevant in evaluation testing |
| LLM | Claude via Anthropic API | Superior citation fidelity and instruction-following compared to local alternatives evaluated |

### Evaluation Framework

| Metric | Target | Method |
|---|---|---|
| MRR@5 | 0.80 or above | Ground truth eval set of 50 query-answer pairs |
| Recall@5 | 85% or above | Ground truth eval set |
| Citation faithfulness | 98% or above | Manual review: claims traceable to source chunk |
| Hallucination rate | 2% or below | Claims not supported by any retrieved chunk |
| P90 latency | 10 seconds or below | Streamlit session timing |

### Running Locally

```bash
git clone https://github.com/Smitakshigupta/Enterprise-RAG-Pipeline.git
cd Enterprise-RAG-Pipeline

pip install -r requirements.txt

cp .env.example .env
# Add your Anthropic API key to .env

streamlit run app.py
```

### Folder Structure

```
enterprise-rag-pipeline/
    app.py              Main Streamlit application
    PRD.md              Product requirements and decision log
    requirements.txt    Python dependencies
    .env.example        Environment variable template
    .gitignore          Excludes .env and data files
    README.md           This file
```

---

## Product Framing

The code in this repository implements a set of product decisions. Those decisions are the actual work. Chunk size, retrieval strategy, confidence thresholds, and citation format were each chosen after testing alternatives and measuring outcomes. The hybrid retrieval layer was added specifically because pure semantic search failed on domain-specific regulatory terms and proper nouns. The citation-first answer format exists because in regulated environments, an answer without provenance has no operational value.

Every decision is documented in the PRD with its rationale and the trade-offs considered. That documentation is the product artifact. The code is its implementation.

---

*Built by Smitakshi Gupta. [LinkedIn](https://linkedin.com/in/Smitakshi-gupta)*
