# Product Requirements Document
## Enterprise RAG Pipeline for Research-Intensive Workflows

**Author:** Smitakshi Gupta, Senior AI Product Manager  
**Version:** 1.0  
**Status:** Shipped (POC → Production)  
**Last Updated:** March 2026

---

## 1. Problem Statement

Research-intensive teams — in financial services, legal, healthcare, and consulting — spend 40–60% of analyst time on document retrieval and synthesis tasks that are repetitive, error-prone, and don't scale. Existing enterprise search tools surface documents but don't reason over them. Analysts copy-paste, re-read, and re-synthesize the same content daily.

**The core problem:** Knowledge lives in unstructured documents. People can't query it like a database, so they treat every research task as a from-scratch effort.

---

## 2. Goal

Build a Retrieval-Augmented Generation (RAG) pipeline that allows enterprise users to upload a corpus of documents and query them conversationally — with grounded, cited responses traceable to source material.

**Success looks like:**
- Users get accurate, cited answers in under 10 seconds
- Hallucination rate stays below 2% (measured by citation faithfulness eval)
- Research time per task reduced by ≥ 50%
- Non-technical users can operate the tool without engineering support

---

## 3. User Personas

| Persona | Context | Core Need |
|---|---|---|
| **Research Analyst** | Financial services / consulting | Fast synthesis across 50+ reports |
| **Compliance Officer** | Regulated industries | Traceable answers with source citations |
| **Policy Advisor** | Think tanks / nonprofits | Cross-document pattern recognition |
| **Product Manager** | Tech / enterprise SaaS | Quick answers from internal knowledge bases |

---

## 4. Scope

### In Scope (v1)
- PDF document ingestion and chunking
- Vector embedding and semantic search (FAISS)
- LLM-powered answer generation with source citations
- Confidence scoring per retrieved chunk
- Simple conversational UI
- Retrieval quality metrics (MRR, recall@k)

### Out of Scope (v1)
- Multi-modal documents (images, tables)
- Real-time document sync / connectors
- Role-based access control
- Fine-tuning on proprietary corpora

---

## 5. Key Product Decisions & Rationale

### Decision 1: Chunk size = 512 tokens with 50-token overlap
**Why:** Tested 256, 512, and 1024 token chunks. 512 produced the highest MRR@5 on our eval set. Smaller chunks lost context; larger chunks diluted relevance scores and hurt retrieval precision.

### Decision 2: Hybrid retrieval (semantic + keyword)
**Why:** Pure vector search missed exact regulatory terms and proper nouns. Added BM25 keyword layer as fallback. Hybrid approach improved recall@5 by 18% on domain-specific queries.

### Decision 3: Citation-first answer format
**Why:** In regulated environments, an answer without a traceable source is not usable. Chose to surface source document + page number with every answer. Adds slight latency (~0.8s) but dramatically increases trust and adoption.

### Decision 4: Confidence threshold = 0.72
**Why:** Below 0.72 cosine similarity, retrieved chunks were frequently irrelevant. Added "low confidence" warning UI rather than suppressing answers entirely — users preferred transparency over silence.

### Decision 5: Claude via Anthropic API over open-source LLM
**Why:** Evaluated Mistral-7B and Llama-3-8B locally. Claude produced significantly better citation fidelity and instruction-following on complex multi-document queries. API cost acceptable at POC scale; revisit at 10K+ daily queries.

---

## 6. Metrics & Evaluation Framework

| Metric | Definition | Target |
|---|---|---|
| **MRR@5** | Mean reciprocal rank of correct chunk in top 5 | ≥ 0.80 |
| **Recall@5** | % of relevant chunks retrieved in top 5 | ≥ 85% |
| **Citation Faithfulness** | Answer claims traceable to source chunk | ≥ 98% |
| **Hallucination Rate** | Claims not supported by any retrieved chunk | ≤ 2% |
| **P90 Latency** | End-to-end query response time | ≤ 10s |
| **Task Completion Rate** | Users get usable answer without follow-up | ≥ 75% |

---

## 7. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Retrieval misses relevant chunks | Medium | High | Hybrid retrieval + eval-driven chunk tuning |
| LLM hallucinates beyond retrieved context | Low | Critical | Strict system prompt + faithfulness evals |
| Document parsing fails on complex PDFs | High | Medium | Fallback to raw text extraction; flag to user |
| Latency exceeds threshold at scale | Medium | Medium | Async chunk processing; caching layer |

---

## 8. Open Questions (at time of v1 launch)

- Should we support multi-turn conversation with memory, or keep each query stateless?
- At what corpus size does FAISS need to be replaced with a managed vector DB (Pinecone, Weaviate)?
- How do we handle contradictory information across documents?

---

## 9. Outcome

POC delivered within a quarter. Demonstrated significant reduction in research synthesis time across a large multi-document corpus. Stakeholders approved continuation to production build. Presented to executive leadership as a flagship responsible AI POC.

---

*This PRD reflects real product decisions made during development. It is intentionally honest about trade-offs and open questions — because good PMs document uncertainty, not just success.*
