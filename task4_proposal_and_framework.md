Part A: Solution Decision Framework Matrix


Problem	-Input Type-	Output Type-	Constraints (Latency, Cost, Explainability)	-Tool Choice-	Human Review & AI Restriction
1. GST calculation on invoices	Structured tabular numbers (line items, tax slabs, HSN codes)	Exact numeric tax breakdown & total	
Latency: <10 ms
Cost: Near zero
Explainability: 100% deterministic audit trail	
Deterministic Rule Engine / SQL / Python script	
AI MUST NOT BE USED. LLMs make arithmetic errors; statutory tax math requires 100% deterministic code.
2. Current leave balance of an employee	Structured query (Employee ID) against HRMS database	Exact integer/float days remaining	Latency: <50 ms
Cost: Near zero
Explainability: Direct database lookup	
SQL Database Query / REST API (optional NL-to-SQL wrapper only for chat UI)	
AI MUST NOT BE USED to calculate or guess balances; read directly from the source-of-truth HR database.
3. Ranking resumes for a role	Unstructured PDF/DOCX text + structured job criteria	Ordered candidate list with match scores & evidence snippets	
Latency: Seconds (batch)
Cost: Low
Explainability: High (must justify why candidate ranked higher without bias)	
Hybrid Embedding Similarity + Keyword/Skill Filter	
Human MUST review all shortlists and make final hiring decisions to prevent algorithmic bias and legal compliance risks.
4. Answering questions from a 60-page contract	Unstructured legal PDF (60 pages) + natural language question	Grounded natural language answer with exact clause citations	
Latency: 2–5 seconds
Cost: Moderate ($0.01–$0.05/query)
Explainability: High (verbatim source citations required)	
RAG (Retrieval-Augmented Generation) with semantic chunking + LLM (temp=0)	
Human (Legal Counsel) MUST review any binding interpretation, redline, or compliance sign-off.
5. Forecasting next month's sales	Structured historical time-series data (sales, seasonality, promotions)	
Numeric forecast range + confidence intervals	
Latency: Batch (minutes/hours)
Cost: Low
Explainability: Medium–High (feature drivers & trend decomposition)	
Classical Time-Series / Tabular ML (Prophet, ARIMA, or LightGBM)	
Human (Finance/Ops) MUST review forecasts before committing inventory or budget to adjust for market shocks.

1-Page Technical Proposal: 60-Page Contract Q&A System

Prepared For: Yoho Technologies Private Limited — Operations & Legal Teams
Prepared By: AI Engineering Team

1. Recommended Approach: Hybrid Retrieval-Augmented Generation (RAG)

Instead of fine-tuning an LLM (which cannot reliably memorize exact contract figures and is costly to update) or stuffing an entire 60-page PDF into every prompt, we recommend a 3-stage Hybrid RAG pipeline:
• Clause-Aware Ingestion: Parse PDFs using layout-aware extraction (PyMuPDF / pdfplumber) to preserve section headings and page numbers. Split text into overlapping 500-token chunks (100-token overlap) tagged with metadata (document_name, section, page_number).
• Hybrid Retrieval: Combine dense vector embeddings (all-MiniLM-L6-v2 or text-embedding-3-small) with BM25 keyword search so both conceptual questions ("early exit penalties") and exact legal references ("Clause 14.2", "Net 30") retrieve the top 5 most relevant passages.
• Grounded Generation: Send only the top-5 chunks to the LLM at temperature=0.0 with a strict system prompt requiring inline page/clause citations and forced abstention ("Not stated in the contract") when evidence is absent.

2. Data Requirements

• Contract Corpus: Clean, text-searchable PDF or DOCX contract files (scanned image-only PDFs must first pass through an OCR preprocessing step).
• Golden Evaluation Dataset: 50–100 representative Q&A pairs curated by legal and operations staff, including 15 unanswerable questions (clauses missing from the contract) to test hallucination resistance.

3. Evaluation Metrics & Targets

• Retrieval Recall@5: \(\geq 92\%\) (the exact clause containing the answer appears in the top 5 retrieved chunks).
• Citation Faithfulness (Groundedness): \(\geq 98\%\) (zero unsupported claims; every statement traces directly to a retrieved clause).
• Abstention Accuracy: \(\geq 95\%\) (correctly states "Not stated in the contract" when asked about missing terms).
• End-to-End Latency: \(< 4\text{ seconds}\) per query.

4. Estimated Build Time (3 Weeks Total)

• Week 1 — Ingestion & Search Baseline: Build PDF layout parser with page/section metadata, set up vector + BM25 hybrid index, and verify baseline retrieval recall.
• Week 2 — Guardrails & Evaluation: Implement strict temperature=0.0 citation prompting, run automated benchmarks against the 50–100 Q&A golden set, and tune chunk sizes.
• Week 3 — UI, Security & Legal UAT: Deploy a clean web UI with side-by-side PDF citation highlights inside a private cloud environment and complete User Acceptance Testing (UAT).

5. Key Engineering Trade-Offs

• Chunk Size vs. Cross-Clause Context: Smaller chunks (300–500 tokens) improve retrieval precision for exact numbers and dates, while larger chunks preserve exceptions written in adjacent paragraphs. Mitigation: Use overlapping chunks with parent-section headers.
• Latency vs. Retrieval Precision: Adding a cross-encoder re-ranker increases response time by ~400 ms but improves top-5 relevance by ~8–10%—a worthwhile trade-off for legal accuracy.
• Automation Speed vs. Legal Liability: The assistant reduces initial contract lookup time by 70–80%, but outputs remain decision-support tools requiring human legal counsel review before binding decisions.