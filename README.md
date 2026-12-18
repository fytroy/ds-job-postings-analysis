# Data Science Job Postings & Skills — Project Repository

End-to-end data foundation, role-family classification, and semantic search engine built on the [Kaggle Data Science Job Postings and Skills](https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills) dataset (`12,217` LinkedIn job postings from January 12–17, 2024).

## Deliverables

### Week 1 — Data Foundation
- **Executed Notebook:** [`notebooks/week1_data_foundation.ipynb`](notebooks/week1_data_foundation.ipynb)
- **Working Note (224 words):** [`working_note.md`](working_note.md)
- **Charts:**
  - [`figures/chart1_top_skills.png`](figures/chart1_top_skills.png) — Top 15 In-Demand Technical & Analytical Skills
  - [`figures/chart2_geography_seniority.png`](figures/chart2_geography_seniority.png) — Top 12 Hiring Cities & Seniority Breakdown
  - [`figures/chart3_role_skill_heatmap.png`](figures/chart3_role_skill_heatmap.png) — Signature Skill Profiles Across Core Role Families

### Week 2 — Machine Learning & Semantic Search Engine
- **Executed Notebook:** [`notebooks/week2_modeling_and_retrieval.ipynb`](notebooks/week2_modeling_and_retrieval.ipynb)
- **Working Note (237 words):** [`week2_working_note.md`](week2_working_note.md)
- **Charts:**
  - [`figures/chart4_model_comparison_cm.png`](figures/chart4_model_comparison_cm.png) — Baseline vs. Improved Per-Class F1 & Confusion Matrix
  - [`figures/chart5_retrieval_eval.png`](figures/chart5_retrieval_eval.png) — 10-Query Semantic Retrieval Relevance Audit

## Key Results Summary

| Milestone | Highlight |
| :--- | :--- |
| **Week 1 Data Foundation** | Validated 1-to-1 join across 12,217 postings (`job_link`), cleaned titles/locations/skills (`74,973` → `64,010` canonical skills), flagged `26.8%` summary syndication and broken `job_type` (`99.8%` Onsite vs. `31.2%` remote/hybrid in text). |
| **Week 2 Role Classifier** | Deduplicated `6,048` unique core-role postings (zero train/test summary leakage, `job_title` excluded). Improved **Macro-F1 from `0.621` → `0.869` (+0.247)** and **Accuracy from `69.7%` → `88.0%`** (`1–2-gram` sublinear TF-IDF + class-balanced Logistic Regression, `C=5`). |
| **Week 2 Semantic Search** | Chunked `600` stratified deduplicated postings into `2,349` overlapping 200-word chunks, embedded locally with free `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-dim), indexed in **ChromaDB** (HNSW cosine). Achieved **83.3% strict Precision@3** (`88.3%` partial-credit) across 10 queries and demonstrated metadata-filtered retrieval to fix hard-constraint queries (`Q9`). |

## Repository Structure

```text
ds-job-postings-analysis/
├── notebooks/
│   ├── week1_data_foundation.ipynb       # Week 1 executed notebook (outputs & charts visible)
│   └── week2_modeling_and_retrieval.ipynb # Week 2 executed notebook (outputs & charts visible)
├── figures/                              # High-DPI PNG exports (Charts 1–5)
├── scripts/
│   ├── download_data.py                  # Reproducible Kaggle dataset download
│   ├── download_embedding_model.py       # Downloads free all-MiniLM-L6-v2 ONNX weights locally
│   ├── build_vector_index.py             # Chunks, embeds, and persists ChromaDB index
│   └── execute_notebook.py               # In-process IPython notebook runner
├── data/                                 # Gitignored (raw CSVs, processed pickle, ONNX weights, ChromaDB)
├── working_note.md                       # Week 1 working note (224 words)
├── week2_working_note.md                 # Week 2 working note (237 words)
├── requirements.txt
└── .gitignore
```

## Reproducing Locally

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/download_embedding_model.py
python scripts/build_vector_index.py
```
Then open `notebooks/week1_data_foundation.ipynb` and `notebooks/week2_modeling_and_retrieval.ipynb` in Jupyter or VS Code.
