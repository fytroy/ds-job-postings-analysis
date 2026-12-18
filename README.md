# Data Science Job Postings & Skills — Week 1 Data Foundation

Week 1 data foundation for analyzing the [Kaggle Data Science Job Postings and Skills](https://www.kaggle.com/datasets/asaniczka/data-science-job-postings-and-skills) dataset (`12,217` LinkedIn job postings from January 12–17, 2024).

## Deliverables

- **Executed Analysis Notebook (outputs & charts visible):** [`notebooks/week1_data_foundation.ipynb`](notebooks/week1_data_foundation.ipynb)
- **Working Note (224 words, for Week 3):** [`working_note.md`](working_note.md)
- **Exported Charts:**
  - [`figures/chart1_top_skills.png`](figures/chart1_top_skills.png) — Top 15 In-Demand Technical & Analytical Skills
  - [`figures/chart2_geography_seniority.png`](figures/chart2_geography_seniority.png) — Top 12 Hiring Cities & Seniority Breakdown
  - [`figures/chart3_role_skill_heatmap.png`](figures/chart3_role_skill_heatmap.png) — Signature Skill Profiles Across Core Role Families

## Repository Structure

```text
ds-job-postings-analysis/
├── notebooks/
│   └── week1_data_foundation.ipynb   # Main executed notebook (load, join, validate, clean, explore, visualise, working note)
├── figures/                          # High-DPI PNG exports of the 3 labelled charts
├── scripts/
│   ├── download_data.py              # Reproducible Kaggle dataset download & extraction script
│   └── execute_notebook.py           # In-process IPython notebook runner
├── data/                             # Gitignored local dataset directory (raw CSVs & cleaned pickle)
├── working_note.md                   # Standalone 224-word working note for Week 3
├── requirements.txt                  # Python dependencies
└── .gitignore
```

## Reproducing Locally

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download and extract the three Kaggle CSV files (`job_postings.csv`, `job_skills.csv`, `job_summary.csv`) into `data/raw/`:
   ```bash
   python scripts/download_data.py
   ```
3. Open and run `notebooks/week1_data_foundation.ipynb` in Jupyter or VS Code (or re-execute via `python scripts/execute_notebook.py notebooks/week1_data_foundation.ipynb notebooks`).

## Key Week 1 Highlights

- **Exact 1-to-1 Join:** `job_postings.csv`, `job_skills.csv`, and `job_summary.csv` align cleanly on `job_link` (`12,217` rows, `0` unmatched keys, `1` missing location, `5` missing skill strings).
- **Documented Cleaning:** Standardized job titles into role families and 5 seniority tiers, parsed 3 incompatible location schemas into canonical city/region/country columns, and reduced `74,973` raw NER skill strings to `64,010` canonical deduplicated skills.
- **Key Surprises for Week 3:** `26.8%` of rows share repeated job descriptions (syndication), structured `job_type` tags `99.8%` as `"Onsite"` despite `31.2%` mentioning remote/hybrid in text, `job_level` only uses two coarse tiers, and keyword scraping introduced non-core roles.
