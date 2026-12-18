"""Chunk deduplicated job summaries, embed with free ONNX all-MiniLM-L6-v2, and persist a ChromaDB index."""

import re
import shutil
import time
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = DATA_DIR / "models" / "onnx_minilm"
CHROMA_DIR = DATA_DIR / "chroma_index"
COLLECTION_NAME = "job_summary_chunks"

CORE_ROLES = [
    "Data Analyst / BI",
    "Data Engineer",
    "ML / AI Engineer",
    "Data Scientist",
    "Data Architect & Governance",
    "Database / SQL Admin",
]


def clean_summary_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def chunk_text_words(text: str, chunk_size: int = 200, overlap: int = 40, min_words: int = 25) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if words else []
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if len(piece) < min_words and chunks:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_index(sample_postings: int = 600, chunk_size: int = 200, overlap: int = 40, batch_size: int = 128) -> dict:
    t_start = time.perf_counter()
    clean_df = pd.read_pickle(DATA_DIR / "processed" / "cleaned_postings.pkl")
    summaries = pd.read_csv(DATA_DIR / "raw" / "job_summary.csv")
    df = clean_df.merge(summaries, on="job_link", how="inner", validate="one_to_one")

    # Filter to core roles and deduplicate exact job summaries
    df_core = df[df["role_family"].isin(CORE_ROLES)].drop_duplicates(subset=["job_summary"], keep="first").reset_index(drop=True)

    # Extract work-mode signal from title + summary (using Week 1 insight)
    mentions_remote = (
        df_core["job_title"].str.contains(r"\bremote\b", case=False, na=False)
        | df_core["job_summary"].str.contains(r"\bremote\b", case=False, na=False)
    )
    mentions_hybrid = (
        df_core["job_title"].str.contains(r"\bhybrid\b", case=False, na=False)
        | df_core["job_summary"].str.contains(r"\bhybrid\b", case=False, na=False)
    )
    df_core["work_mode_text"] = [
        "Remote/Hybrid" if (r and h) else ("Hybrid" if h else ("Remote" if r else "Onsite/Unspecified"))
        for r, h in zip(mentions_remote, mentions_hybrid)
    ]

    # Stratified sample across all 6 core role families for fast, balanced local indexing
    if sample_postings < len(df_core):
        df_idx, _ = train_test_split(
            df_core,
            train_size=sample_postings,
            random_state=42,
            stratify=df_core["role_family"],
        )
        df_idx = df_idx.reset_index(drop=True)
    else:
        df_idx = df_core.copy()

    # Build overlapping word chunks with rich metadata
    ids, documents, metadatas = [], [], []
    for row_idx, row in df_idx.iterrows():
        cleaned_text = clean_summary_text(row["job_summary"])
        chunks = chunk_text_words(cleaned_text, chunk_size=chunk_size, overlap=overlap)
        top_skills = ", ".join(row["skills_clean_list"][:10])
        for c_idx, chunk in enumerate(chunks):
            # Prefix concise title/role header to help dense retrieval preserve posting context
            enriched_doc = f"[{row['job_title_clean']} | {row['role_family']} | {row['location_clean']}] {chunk}"
            ids.append(f"p{row_idx}_c{c_idx}")
            documents.append(enriched_doc)
            metadatas.append({
                "job_link": str(row["job_link"]),
                "job_title_clean": str(row["job_title_clean"]),
                "company": str(row["company"]),
                "role_family": str(row["role_family"]),
                "title_seniority": str(row["title_seniority"]),
                "location_clean": str(row["location_clean"]),
                "location_country": str(row["location_country"]),
                "work_mode_text": str(row["work_mode_text"]),
                "top_skills": top_skills,
                "chunk_index": int(c_idx),
                "total_chunks": int(len(chunks)),
            })

    print(
        f"Prepared {len(documents):,} chunks from {len(df_idx):,} stratified deduplicated postings "
        f"(avg {len(documents)/len(df_idx):.2f} chunks/posting)",
        flush=True,
    )

    # Configure local offline ONNX all-MiniLM-L6-v2 model
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = MODEL_DIR
    ef = ONNXMiniLM_L6_V2()

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed and upsert in batches
    for start in range(0, len(documents), batch_size):
        end = min(start + batch_size, len(documents))
        batch_docs = documents[start:end]
        batch_embs = ef(batch_docs)
        collection.add(
            ids=ids[start:end],
            documents=batch_docs,
            embeddings=batch_embs,
            metadatas=metadatas[start:end],
        )
        if end % (batch_size * 4) == 0 or end == len(documents):
            print(f"  Indexed {end:,} / {len(documents):,} chunks ({time.perf_counter()-t_start:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t_start
    stats = {
        "postings_indexed": len(df_idx),
        "chunks_indexed": collection.count(),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2 (ONNX)",
        "embedding_dim": 384,
        "chunk_size_words": chunk_size,
        "chunk_overlap_words": overlap,
        "build_seconds": round(elapsed, 2),
    }
    print("Index build complete:", stats, flush=True)
    return stats


if __name__ == "__main__":
    build_index()
