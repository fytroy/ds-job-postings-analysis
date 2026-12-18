"""Download and cache the free all-MiniLM-L6-v2 ONNX embedding model locally inside data/models/."""

from pathlib import Path
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "models" / "onnx_minilm"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def download_model() -> None:
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = MODEL_DIR
    ef = ONNXMiniLM_L6_V2()
    ef._download_model_if_not_exists()
    vec = ef(["Senior Data Engineer with Python, Apache Spark, and Snowflake"])
    print(f"Model cached in: {MODEL_DIR}")
    print(f"Embedding dimension: {len(vec[0])}, L2 norm: {sum(x * x for x in vec[0]) ** 0.5:.4f}")


if __name__ == "__main__":
    download_model()
