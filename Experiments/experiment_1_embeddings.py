"""
Experiment 1: Retrieval Pipeline Improvement for TAXGPT

Goal:
Improve the retrieval stage of the RAG pipeline by:
1. Comparing the baseline embedding model with an improved multilingual embedding model.
2. Improving fatwa preprocessing by combining each fatwa question and answer
   into one complete retrieval chunk.

Baseline:
- sentence-transformers/all-mpnet-base-v2

Improved Retrieval:
- intfloat/multilingual-e5-base
- BAAI/bge-m3

Evaluation metrics:
- Hit@1
- Hit@3
- Hit@5
- MRR

Expected project structure:
TAXGPT/
│
├── archive/
│   ├── law_2025.docx
│   ├── Health_Contribution.docx
│   ├── income_tax_law.docx
│   ├── instructions_2012.docx
│   └── fatwas.xlsx
│
├── evaluation_questions.csv
│
└── experiments/
    └── experiment_1_embeddings.py
"""

from pathlib import Path
import time
import json
import re

import pandas as pd
import faiss
import docx2txt
from sentence_transformers import SentenceTransformer


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "archive"
EVALUATION_FILE = PROJECT_ROOT / "evaluation_questions.csv"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Embedding models to compare
# ============================================================

EMBEDDING_MODELS = {
    "baseline_all_mpnet": {
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "query_prefix": "",
        "passage_prefix": "",
        "normalize": False,
        "index_type": "l2",
    },
    "experiment_multilingual_e5_with_fatwa_fix": {
        "model_name": "intfloat/multilingual-e5-base",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "normalize": True,
        "index_type": "ip",
    },
    "experiment_bge_m3_with_fatwa_fix": {
        "model_name": "BAAI/bge-m3",
        "query_prefix": "",
        "passage_prefix": "",
        "normalize": True,
        "index_type": "ip",
    },
}


# ============================================================
# Text utilities
# ============================================================

def normalize_column_name(col) -> str:
    """
    Normalize Excel column names by removing extra spaces.
    This helps detect Arabic columns even if they contain double spaces.
    """
    col = str(col).strip()
    col = re.sub(r"\s+", " ", col)
    return col


def safe_cell_value(value) -> str:
    """
    Convert Excel cell value to clean string.
    Handles NaN and empty values safely.
    """
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.lower() == "nan":
        return ""

    return value


# ============================================================
# Document loading
# ============================================================

def load_docx(path: Path) -> str:
    """
    Load text from a DOCX file.
    """
    if not path.exists():
        print(f"[WARNING] Missing file: {path}")
        return ""

    try:
        text = docx2txt.process(str(path))
        return text or ""
    except Exception as e:
        print(f"[ERROR] Could not load {path.name}: {e}")
        return ""


def chunk_text(text: str, max_words: int = 500, overlap: int = 50) -> list[str]:
    """
    Split long legal documents into overlapping chunks.

    max_words:
        Maximum number of words per chunk.

    overlap:
        Number of words shared between consecutive chunks.
    """
    words = text.split()

    if not words:
        return []

    chunks = []
    step = max_words - overlap

    for start in range(0, len(words), step):
        chunk_words = words[start:start + max_words]
        chunk = " ".join(chunk_words).strip()

        if chunk:
            chunks.append(chunk)

    return chunks


def detect_fatwa_columns(df_fatwas: pd.DataFrame):
    """
    Detect the fatwa question and answer columns flexibly.

    Expected examples:
    - Question column: الاستفسار
    - Answer column: الفتوى الضريبية " قيمة مضافة"  " الرد على الاستفسار "
    """

    fatwa_q_col = None
    fatwa_a_col = None

    for col in df_fatwas.columns:
        clean_col = normalize_column_name(col)

        if "الاستفسار" in clean_col and "الرد" not in clean_col:
            fatwa_q_col = col

        if "الفتوى الضريبية" in clean_col or "الرد على الاستفسار" in clean_col:
            fatwa_a_col = col

    return fatwa_q_col, fatwa_a_col


def build_chunks() -> list[dict]:
    """
    Load legal documents and fatwas, then convert them into retrieval chunks.

    Each returned chunk has this format:

    {
        "source": "income_tax",
        "text": "...",
        "chunk_id": "income_tax_0"
    }
    """

    all_chunks = []

    # ------------------------------------------------------------
    # Load DOCX legal documents
    # ------------------------------------------------------------

    documents = {
        "law_2025": DATA_DIR / "law_2025.docx",
        "health_contribution": DATA_DIR / "Health_Contribution.docx",
        "income_tax": DATA_DIR / "income_tax_law.docx",
        "instructions_2012": DATA_DIR / "instructions_2012.docx",
    }

    print("\nLoading DOCX legal documents...")

    for source_name, path in documents.items():
        text = load_docx(path)
        chunks = chunk_text(text)

        print(f"- {source_name}: {len(text):,} characters, {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": source_name,
                "text": chunk,
                "chunk_id": f"{source_name}_{i}",
            })

    # ------------------------------------------------------------
    # Load fatwas.xlsx with improved combined Q/A chunking
    # ------------------------------------------------------------

    fatwa_path = DATA_DIR / "fatwas.xlsx"

    print("\nLoading fatwas.xlsx with improved combined Q/A chunking...")

    if fatwa_path.exists():
        try:
            df_fatwas = pd.read_excel(fatwa_path)
            df_fatwas = df_fatwas.dropna(how="all")

            fatwa_q_col, fatwa_a_col = detect_fatwa_columns(df_fatwas)

            if fatwa_q_col is None or fatwa_a_col is None:
                print("[WARNING] Expected fatwa columns were not found.")
                print("Available columns:")
                print(list(df_fatwas.columns))
            else:
                print(f"- Detected fatwa question column: {fatwa_q_col}")
                print(f"- Detected fatwa answer column: {fatwa_a_col}")

                added = 0

                for idx, row in df_fatwas.iterrows():
                    question = safe_cell_value(row.get(fatwa_q_col, ""))
                    answer = safe_cell_value(row.get(fatwa_a_col, ""))

                    if not question and not answer:
                        continue

                    # Important improvement:
                    # Store the fatwa question and its answer together.
                    # This keeps the full meaning in one retrieval unit.
                    combined_fatwa_text = f"""
مصدر الوثيقة: فتوى ضريبية
نوع النص: سؤال وإجابة من الفتاوى الضريبية

الاستفسار:
{question}

الرد الضريبي / الفتوى:
{answer}
""".strip()

                    all_chunks.append({
                        "source": "fatwa",
                        "text": combined_fatwa_text,
                        "chunk_id": f"fatwa_qa_{idx}",
                    })

                    added += 1

                print(f"- fatwa: {added} combined question-answer chunks added")

        except Exception as e:
            print(f"[ERROR] Could not load fatwas.xlsx: {e}")
    else:
        print(f"[WARNING] Missing file: {fatwa_path}")

    print(f"\nTotal chunks loaded: {len(all_chunks)}")

    if not all_chunks:
        raise RuntimeError("No chunks were loaded. Check your archive folder and file names.")

    return all_chunks


# ============================================================
# FAISS indexing and retrieval
# ============================================================

def prepare_texts_for_model(chunks: list[dict], passage_prefix: str) -> list[str]:
    """
    Add passage prefix when required by the embedding model.

    E5 models work better with:
    - query: ...
    - passage: ...
    """
    return [passage_prefix + chunk["text"] for chunk in chunks]


def build_faiss_index(
    model: SentenceTransformer,
    chunks: list[dict],
    passage_prefix: str = "",
    normalize: bool = False,
    index_type: str = "l2",
):
    """
    Build a FAISS index for the given embedding model.
    """
    texts = prepare_texts_for_model(chunks, passage_prefix)

    print("Encoding document chunks...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=16,
    )

    embeddings = embeddings.astype("float32")

    if normalize:
        faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    if index_type == "ip":
        index = faiss.IndexFlatIP(dimension)
    else:
        index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


def retrieve(
    query: str,
    model: SentenceTransformer,
    index,
    chunks: list[dict],
    top_k: int = 5,
    query_prefix: str = "",
    normalize: bool = False,
):
    """
    Retrieve the top-k most relevant chunks for a given question.
    """
    query_text = query_prefix + query

    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype("float32")

    if normalize:
        faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for rank, idx in enumerate(indices[0], start=1):
        chunk = chunks[int(idx)]

        results.append({
            "rank": rank,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "score": float(scores[0][rank - 1]),
            "text_preview": chunk["text"][:300].replace("\n", " "),
        })

    return results


# ============================================================
# Evaluation
# ============================================================

def load_evaluation_questions() -> pd.DataFrame:
    """
    Load the evaluation questions CSV file.
    """
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(f"Missing evaluation file: {EVALUATION_FILE}")

    df = pd.read_csv(EVALUATION_FILE)

    required_columns = {"id", "question", "expected_source"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"evaluation_questions.csv is missing columns: {missing}")

    return df


def evaluate_model(
    model_key: str,
    model_config: dict,
    chunks: list[dict],
    questions_df: pd.DataFrame,
    top_k: int = 5,
):
    """
    Evaluate one embedding model using Hit@1, Hit@3, Hit@5, and MRR.
    """

    print("\n" + "=" * 80)
    print(f"Evaluating model: {model_key}")
    print(f"Model name: {model_config['model_name']}")
    print("=" * 80)

    start_time = time.time()

    model = SentenceTransformer(model_config["model_name"])

    index = build_faiss_index(
        model=model,
        chunks=chunks,
        passage_prefix=model_config["passage_prefix"],
        normalize=model_config["normalize"],
        index_type=model_config["index_type"],
    )

    rows = []

    for _, row in questions_df.iterrows():
        question_id = row["id"]
        question = row["question"]
        expected_source = row["expected_source"]

        retrieved = retrieve(
            query=question,
            model=model,
            index=index,
            chunks=chunks,
            top_k=top_k,
            query_prefix=model_config["query_prefix"],
            normalize=model_config["normalize"],
        )

        retrieved_sources = [item["source"] for item in retrieved]

        hit_at_1 = expected_source in retrieved_sources[:1]
        hit_at_3 = expected_source in retrieved_sources[:3]
        hit_at_5 = expected_source in retrieved_sources[:5]

        reciprocal_rank = 0.0

        for rank, source in enumerate(retrieved_sources, start=1):
            if source == expected_source:
                reciprocal_rank = 1.0 / rank
                break

        rows.append({
            "model_key": model_key,
            "question_id": question_id,
            "question": question,
            "expected_source": expected_source,

            "rank_1_source": retrieved_sources[0] if len(retrieved_sources) > 0 else None,
            "rank_2_source": retrieved_sources[1] if len(retrieved_sources) > 1 else None,
            "rank_3_source": retrieved_sources[2] if len(retrieved_sources) > 2 else None,
            "rank_4_source": retrieved_sources[3] if len(retrieved_sources) > 3 else None,
            "rank_5_source": retrieved_sources[4] if len(retrieved_sources) > 4 else None,

            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "hit_at_5": hit_at_5,
            "reciprocal_rank": reciprocal_rank,

            "top_5_chunks_json": json.dumps(retrieved, ensure_ascii=False),
        })

    results_df = pd.DataFrame(rows)

    elapsed = time.time() - start_time

    summary = {
        "model_key": model_key,
        "model_name": model_config["model_name"],
        "num_questions": len(questions_df),
        "hit_at_1": float(results_df["hit_at_1"].mean()),
        "hit_at_3": float(results_df["hit_at_3"].mean()),
        "hit_at_5": float(results_df["hit_at_5"].mean()),
        "mrr": float(results_df["reciprocal_rank"].mean()),
        "elapsed_seconds": round(elapsed, 2),
    }

    print("\nSummary:")
    print(f"- Hit@1: {summary['hit_at_1']:.3f}")
    print(f"- Hit@3: {summary['hit_at_3']:.3f}")
    print(f"- Hit@5: {summary['hit_at_5']:.3f}")
    print(f"- MRR:   {summary['mrr']:.3f}")
    print(f"- Time:  {summary['elapsed_seconds']} seconds")

    return results_df, summary


def analyze_by_source(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create source-level analysis to show which legal sources improved
    and which sources still fail.
    """
    source_summary = (
        results_df
        .groupby("expected_source")
        .agg(
            questions=("question_id", "count"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            hit_at_5=("hit_at_5", "mean"),
            mrr=("reciprocal_rank", "mean"),
        )
        .reset_index()
    )

    return source_summary


# ============================================================
# Main experiment
# ============================================================

def main():
    print("\nStarting Experiment 1: Retrieval Pipeline Improvement")
    print("This experiment compares baseline embeddings with multilingual E5 and BGE-M3")
    print("and uses improved combined question-answer fatwa chunks.")

    chunks = build_chunks()
    questions_df = load_evaluation_questions()

    print(f"\nLoaded {len(questions_df)} evaluation questions.")

    all_results = []
    summaries = []

    for model_key, model_config in EMBEDDING_MODELS.items():
        results_df, summary = evaluate_model(
            model_key=model_key,
            model_config=model_config,
            chunks=chunks,
            questions_df=questions_df,
            top_k=5,
        )

        all_results.append(results_df)
        summaries.append(summary)

        # Save detailed results for this model
        model_result_path = RESULTS_DIR / f"{model_key}_retrieval_results.csv"
        results_df.to_csv(model_result_path, index=False, encoding="utf-8-sig")

        print(f"Saved detailed results to: {model_result_path}")

        # Save source-level analysis for this model
        source_summary_df = analyze_by_source(results_df)
        source_summary_path = RESULTS_DIR / f"{model_key}_source_summary.csv"
        source_summary_df.to_csv(source_summary_path, index=False, encoding="utf-8-sig")

        print(f"Saved source-level summary to: {source_summary_path}")

    combined_results_df = pd.concat(all_results, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    combined_results_path = RESULTS_DIR / "experiment_1_combined_retrieval_results.csv"
    summary_path = RESULTS_DIR / "experiment_1_summary.csv"

    combined_results_df.to_csv(combined_results_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("Final comparison")
    print("=" * 80)
    print(summary_df)

    print("\nSaved files:")
    print(f"- {combined_results_path}")
    print(f"- {summary_path}")

    print("\nExperiment 1 completed successfully.")


if __name__ == "__main__":
    main()