from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


TECH_KEYWORDS = (
    "not working",
    "stopped working",
    "broken",
    "defective",
    "malfunction",
    "error",
    "won't turn on",
    "doesn't work",
    "damaged",
)


def map_to_project_query_type(row: pd.Series) -> str:
    prompt = str(row.get("prompt", "")).lower()
    intent_category = str(row.get("intent_category", "")).lower()
    intent = str(row.get("intent", "")).lower()
    sub_intent = str(row.get("sub_intent", "")).lower()

    if intent in {
        "payment_issues",
        "return_refund",
        "exchange_request",
        "order_cancellation",
        "cart_management",
    }:
        return "billing"

    if intent in {"complaint_handling", "human_handoff"}:
        return "complaint"

    if intent in {
        "product_detail_qa",
        "bundle_suggestions",
        "similarity_search",
        "product_search",
        "stock_availability",
        "gift_recommendation",
        "product_comparison",
        "personalized_recommendations",
    }:
        return "product_info"

    if intent in {"order_status", "reorder_assistance", "account_management", "faq_answering"}:
        return "general_inquiry"

    if any(keyword in prompt for keyword in TECH_KEYWORDS):
        return "technical_support"

    if intent_category == "product_discovery":
        return "product_info"

    if intent_category in {"returns_exchanges", "cart_checkout"}:
        return "billing"

    if intent_category == "customer_support":
        if "complaint" in intent or "escalation" in sub_intent:
            return "complaint"
        return "general_inquiry"

    return "general_inquiry"


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the e-commerce customer-service dataset for this project."
    )
    parser.add_argument(
        "--input",
        default="data/train-00000-of-00001.parquet",
        help="Path to the downloaded parquet dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directory for generated CSV/JSON files.",
    )
    parser.add_argument(
        "--eval-size",
        type=int,
        default=500,
        help="Number of labelled rows to sample for classification evaluation.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)
    df = df.copy()
    df["customer_query"] = df["prompt"].map(clean_text)
    df["reference_response"] = df["response"].map(clean_text)
    df["query_type"] = df.apply(map_to_project_query_type, axis=1)

    labelled = df[df["customer_query"] != ""].copy()
    usable = labelled[
        (labelled["reference_response"] != "")
        & (labelled["response_type"].isin(["text", "mixed"]))
    ].copy()

    columns = [
        "id",
        "customer_query",
        "query_type",
        "reference_response",
        "domain",
        "intent_category",
        "intent",
        "sub_intent",
        "quality_score",
        "context",
        "response_type",
    ]
    dataset_path = output_dir / "customer_service_dataset.csv"
    usable[columns].to_csv(dataset_path, index=False, encoding="utf-8-sig")

    eval_size = min(args.eval_size, len(labelled))
    per_type = max(1, eval_size // max(1, labelled["query_type"].nunique()))
    eval_parts = []
    for _, part in labelled.groupby("query_type"):
        eval_parts.append(part.sample(min(len(part), per_type), random_state=42))
    eval_df = pd.concat(eval_parts, ignore_index=True).sample(frac=1, random_state=42).head(eval_size)
    eval_path = output_dir / "classification_eval.csv"
    eval_df[["id", "customer_query", "query_type", "intent_category", "intent"]].to_csv(
        eval_path,
        index=False,
        encoding="utf-8-sig",
    )

    kb_parts = []
    for _, part in labelled[labelled["reference_response"] != ""].groupby("query_type"):
        kb_parts.append(part.sample(min(len(part), 800), random_state=42))
    kb_source = pd.concat(kb_parts, ignore_index=True).sample(frac=1, random_state=42)

    kb_records = []
    for row in kb_source.itertuples(index=False):
        kb_records.append(
            {
                "id": row.id,
                "query_type": row.query_type,
                "domain": row.domain,
                "intent": row.intent,
                "question": row.customer_query,
                "answer": row.reference_response,
                "context": clean_text(row.context),
            }
        )

    kb_path = output_dir / "knowledge_base_samples.json"
    kb_path.write_text(
        json.dumps(kb_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Loaded rows: {len(df)}")
    print(f"Usable text/mixed rows: {len(usable)}")
    print("Mapped query_type distribution for all labelled rows:")
    print(labelled["query_type"].value_counts().to_string())
    print("Mapped query_type distribution for text/mixed QA rows:")
    print(usable["query_type"].value_counts().to_string())
    print(f"Wrote: {dataset_path}")
    print(f"Wrote: {eval_path}")
    print(f"Wrote: {kb_path}")


if __name__ == "__main__":
    main()
