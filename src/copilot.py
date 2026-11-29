
"""
Part D - Task 5: Tata Play Retention Copilot.
"""

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import (
    build_model_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from src.partd_rag import build_vector_database, retrieve
from src.llm_client import call_llm
from src.ticket_schemas import RetentionBrief


DATABASE_PATH = "data/tataplay.db"
PRIORITY_PATH = "outputs/retention_priority.csv"
SEGMENTS_PATH = "outputs/segments.csv"
MODEL_PATH = "outputs/churn_model.joblib"
OUTPUT_PATH = "outputs/retention_briefs.jsonl"

START_DATE = "2025-10-01"
CUTOFF_DATE = "2026-03-31"

POLICY_SOURCE = "retention_offers_policy.txt"
_COPILOT_CONTEXT = None


def get_subscriber_sql_data(subscriber_id):
    """Get tenure and failed recharge count using SQLite."""

    query = """
    SELECT
        s.subscriber_id,
        s.tenure_months,
        COUNT(
            CASE WHEN r.status = 'failed' THEN 1 END
        ) AS n_failed_6m
    FROM subscribers AS s
    LEFT JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
        AND r.recharge_date >= ?
        AND r.recharge_date <= ?
    WHERE s.subscriber_id = ?
    GROUP BY s.subscriber_id, s.tenure_months
    """

    with sqlite3.connect(DATABASE_PATH) as conn:
        result = pd.read_sql_query(
            query,
            conn,
            params=(START_DATE, CUTOFF_DATE, subscriber_id),
        )

    if result.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return result.iloc[0]


def get_risk_band(probability):
    """Convert churn probability into a risk band."""

    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


def expected_action(risk_band, tenure_months, failed_recharges):
    """Apply the retention offer policy rules."""

    if risk_band == "High" and failed_recharges >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."

    if risk_band == "High" and tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."

    if risk_band == "High":
        return "Offer a free add-on pack for 2 months."

    return "No retention offer applies; keep monitoring the account."


def validate_brief(response, subscriber_id, risk_band,
                   tenure_months, failed_recharges, sources):
    """Validate JSON, subscriber details and policy consistency."""

    brief = RetentionBrief.model_validate_json(response)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID does not match.")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band does not match.")

    if brief.recommended_action != expected_action(
        risk_band, tenure_months, failed_recharges
    ):
        raise ValueError("Recommended action does not follow policy.")

    if brief.policy_source != POLICY_SOURCE:
        raise ValueError("Incorrect policy source.")

    if brief.policy_source not in sources:
        raise ValueError("Policy source was not retrieved.")

    return brief


def _build_brief(subscriber_id, model, feature_table,
                 priority, segments, collection):
    """Build one validated retention brief for a subscriber."""

    # 1. Get SQL data
    sql_data = get_subscriber_sql_data(subscriber_id)

    tenure_months = int(sql_data["tenure_months"])
    failed_recharges = int(sql_data["n_failed_6m"])

    # 2. Get shared Part B features
    subscriber_features = feature_table[
        feature_table["subscriber_id"] == subscriber_id
    ]

    if subscriber_features.empty:
        raise ValueError("Subscriber features not found.")

    feature_row = subscriber_features.iloc[0]

    # Verify SQL and shared feature counts agree
    if int(feature_row["tenure_months"]) != tenure_months:
        raise ValueError("SQL tenure and feature tenure do not match.")

    if int(feature_row["n_failed_6m"]) != failed_recharges:
        raise ValueError("SQL and feature failed recharge counts do not match.")

    # 3. Rescore with the saved Part B model
    X = subscriber_features[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    X = X.replace({None: np.nan})

    churn_probability = float(model.predict_proba(X)[0, 1])

    # 4. Verify probability against retention priority file
    priority_row = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if priority_row.empty:
        raise ValueError("Subscriber missing from retention priority file.")

    original_probability = float(
        priority_row.iloc[0]["churn_probability"]
    )

    if not np.isclose(
        churn_probability,
        original_probability,
        atol=0.00005,
        rtol=0,
    ):
        raise ValueError(
            f"Probability mismatch for {subscriber_id}"
        )

    risk_band = get_risk_band(churn_probability)

    # 5. Get segment name
    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError("Subscriber segment not found.")

    segment_name = segment_row.iloc[0]["segment_name"]

    # 6. Retrieve policy context
    retrieval_query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved = retrieve(collection, retrieval_query, k=3)

    sources = list(dict.fromkeys(
        item["source"] for item in retrieved
    ))

    policy_context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in retrieved
    )

    # 7. Build the required prompt format
    user_prompt = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {failed_recharges}\n\n"
        "POLICY CONTEXT:\n"
        f"{policy_context}"
    )

    messages = [
        {
            "role": "system",
            "content": (
                "RETENTION BRIEF. Return one valid JSON object only. "
                "Use only the supplied policy context. Follow the "
                "retention offer rules exactly. Do not invent offers "
                "or policy details. The JSON must contain subscriber_id, "
                "risk_band, recommended_action and policy_source."
            ),
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    # 8. Parse and validate; retry up to two times
    brief = None
    last_error = None
    attempts = 0

    for attempt in range(1, 4):
        attempts = attempt
        response = call_llm(messages)

        try:
            brief = validate_brief(
                response,
                subscriber_id,
                risk_band,
                tenure_months,
                failed_recharges,
                sources,
            )
            break

        except Exception as error:
            last_error = str(error)

            if attempt < 3:
                messages.append({
                    "role": "assistant",
                    "content": response,
                })

                messages.append({
                    "role": "user",
                    "content": (
                        f"VALIDATION ERROR: {last_error}\n"
                        "Please correct the JSON and return only "
                        "a valid JSON object.\n\n"
                        f"{user_prompt}"
                    ),
                })

    # 9. Return facts and validated brief
    if brief is None:
        return {
            "subscriber_id": subscriber_id,
            "status": "manual_review",
            "attempts": attempts,
            "error": last_error,
            "churn_probability": churn_probability,
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": failed_recharges,
            "segment_name": segment_name,
            "brief": None,
        }

    return {
        "subscriber_id": subscriber_id,
        "status": "valid",
        "attempts": attempts,
        "churn_probability": churn_probability,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment_name": segment_name,
        "brief": brief.model_dump(),
    }

def initialize_copilot():
    """Load all resources once for the retention copilot."""

    global _COPILOT_CONTEXT

    if _COPILOT_CONTEXT is not None:
        return

    print("Loading subscriber data...")

    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")

    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    feature_table = build_model_features(
        subscribers, recharges
    )

    model = joblib.load(MODEL_PATH)

    print("Building policy vector database...")
    client, collection = build_vector_database()

    _COPILOT_CONTEXT = {
        "model": model,
        "feature_table": feature_table,
        "priority": priority,
        "segments": segments,
        "collection": collection,
    }


def build_brief(subscriber_id):
    """Build one retention brief using the initialized resources."""

    if _COPILOT_CONTEXT is None:
        initialize_copilot()

    return _build_brief(
        subscriber_id,
        **_COPILOT_CONTEXT
    )

def main():
    """Generate retention briefs for the 15 priority subscribers."""

    initialize_copilot()

    priority = _COPILOT_CONTEXT["priority"]

    print("\nGenerating retention briefs...")

    Path("outputs").mkdir(exist_ok=True)

    results = []

    for index, subscriber_id in enumerate(
        priority["subscriber_id"], start=1
    ):
        print(
            f"Processing {index}/{len(priority)}: {subscriber_id}"
        )

        try:
            result = build_brief(subscriber_id)

        except Exception as error:
            result = {
                "subscriber_id": subscriber_id,
                "status": "manual_review",
                "attempts": 0,
                "error": str(error),
                "brief": None,
            }

        results.append(result)

    # Save one JSON object per line
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    # Summary
    valid = [
        item for item in results
        if item["status"] == "valid"
    ]

    manual = len(results) - len(valid)

    print("\nRETENTION COPILOT SUMMARY")
    print("-------------------------")
    print("Total subscribers:", len(results))
    print("Valid briefs:", len(valid))
    print("Manual review:", manual)

    print("\nRisk band counts:")
    for band in ["High", "Medium", "Low"]:
        count = sum(
            item.get("risk_band") == band
            for item in valid
        )
        print(f"{band}: {count}")

    print("\nRecommended action counts:")
    actions = {}

    for item in valid:
        action = item["brief"]["recommended_action"]
        actions[action] = actions.get(action, 0) + 1

    for action, count in actions.items():
        print(f"{action}: {count}")

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
