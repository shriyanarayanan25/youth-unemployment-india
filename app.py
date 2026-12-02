from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

CSV_PATH = BASE_DIR / "EL_Phase2_Master_Table.csv"
DASHBOARD_PATH = BASE_DIR / "EL_Phase2_Dashboard.html"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = Flask(__name__)

REQUIRED_COLUMNS = {
    "state", "year", "youth_ur_total", "youth_ur_male", "youth_ur_female",
    "pc_nsdp_real", "higher_ed_ger", "tele_density",
    "share_agri", "share_industry", "share_services"
}


def load_data() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            "EL_Phase2_Master_Table.csv must be in the same folder as app.py."
        )
    df = pd.read_csv(CSV_PATH)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(
            "Master CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )
    df["state"] = df["state"].astype(str)
    df["year"] = df["year"].astype(str)
    return df


def number(value):
    if pd.isna(value):
        return None
    return round(float(value), 2)


def make_state_context(df: pd.DataFrame, state: str) -> dict:
    state_df = df[df["state"].str.casefold() == state.casefold()].copy()
    if state_df.empty:
        raise ValueError(f"No data found for state: {state}")

    state_df = state_df.sort_values("year")
    latest = state_df.iloc[-1]
    first = state_df.iloc[0]
    numeric_fields = [
        "youth_ur_total", "youth_ur_male", "youth_ur_female",
        "pc_nsdp_real", "higher_ed_ger", "tele_density",
        "share_agri", "share_industry", "share_services"
    ]

    yearly_data = [
        {
            "year": str(row["year"]),
            **{field: number(row[field]) for field in numeric_fields}
        }
        for _, row in state_df.iterrows()
    ]

    same_year = df[df["year"] == str(latest["year"])]["youth_ur_total"].dropna()
    state_ur = number(latest["youth_ur_total"])
    national_avg = number(same_year.mean()) if not same_year.empty else None

    return {
        "state": str(latest["state"]),
        "first_year": str(first["year"]),
        "latest_year": str(latest["year"]),
        "latest": {field: number(latest[field]) for field in numeric_fields},
        "first_year_youth_ur": number(first["youth_ur_total"]),
        "national_average_youth_ur_latest_year": national_avg,
        "state_minus_national_average_pp": (
            round(state_ur - national_avg, 2)
            if state_ur is not None and national_avg is not None else None
        ),
        "yearly_data": yearly_data,
        "data_notes": [
            "Values come from EL_Phase2_Master_Table.csv.",
            "Missing values are null; do not infer or fill them.",
            "The dataset covers survey years 2017-18 through 2023-24.",
            "Youth unemployment rate is for ages 15-29, usual status."
        ]
    }


def generate_recommendations(context: dict, question: str | None = None) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add your key to the .env file."
        )

    prompt = f"""
You are assisting with an academic dashboard about youth unemployment across Indian states.
Use ONLY the supplied dataset context. Do not invent statistics, policies, programmes,
causal explanations, or facts about the state. If evidence is insufficient, say so.

Write practical, cautious policy recommendations for the selected state.

Rules:
- Begin with a short evidence-based diagnosis.
- Give 3 to 5 recommendations. For each, state the data signal, proposed action,
  intended target group or sector, and one measurable indicator to monitor.
- Tie every data-based claim to an exact value and year in the supplied context.
- Distinguish association from causation. The data are observational.
- Do not treat dashboard cluster labels as official policy categories.
- Do not claim that education, telecom, income, or sector shares automatically
  cause unemployment changes.
- If male and female unemployment differ, mention the gap carefully and recommend
  disaggregated monitoring. Do not invent explanations.
- End with a brief limitations note: these are AI-generated suggestions, not
  evaluated interventions, and this dataset alone cannot establish causality.
- Use clear, concise language suitable for a student policy dashboard.

Dataset context (JSON):
{context}

User's additional question:
{question or "None"}
"""

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.25,
                max_output_tokens=1400
            )
        )
        answer = (response.text or "").strip()
        if not answer:
            raise RuntimeError("Gemini returned an empty response. Please try again.")
        return answer
    finally:
        client.close()


@app.get("/")
def dashboard():
    if not DASHBOARD_PATH.exists():
        return "EL_Phase2_Dashboard.html was not found beside app.py.", 404
    return send_file(DASHBOARD_PATH)


@app.get("/api/states")
def states():
    try:
        df = load_data()
        return jsonify({"states": sorted(df["state"].dropna().unique().tolist())})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/recommendations")
def recommendations():
    payload = request.get_json(silent=True) or {}
    state = payload.get("state")
    question = payload.get("question", "")

    if not isinstance(state, str) or not state.strip():
        return jsonify({"error": "Please select a state."}), 400
    if not isinstance(question, str) or len(question) > 1000:
        return jsonify({"error": "The additional question must be text under 1,000 characters."}), 400

    try:
        df = load_data()
        states_in_data = df["state"].dropna().astype(str).tolist()
        matched_state = next(
            (item for item in states_in_data if item.casefold() == state.strip().casefold()),
            None
        )
        if matched_state is None:
            return jsonify({"error": "That state is not present in the master dataset."}), 404

        context = make_state_context(df, matched_state)
        answer = generate_recommendations(context, question.strip() or None)
        return jsonify({
            "state": matched_state,
            "model": MODEL_NAME,
            "recommendations": answer,
            "data_year": context["latest_year"]
        })
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Recommendation request failed")
        message = str(exc)
        safe_message = (
            message if "GEMINI_API_KEY" in message
            else "Could not generate recommendations. Check your API key, internet connection, model access, and terminal error."
        )
        return jsonify({"error": safe_message}), 502


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
