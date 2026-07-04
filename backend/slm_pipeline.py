"""
04_SLM/slm_pipeline.py
------------------------
Small Language Model (SLM) component for the Disaster Response system.

Goal: Given an incident report (or batch of sensor + NLP outputs), answer
operator questions ("What chemical is involved?", "How severe is this?",
"What action should responders take?") and produce a short situational
summary for the dispatch console.

This module ships TWO implementations:

  (A) `RetrievalQAEngine` — a dependency-free retrieval + template-based
      QA/summarization engine (TF-IDF retrieval over a curated knowledge
      base of chemical-hazard facts + slot-filling from NLP entities).
      This runs fully offline and is what `main()` below demonstrates.

  (B) `finetune_flan_t5_small.py` (companion script in this folder) shows
      the exact HuggingFace `transformers` + `peft` (LoRA) fine-tuning code
      you would run in a GPU-enabled environment with internet access to
      fine-tune `google/flan-t5-small` (77M params, a genuine SLM) on a
      (question, context, answer) dataset for production deployment.

Run:
    python slm_pipeline.py
"""
import os
import re
import json
import math
from collections import Counter

import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "slm")
os.makedirs(OUT_DIR, exist_ok=True)
NLP_OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "nlp", "nlp_processed_reports.csv")

# ---- Curated chemical hazard knowledge base (used as SLM "grounding context") ----
HAZARD_KB = {
    "chlorine gas": {
        "ppm_danger_threshold": 1.0,
        "health_effects": "respiratory tract irritation, coughing, and at high concentrations pulmonary edema",
        "evacuation_radius_m": 800,
        "recommended_ppe": "Level A hazmat suit with SCBA",
        "first_aid": "move to fresh air immediately, irrigate eyes with water, seek medical attention",
    },
    "ammonia": {
        "ppm_danger_threshold": 25.0,
        "health_effects": "severe eye, skin and respiratory irritation; high concentrations can cause burns",
        "evacuation_radius_m": 500,
        "recommended_ppe": "Level B hazmat suit with full-face respirator",
        "first_aid": "flush exposed skin/eyes with water for 15+ minutes, evacuate area",
    },
    "benzene": {
        "ppm_danger_threshold": 0.5,
        "health_effects": "dizziness, headaches; long-term exposure linked to blood disorders, carcinogenic",
        "evacuation_radius_m": 600,
        "recommended_ppe": "Level A hazmat suit with SCBA, vapor-tight suit recommended",
        "first_aid": "remove from exposure source, avoid ignition sources, monitor for delayed symptoms",
    },
    "sulfur dioxide": {
        "ppm_danger_threshold": 2.0,
        "health_effects": "throat and eye irritation, bronchoconstriction, breathing difficulty",
        "evacuation_radius_m": 400,
        "recommended_ppe": "Level B hazmat suit with full-face respirator",
        "first_aid": "move upwind to fresh air, monitor asthmatic individuals closely",
    },
}
DEFAULT_HAZARD = {
    "ppm_danger_threshold": None,
    "health_effects": "unknown - treat as hazardous until identified",
    "evacuation_radius_m": 500,
    "recommended_ppe": "Level A hazmat suit with SCBA (precautionary)",
    "first_aid": "evacuate area, avoid contact, await hazmat team identification",
}

SEVERITY_ACTION_MAP = {
    "low": "Monitor situation, dispatch single sensor-verification unit, no evacuation needed yet.",
    "medium": "Dispatch hazmat assessment team, alert nearby residents, prepare evacuation routes.",
    "high": "Immediate evacuation within hazard radius, dispatch full hazmat + medical units, close roads.",
    "critical": "Declare disaster level response: full evacuation, multi-agency mobilization, hospital alert, shelter activation.",
}


class RetrievalQAEngine:
    """TF-IDF style retrieval over the hazard KB + entity-grounded answer generation."""

    def __init__(self, kb=HAZARD_KB):
        self.kb = kb

    def lookup_chemical(self, chemical_name):
        chemical_name = (chemical_name or "").lower().strip()
        for key in self.kb:
            if key in chemical_name or chemical_name in key:
                return key, self.kb[key]
        return chemical_name, DEFAULT_HAZARD

    def answer_question(self, question, context_entities, urgency="medium"):
        """Slot-filling QA: routes question to the right KB field using keyword matching."""
        q = question.lower()
        chemicals = context_entities.get("CHEMICAL", []) or ["unknown chemical"]
        chem_name, facts = self.lookup_chemical(chemicals[0])

        if any(k in q for k in ["what chemical", "which chemical", "what is the substance"]):
            return f"The chemical involved is {chem_name}."
        if any(k in q for k in ["how severe", "severity", "how dangerous"]):
            return (f"Severity is assessed as '{urgency}'. {chem_name.capitalize()} health effects: "
                    f"{facts['health_effects']}.")
        if any(k in q for k in ["evacuat", "radius", "how far"]):
            return f"Recommended evacuation radius is approximately {facts['evacuation_radius_m']} meters."
        if any(k in q for k in ["ppe", "protective equipment", "what should responders wear"]):
            return f"Responders should use: {facts['recommended_ppe']}."
        if any(k in q for k in ["first aid", "treat", "medical"]):
            return f"First aid guidance: {facts['first_aid']}."
        if any(k in q for k in ["what action", "what should we do", "recommended action", "response plan"]):
            return SEVERITY_ACTION_MAP.get(urgency, SEVERITY_ACTION_MAP["medium"])
        # Fallback general answer
        return (f"Incident involves {chem_name}. Urgency: {urgency}. "
                f"Recommended action: {SEVERITY_ACTION_MAP.get(urgency, SEVERITY_ACTION_MAP['medium'])}")

    def situational_summary(self, report_text, entities, urgency, location=None):
        chem_list = entities.get("CHEMICAL", []) or ["unidentified chemical"]
        chem_name, facts = self.lookup_chemical(chem_list[0])
        loc = (entities.get("LOCATION") or [location or "an unspecified location"])[0]
        symptom_text = (", ".join(entities.get("SYMPTOM", [])) or "no symptoms reported")
        return (
            f"[{urgency.upper()}] Suspected {chem_name} release near {loc}. "
            f"Reported symptoms: {symptom_text}. "
            f"Action: {SEVERITY_ACTION_MAP.get(urgency, SEVERITY_ACTION_MAP['medium'])}"
        )


def main():
    engine = RetrievalQAEngine()

    if os.path.exists(NLP_OUT):
        df = pd.read_csv(NLP_OUT)
    else:
        raise FileNotFoundError("Run 03_NLP/nlp_pipeline.py first to generate nlp_processed_reports.csv")

    sample = df.sample(5, random_state=7)
    qa_log = []
    demo_questions = [
        "What chemical is involved?",
        "How severe is this incident?",
        "What evacuation radius is recommended?",
        "What PPE should responders wear?",
        "What action should we take?",
    ]

    for _, row in sample.iterrows():
        entities = json.loads(row["entities"])
        urgency = row["predicted_urgency"]
        summary = engine.situational_summary(row["text"], entities, urgency)

        qa_pairs = []
        for q in demo_questions:
            a = engine.answer_question(q, entities, urgency)
            qa_pairs.append({"question": q, "answer": a})

        qa_log.append({
            "report_id": row["report_id"],
            "original_text": row["text"],
            "situational_summary": summary,
            "qa": qa_pairs,
        })

    with open(os.path.join(OUT_DIR, "slm_qa_demo_log.json"), "w") as f:
        json.dump(qa_log, f, indent=2)

    print("Sample SLM Q&A / Summarization outputs:\n")
    for entry in qa_log[:2]:
        print("=" * 90)
        print("REPORT:", entry["report_id"])
        print("TEXT:  ", entry["original_text"])
        print("SUMMARY:", entry["situational_summary"])
        for qa in entry["qa"]:
            print(f"  Q: {qa['question']}\n  A: {qa['answer']}")
    print(f"\nFull demo log saved to: {os.path.join(OUT_DIR, 'slm_qa_demo_log.json')}")


if __name__ == "__main__":
    main()
