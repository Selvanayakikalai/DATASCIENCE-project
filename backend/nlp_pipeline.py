"""
03_NLP/nlp_pipeline.py
------------------------
NLP pipeline for processing free-text chemical-spill incident reports.

Pipeline stages:
  1. Text preprocessing (cleaning, tokenization)
  2. Named Entity Recognition (NER)   - extract CHEMICAL, LOCATION, SYMPTOM entities
  3. Sentiment / Urgency analysis      - classify report urgency (low/medium/high/critical)
  4. Extractive Summarization          - produce a 1-line summary per report

Implementation note:
  This pipeline is implemented with a rule-based / lexicon-driven approach
  (regex + curated gazetteers + TF-IDF sentence scoring) so it runs fully
  offline with zero external model downloads. In a production environment,
  swap Stage 2 for spaCy's `en_core_web_trf` NER model and Stage 3/4 for a
  HuggingFace transformer pipeline (e.g. `distilbert-base-uncased-finetuned-sst-2-english`
  for sentiment, `facebook/bart-large-cnn` for abstractive summarization) -
  the integration points are clearly marked below with `# HF-SWAP-POINT`.

Run:
    python nlp_pipeline.py
"""
import os
import re
import json
import math
from collections import Counter

import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "incident_reports.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "nlp")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Gazetteers for rule-based NER ----------------
CHEMICAL_GAZETTEER = [
    "chlorine gas", "chlorine", "ammonia", "benzene", "sulfur dioxide",
    "an unknown chemical", "unknown chemical", "hydrogen sulfide", "methane"
]
SYMPTOM_GAZETTEER = [
    "coughing", "burning eyes", "difficulty breathing", "dizziness",
    "nausea", "throat irritation"
]
URGENCY_LEXICON = {
    "critical": ["mass casualties", "unconscious", "evacuated", "evacuation", "collapsing", "fatal", "dying"],
    "high": ["thick visible gas cloud", "severe breathing difficulty", "hazmat", "multiple people",
              "immediately", "emergency"],
    "medium": ["strong odor", "several people coughing", "moderate eye irritation", "strong smell"],
    "low": ["faint smell", "minor irritation", "no major symptoms"],
}


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_entities(raw_text):
    """Rule-based NER over chemicals, locations (capitalized phrases), and symptoms."""
    text_lower = raw_text.lower()

    chemicals_found = sorted(set(c for c in CHEMICAL_GAZETTEER if c in text_lower),
                              key=len, reverse=True)
    # Deduplicate substrings (e.g. avoid both 'chlorine' and 'chlorine gas')
    final_chems = []
    for c in chemicals_found:
        if not any(c != other and c in other for other in chemicals_found):
            final_chems.append(c)

    symptoms_found = [s for s in SYMPTOM_GAZETTEER if s in text_lower]

    # Location: capitalized multi-word phrases (simple heuristic NER for proper nouns)
    locations = re.findall(r"\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+){1,4})\b", raw_text)
    locations = [loc for loc in locations if loc.lower() not in
                 ("caller", "field officer", "citizen complaint", "emergency dispatch", "plant supervisor")]

    return {
        "CHEMICAL": final_chems,
        "LOCATION": list(dict.fromkeys(locations))[:2],
        "SYMPTOM": symptoms_found,
    }


def classify_urgency(raw_text):
    """Lexicon-based urgency / sentiment scoring -> {low, medium, high, critical}."""
    text_lower = raw_text.lower()
    scores = {level: 0 for level in URGENCY_LEXICON}
    for level, phrases in URGENCY_LEXICON.items():
        for phrase in phrases:
            if phrase in text_lower:
                scores[level] += 1

    rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    best_level = "low"
    best_score = -1
    for level, score in scores.items():
        if score > 0 and rank[level] >= rank[best_level]:
            if score > best_score or rank[level] > rank[best_level]:
                best_level = level
                best_score = score
    confidence = min(1.0, 0.4 + 0.2 * best_score)
    return best_level, round(confidence, 2)
    # HF-SWAP-POINT: replace with
    #   from transformers import pipeline
    #   sentiment_pipe = pipeline("sentiment-analysis",
    #       model="distilbert-base-uncased-finetuned-sst-2-english")
    #   result = sentiment_pipe(raw_text)


def tfidf_sentence_scores(sentences, corpus_word_freq, n_docs):
    """Very small TF-IDF-based extractive scoring used for 1-line summarization."""
    scores = []
    for sent in sentences:
        words = re.findall(r"[a-z]+", sent.lower())
        if not words:
            scores.append(0)
            continue
        tf = Counter(words)
        score = sum(
            (tf[w] / len(words)) * math.log((n_docs + 1) / (corpus_word_freq.get(w, 0) + 1))
            for w in tf
        )
        scores.append(score / max(1, len(words)))
    return scores


def summarize(raw_text, corpus_word_freq, n_docs):
    """Extractive summarization: pick highest-scoring sentence (or full text if 1 sentence)."""
    sentences = re.split(r"(?<=[.!?])\s+", raw_text.strip())
    sentences = [s for s in sentences if s]
    if len(sentences) <= 1:
        return raw_text.strip()
    scores = tfidf_sentence_scores(sentences, corpus_word_freq, n_docs)
    best_idx = scores.index(max(scores))
    return sentences[best_idx]
    # HF-SWAP-POINT: replace with
    #   from transformers import pipeline
    #   summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    #   summary = summarizer(raw_text, max_length=30, min_length=8)[0]["summary_text"]


def build_corpus_word_freq(texts):
    freq = Counter()
    for t in texts:
        words = set(re.findall(r"[a-z]+", t.lower()))
        for w in words:
            freq[w] += 1
    return freq


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} incident reports.")

    df["clean_text"] = df["text"].apply(clean_text)
    corpus_word_freq = build_corpus_word_freq(df["clean_text"].tolist())
    n_docs = len(df)

    entities_list, urgency_list, confidence_list, summary_list = [], [], [], []
    for _, row in df.iterrows():
        ents = extract_entities(row["text"])
        urgency, conf = classify_urgency(row["text"])
        summary = summarize(row["text"], corpus_word_freq, n_docs)

        entities_list.append(json.dumps(ents))
        urgency_list.append(urgency)
        confidence_list.append(conf)
        summary_list.append(summary)

    df["entities"] = entities_list
    df["predicted_urgency"] = urgency_list
    df["urgency_confidence"] = confidence_list
    df["summary"] = summary_list

    out_csv = os.path.join(OUT_DIR, "nlp_processed_reports.csv")
    df.to_csv(out_csv, index=False)

    # Agreement with synthetic ground truth (true_severity) — proxy evaluation
    severity_map = {"low": "low", "medium": "medium", "high": "high", "critical": "critical"}
    df["urgency_match"] = df["predicted_urgency"] == df["true_severity"].map(severity_map)
    accuracy = df["urgency_match"].mean()

    print(f"\nUrgency classification accuracy vs. synthetic ground truth: {accuracy:.2%}")
    print("\nSample outputs:")
    for i in range(3):
        print("-" * 80)
        print("TEXT:     ", df.iloc[i]["text"])
        print("ENTITIES: ", df.iloc[i]["entities"])
        print("URGENCY:  ", df.iloc[i]["predicted_urgency"], f"(conf={df.iloc[i]['urgency_confidence']})")
        print("SUMMARY:  ", df.iloc[i]["summary"])

    summary_stats = {
        "n_reports": len(df),
        "urgency_accuracy_vs_ground_truth": accuracy,
        "urgency_distribution": df["predicted_urgency"].value_counts().to_dict(),
    }
    with open(os.path.join(OUT_DIR, "nlp_summary_stats.json"), "w") as f:
        json.dump(summary_stats, f, indent=2)

    print(f"\nAll NLP artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
