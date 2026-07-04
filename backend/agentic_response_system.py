"""
07_AgenticAI/agentic_response_system.py
------------------------------------------
Autonomous Agentic AI system that coordinates the smart-city chemical-spill
response: perceives signals from ML/DL (sensor predictions), NLP (incident
reports), and SLM (Q&A/summaries), reasons about risk, decides on actions,
executes them in a simulated city environment, and logs every decision with
full rationale (explainability/audit trail).

Architecture (Perceive -> Reason -> Decide -> Act -> Learn loop):

    Perception  -> aggregates multi-modal signals (sensor ML score, NLP urgency,
                   GenAI scenario hazard radius) into a unified incident state.
    Reasoning    -> rule-based + weighted risk-scoring engine (transparent,
                   auditable - appropriate for safety-critical disaster response).
    Decision     -> maps risk score + chemical/zone context to a concrete
                   action plan (dispatch units, evacuation radius, alert level).
    Execution    -> simulated environment: updates unit availability, evacuation
                   zones, and timeline in an in-memory "Smart City" simulation.
    Logging      -> every decision is recorded with inputs, score, and rationale
                   for human audit and continuous improvement.

Run:
    python agentic_response_system.py
"""
import os
import json
import random
import uuid
from datetime import datetime, timedelta

import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "agentic")
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(11)


# ---------------------------------------------------------------------------
# Simulated City Environment
# ---------------------------------------------------------------------------
class CityEnvironment:
    """Minimal simulated environment holding dispatch unit state."""
    def __init__(self):
        self.units = {
            "HAZMAT-1": {"type": "HAZMAT", "status": "AVAILABLE", "location": "Station A"},
            "HAZMAT-2": {"type": "HAZMAT", "status": "AVAILABLE", "location": "Station B"},
            "MEDICAL-1": {"type": "MEDICAL", "status": "AVAILABLE", "location": "Hospital North"},
            "MEDICAL-2": {"type": "MEDICAL", "status": "AVAILABLE", "location": "Hospital South"},
            "FIRE-1": {"type": "FIRE", "status": "AVAILABLE", "location": "Station C"},
            "POLICE-1": {"type": "POLICE", "status": "AVAILABLE", "location": "Precinct 4"},
            "POLICE-2": {"type": "POLICE", "status": "AVAILABLE", "location": "Precinct 7"},
        }
        self.active_alerts = []
        self.clock = datetime(2026, 6, 30, 8, 0, 0)

    def dispatch(self, unit_type, incident_id):
        for uid, u in self.units.items():
            if u["type"] == unit_type and u["status"] == "AVAILABLE":
                u["status"] = "EN_ROUTE"
                u["current_incident"] = incident_id
                return uid
        return None  # no unit available

    def broadcast_alert(self, message, level):
        self.active_alerts.append({"time": self.clock.isoformat(), "level": level, "message": message})

    def tick(self, minutes=5):
        self.clock += timedelta(minutes=minutes)


# ---------------------------------------------------------------------------
# Agentic Orchestrator
# ---------------------------------------------------------------------------
class DisasterResponseAgent:
    """
    Autonomous agent implementing a Perceive -> Reason -> Decide -> Act loop.
    Risk scoring is intentionally rule-based/transparent (weighted sum) rather
    than a black-box model, since safety-critical emergency-response decisions
    require explainability and auditability.
    """

    SEVERITY_WEIGHT = {"low": 0.2, "medium": 0.5, "high": 0.75, "critical": 1.0}
    CHEMICAL_RISK_FACTOR = {
        "Chlorine": 0.9, "Ammonia": 0.7, "Benzene": 0.85, "Sulfur Dioxide": 0.6,
        "chlorine gas": 0.9, "ammonia": 0.7, "benzene": 0.85, "sulfur dioxide": 0.6,
        "unknown chemical": 0.65, "an unknown chemical": 0.65,
    }

    def __init__(self, environment: CityEnvironment):
        self.env = environment
        self.decision_log = []

    # ---- Perception ----
    def perceive(self, ml_prediction, nlp_signal, genai_scenario=None):
        """Fuse multi-source signals into a unified incident perception state."""
        chem = ml_prediction.get("chemical_type") or (nlp_signal.get("entities", {}).get("CHEMICAL") or ["unknown"])[0]
        state = {
            "incident_id": str(uuid.uuid4())[:8],
            "chemical": chem,
            "ml_severity": ml_prediction.get("severity_level", 0),
            "ml_spill_confidence": ml_prediction.get("confidence", 0.5),
            "nlp_urgency": nlp_signal.get("predicted_urgency", "low"),
            "nlp_confidence": nlp_signal.get("urgency_confidence", 0.5),
            "population_density": ml_prediction.get("population_density", 1000),
            "wind_speed_kmh": ml_prediction.get("wind_speed_kmh", 10),
            "zone": ml_prediction.get("zone", "Unknown"),
            "hazard_radius_m": (genai_scenario or {}).get("estimated_hazard_radius_m", 300),
        }
        return state

    # ---- Reasoning (transparent weighted risk score 0-1) ----
    def reason(self, state):
        ml_component = min(1.0, state["ml_severity"] / 4.0) * state["ml_spill_confidence"]
        nlp_component = self.SEVERITY_WEIGHT.get(state["nlp_urgency"], 0.3) * state["nlp_confidence"]
        chem_factor = self.CHEMICAL_RISK_FACTOR.get(state["chemical"], 0.6)
        wind_penalty = 0.15 if state["wind_speed_kmh"] < 5 else 0.0  # poor dispersion = worse
        pop_factor = min(1.0, state["population_density"] / 9000) * 0.2

        risk_score = (
            0.40 * ml_component +
            0.30 * nlp_component +
            0.15 * chem_factor +
            wind_penalty +
            pop_factor
        )
        risk_score = round(min(1.0, risk_score), 3)

        rationale = (
            f"ML signal contributed {ml_component:.2f} (severity={state['ml_severity']}, "
            f"conf={state['ml_spill_confidence']:.2f}); NLP signal contributed {nlp_component:.2f} "
            f"(urgency={state['nlp_urgency']}, conf={state['nlp_confidence']:.2f}); "
            f"chemical risk factor={chem_factor:.2f} ({state['chemical']}); "
            f"wind penalty={wind_penalty:.2f} (wind={state['wind_speed_kmh']}km/h); "
            f"population factor={pop_factor:.2f} (density={state['population_density']:.0f}/km2)."
        )
        return risk_score, rationale

    # ---- Decision policy ----
    def decide(self, risk_score, state):
        if risk_score >= 0.75:
            level = "CRITICAL"
            units_needed = ["HAZMAT", "MEDICAL", "FIRE", "POLICE"]
            evac_radius = max(600, state["hazard_radius_m"])
            alert = True
        elif risk_score >= 0.5:
            level = "HIGH"
            units_needed = ["HAZMAT", "MEDICAL", "POLICE"]
            evac_radius = max(400, int(state["hazard_radius_m"] * 0.75))
            alert = True
        elif risk_score >= 0.3:
            level = "MEDIUM"
            units_needed = ["HAZMAT"]
            evac_radius = max(150, int(state["hazard_radius_m"] * 0.4))
            alert = False
        else:
            level = "LOW"
            units_needed = []
            evac_radius = 0
            alert = False

        return {
            "alert_level": level,
            "units_needed": units_needed,
            "evacuation_radius_m": evac_radius,
            "public_alert": alert,
        }

    # ---- Execution in simulated environment ----
    def act(self, state, decision):
        dispatched = []
        for unit_type in decision["units_needed"]:
            uid = self.env.dispatch(unit_type, state["incident_id"])
            dispatched.append(uid if uid else f"NO_{unit_type}_AVAILABLE")

        if decision["public_alert"]:
            msg = (f"EVACUATE within {decision['evacuation_radius_m']}m of incident "
                   f"{state['incident_id']} in zone {state['zone']} - {state['chemical']} hazard, "
                   f"alert level {decision['alert_level']}.")
            self.env.broadcast_alert(msg, decision["alert_level"])

        self.env.tick()
        return dispatched

    # ---- Full loop ----
    def handle_incident(self, ml_prediction, nlp_signal, genai_scenario=None):
        state = self.perceive(ml_prediction, nlp_signal, genai_scenario)
        risk_score, rationale = self.reason(state)
        decision = self.decide(risk_score, state)
        dispatched_units = self.act(state, decision)

        log_entry = {
            "timestamp": self.env.clock.isoformat(),
            "incident_id": state["incident_id"],
            "chemical": state["chemical"],
            "zone": state["zone"],
            "risk_score": risk_score,
            "rationale": rationale,
            "decision": decision,
            "dispatched_units": dispatched_units,
        }
        self.decision_log.append(log_entry)
        return log_entry


# ---------------------------------------------------------------------------
# Demo driver: replay incidents through the agent
# ---------------------------------------------------------------------------
def build_demo_incidents(n=8):
    """Constructs n synthetic fused (ML + NLP) incident inputs for the agent demo."""
    zones = ["Industrial", "Residential", "Commercial", "Port"]
    chemicals = ["Chlorine", "Ammonia", "Benzene", "Sulfur Dioxide"]
    urgencies = ["low", "medium", "high", "critical"]
    incidents = []
    for i in range(n):
        chem = random.choice(chemicals)
        ml_pred = {
            "chemical_type": chem,
            "severity_level": random.randint(0, 4),
            "confidence": round(random.uniform(0.6, 0.99), 2),
            "population_density": round(random.uniform(200, 9000), 0),
            "wind_speed_kmh": round(random.uniform(0.5, 30), 1),
            "zone": random.choice(zones),
        }
        nlp_sig = {
            "entities": {"CHEMICAL": [chem.lower()]},
            "predicted_urgency": random.choice(urgencies),
            "urgency_confidence": round(random.uniform(0.5, 0.95), 2),
        }
        genai_scenario = {"estimated_hazard_radius_m": random.randint(50, 1000)}
        incidents.append((ml_pred, nlp_sig, genai_scenario))
    return incidents


def main():
    env = CityEnvironment()
    agent = DisasterResponseAgent(env)

    incidents = build_demo_incidents(8)
    print("Running Agentic AI Disaster Response Simulation...\n")
    for ml_pred, nlp_sig, genai_scenario in incidents:
        entry = agent.handle_incident(ml_pred, nlp_sig, genai_scenario)
        print("=" * 90)
        print(f"Incident {entry['incident_id']} | Zone: {entry['zone']} | Chemical: {entry['chemical']}")
        print(f"Risk Score: {entry['risk_score']} -> Alert Level: {entry['decision']['alert_level']}")
        print(f"Rationale: {entry['rationale']}")
        print(f"Decision: {entry['decision']}")
        print(f"Dispatched Units: {entry['dispatched_units']}")

    # Save decision log
    with open(os.path.join(OUT_DIR, "agent_decision_log.json"), "w") as f:
        json.dump(agent.decision_log, f, indent=2)

    # Save environment final state
    with open(os.path.join(OUT_DIR, "final_environment_state.json"), "w") as f:
        json.dump({"units": env.units, "active_alerts": env.active_alerts}, f, indent=2)

    # Summary stats
    df = pd.DataFrame(agent.decision_log)
    level_counts = df["decision"].apply(lambda d: d["alert_level"]).value_counts().to_dict()
    summary = {
        "total_incidents_handled": len(agent.decision_log),
        "alert_level_distribution": level_counts,
        "units_remaining_available": sum(1 for u in env.units.values() if u["status"] == "AVAILABLE"),
        "active_public_alerts": len(env.active_alerts),
    }
    with open(os.path.join(OUT_DIR, "simulation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 90)
    print("SIMULATION SUMMARY:", json.dumps(summary, indent=2))
    print(f"\nAll Agentic AI artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
