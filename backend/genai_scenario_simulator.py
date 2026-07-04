"""
06_GenAI/genai_scenario_simulator.py
---------------------------------------
Generative AI module: simulates realistic "what-if" chemical spill scenarios
for training responders and stress-testing the response system, plus a
template-based generative narrative engine that produces human-readable
disaster briefings from structured scenario parameters.

Two capabilities:
  1. Procedural/generative simulation of spill dispersion over a grid
     (Gaussian plume-inspired model) given chemical, wind, and source.
  2. Natural-language scenario narrative generator (a lightweight
     generative text system using structured templates + controlled
     randomness - the same approach LLM prompt-engineering would use,
     demonstrated here without requiring an external LLM API call).

Run:
    python genai_scenario_simulator.py
"""
import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "genai")
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(7)
np.random.seed(7)

CHEMICALS = {
    "Chlorine": {"decay": 0.08, "danger_ppm": 1.0, "color": "yellow"},
    "Ammonia": {"decay": 0.05, "danger_ppm": 25.0, "color": "purple"},
    "Benzene": {"decay": 0.03, "danger_ppm": 0.5, "color": "orange"},
    "Sulfur Dioxide": {"decay": 0.06, "danger_ppm": 2.0, "color": "brown"},
}


def simulate_plume(chemical, source_strength, wind_speed, wind_dir_deg, grid_size=100, cell_m=20):
    """Simplified 2D Gaussian-plume-inspired dispersion model.
    Concentration at (x,y) decreases with distance, modulated by wind direction
    (downwind elongation) and chemical-specific decay rate."""
    props = CHEMICALS[chemical]
    grid = np.zeros((grid_size, grid_size))
    cx, cy = grid_size // 2, grid_size // 2
    wind_rad = np.radians(wind_dir_deg)
    wx, wy = np.cos(wind_rad), np.sin(wind_rad)

    for i in range(grid_size):
        for j in range(grid_size):
            dx, dy = (i - cx), (j - cy)
            dist = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
            downwind = (dx * wx + dy * wy) / dist  # -1 (upwind) to 1 (downwind)
            # Effective spread favors downwind direction, dampened crosswind
            spread_factor = max(0.15, 1 + downwind * min(1.5, wind_speed / 15))
            decay = props["decay"] * (1 / spread_factor)
            conc = source_strength * np.exp(-decay * dist)
            grid[i, j] = conc
    return grid, props["danger_ppm"]


def plot_plume(grid, danger_ppm, chemical, scenario_id):
    plt.figure(figsize=(7, 6))
    im = plt.imshow(grid, cmap="hot", origin="lower")
    plt.colorbar(im, label="Concentration (ppm)")
    contour = plt.contour(grid, levels=[danger_ppm], colors="cyan", linewidths=2)
    plt.clabel(contour, fmt={danger_ppm: "Hazard Boundary"})
    plt.title(f"Simulated {chemical} Dispersion - Scenario {scenario_id}")
    plt.xlabel("Grid X (20m cells)")
    plt.ylabel("Grid Y (20m cells)")
    path = os.path.join(OUT_DIR, f"plume_scenario_{scenario_id}.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


NARRATIVE_TEMPLATES = [
    "At {time}, a {severity_word} {chemical} release occurred at {location} due to {cause}. "
    "Wind conditions ({wind_speed} km/h from {wind_dir}\u00b0) are {wind_effect_phrase}. "
    "The estimated hazard zone extends approximately {radius}m from the source, "
    "placing an estimated {affected_pop} residents at risk. {recommendation}",

    "Scenario Briefing: A {chemical} leak was detected near {location} ({time}). Root cause: {cause}. "
    "Given current wind speed of {wind_speed} km/h, dispersion is expected to be {wind_effect_phrase}. "
    "Hazard radius estimate: {radius}m, potentially affecting {affected_pop} people. {recommendation}",
]

CAUSES = ["a ruptured storage tank", "a transport truck collision", "a pipeline valve failure",
          "an industrial process malfunction", "improper chemical storage and overheating"]


def wind_effect_phrase(wind_speed):
    if wind_speed < 5:
        return "poor, causing the gas to linger and concentrate near the source"
    elif wind_speed < 15:
        return "moderate, allowing gradual but directional dispersion downwind"
    else:
        return "strong, rapidly diluting the gas but extending the affected corridor further downwind"


def generate_scenario(scenario_id):
    chemical = random.choice(list(CHEMICALS.keys()))
    wind_speed = round(np.random.gamma(2, 4), 1)
    wind_dir = round(np.random.uniform(0, 360), 0)
    source_strength = round(np.random.uniform(2, 60), 1)
    location = random.choice([
        "Riverside Industrial Park", "Harborview Port Terminal", "Maple Street Residential Block",
        "Downtown Commercial Plaza", "North Chemical Storage Facility"
    ])
    cause = random.choice(CAUSES)
    affected_pop = int(np.random.uniform(50, 5000))

    grid, danger_ppm = simulate_plume(chemical, source_strength, wind_speed, wind_dir)
    hazard_cells = (grid >= danger_ppm).sum()
    radius_m = int(np.sqrt(hazard_cells / np.pi) * 20)  # approx radius from hazard area
    severity_word = "minor" if radius_m < 100 else "moderate" if radius_m < 300 else "severe" if radius_m < 600 else "catastrophic"

    recommendation = {
        "minor": "Recommend monitoring and localized caution signage.",
        "moderate": "Recommend partial evacuation of the immediate block and hazmat dispatch.",
        "severe": "Recommend full evacuation of the hazard zone, hazmat and medical dispatch, road closures.",
        "catastrophic": "Recommend city-wide disaster declaration, mass evacuation, multi-agency mobilization.",
    }[severity_word]

    template = random.choice(NARRATIVE_TEMPLATES)
    narrative = template.format(
        time="06:45 local time", severity_word=severity_word, chemical=chemical, location=location,
        cause=cause, wind_speed=wind_speed, wind_dir=int(wind_dir),
        wind_effect_phrase=wind_effect_phrase(wind_speed), radius=radius_m,
        affected_pop=affected_pop, recommendation=recommendation
    )

    plot_path = plot_plume(grid, danger_ppm, chemical, scenario_id)

    return {
        "scenario_id": scenario_id,
        "chemical": chemical,
        "location": location,
        "cause": cause,
        "wind_speed_kmh": wind_speed,
        "wind_direction_deg": wind_dir,
        "estimated_hazard_radius_m": radius_m,
        "severity": severity_word,
        "affected_population_estimate": affected_pop,
        "narrative": narrative,
        "plume_plot": plot_path,
    }


def main(n_scenarios=5):
    scenarios = [generate_scenario(i + 1) for i in range(n_scenarios)]
    with open(os.path.join(OUT_DIR, "synthetic_scenarios.json"), "w") as f:
        json.dump(scenarios, f, indent=2)

    print(f"Generated {n_scenarios} synthetic disaster scenarios.\n")
    for s in scenarios:
        print("=" * 90)
        print(f"Scenario {s['scenario_id']} | {s['chemical']} | Severity: {s['severity'].upper()}")
        print(s["narrative"])
        print(f"Plume visualization: {s['plume_plot']}")

    print(f"\nAll GenAI artifacts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
