#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import json
import numpy as np
import pandas as pd
from scipy.stats import exponnorm, norm
from tabulate import tabulate

from models import Athlete
from events import EVENTS
from simulation import build_model
from fetcher import get_athlete_times
from output import show_distributions_with_markers

ROOT = Path(__file__).parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EVENT = EVENTS["men_50_free"]
ENHANCED_GAMES_DATE = "2026-05-24"
ENHANCED_GAMES_WR = 20.88  # current WR at the time of the Enhanced Games final
N_SAMPLES = 200_000
RESULTS_DIR = ROOT / "results" / "enhanced_games"

SWIMMERS = [
    {"athlete_id": "1019694", "name": "GKOLOMEEV Kristian", "country": "Greece", "eg_time": 20.81},
    {"athlete_id": "1000849", "name": "PROUD Benjamin", "country": "Great Britain", "eg_time": 20.98},
    {"athlete_id": "1007282", "name": "GOVOROV Andrii", "country": "Ukraine", "eg_time": 21.79},
    {"athlete_id": "1005527", "name": "MAGNUSSEN James", "country": "Australia", "eg_time": 22.35},
]


def fetch_clean_history(swimmer: dict) -> Athlete:
    """Fetch pre-Enhanced-Games LCM 50m free history for one swimmer."""
    athlete = Athlete(id=swimmer["athlete_id"], name=swimmer["name"])
    get_athlete_times(athlete, before_date=ENHANCED_GAMES_DATE, discipline_name=EVENT.discipline_name)
    return athlete


def compute_empirical_probability(model, t: float, n_samples: int = N_SAMPLES, rng=None):
    """Monte Carlo estimate of P(clean ex-Gaussian sample <= t).

    Returns (p_empirical_or_None, is_floor, n_samples). p_empirical is None
    (floored) if zero of n_samples draws were ever as fast as t.
    """
    if rng is None:
        rng = np.random.default_rng()

    if model.tau > 0:
        sigma_n = float(np.sqrt(max(model.sigma**2 - model.tau**2, 0.0))) or 1e-6
        samples = rng.normal(model.mu - model.tau, sigma_n, n_samples) + rng.exponential(model.tau, n_samples)
    else:
        samples = rng.normal(model.mu, model.sigma, n_samples)

    count = int(np.count_nonzero(samples <= t))
    if count == 0:
        return None, True, n_samples
    return count / n_samples, False, n_samples


def compute_parametric_probability(model, t: float) -> float:
    """Analytic ex-Gaussian CDF, using the same exponnorm reparameterization as src/output.py."""
    sigma_n = float(np.sqrt(max(model.sigma**2 - model.tau**2, 1e-9)))
    K = model.tau / sigma_n if model.tau > 0 else 1e-6
    return float(exponnorm.cdf(t, K=K, loc=model.mu - model.tau, scale=sigma_n))


def analyze_swimmer(swimmer: dict, rng) -> dict:
    athlete = fetch_clean_history(swimmer)
    model = build_model(athlete, EVENT)
    t = swimmer["eg_time"]

    z_score = (model.mu - t) / model.sigma
    pct_vs_mu = (model.mu - t) / model.mu * 100
    pct_vs_pb = (model.pb - t) / model.pb * 100

    p_empirical, is_floor, n_samples = compute_empirical_probability(model, t, rng=rng)
    p_parametric = compute_parametric_probability(model, t)
    p_best = p_parametric if is_floor else p_empirical
    p_best = min(max(p_best, 1e-300), 1 - 1e-16)  # keep norm.ppf finite
    sigma_equivalent = float(-norm.ppf(p_best))

    return {
        "athlete_id": swimmer["athlete_id"],
        "name": swimmer["name"],
        "country": swimmer["country"],
        "eg_time": t,
        "n_history_results": len(athlete.results),
        "model": {"mu": model.mu, "sigma": model.sigma, "tau": model.tau, "pb": model.pb},
        "stats": {
            "z_score": z_score,
            "pct_vs_mu": pct_vs_mu,
            "pct_vs_pb": pct_vs_pb,
            "p_empirical": p_empirical,
            "p_empirical_is_floor": is_floor,
            "n_samples": n_samples,
            "p_parametric": p_parametric,
            "sigma_equivalent": sigma_equivalent,
        },
        "_model_obj": model,
    }


def print_report(records: list[dict]) -> None:
    rows = []
    for r in records:
        s = r["stats"]
        p_display = f"< {1 / s['n_samples']:.1e}" if s["p_empirical_is_floor"] else f"{s['p_empirical']:.2e}"
        rows.append([
            r["name"], r["country"],
            f"{r['model']['pb']:.2f}s", f"{r['model']['mu']:.3f}s",
            f"{r['eg_time']:.2f}s",
            f"{s['pct_vs_mu']:+.2f}%", f"{s['pct_vs_pb']:+.2f}%",
            f"{s['z_score']:.2f}", p_display, f"{s['sigma_equivalent']:.2f}σ",
        ])

    print(f"\n=== Enhanced Games Outlier Analysis — {EVENT.name} (final: {ENHANCED_GAMES_DATE}) ===")
    print(f"World record at time of final: {ENHANCED_GAMES_WR:.2f}s\n")
    print(tabulate(
        rows,
        headers=["Swimmer", "Country", "PB", "Clean Proj. μ", "EG Time",
                  "% vs μ", "% vs PB", "z (Gaussian approx.)", "P(clean this fast)", "Sigma-Equivalent"],
        tablefmt="rounded_outline",
    ))

    avg_sigma_equiv = float(np.mean([r["stats"]["sigma_equivalent"] for r in records]))
    avg_pct_vs_pb = float(np.mean([r["stats"]["pct_vs_pb"] for r in records]))
    print(f"\nAverage sigma-equivalent rarity across all 4 swimmers: {avg_sigma_equiv:.2f}σ")
    print(f"Average % improvement vs. pre-Enhanced-Games personal best: {avg_pct_vs_pb:+.2f}%")
    print(
        "\nNote: 'z (Gaussian approx.)' treats the fitted ex-Gaussian as Normal(μ, σ) and is a rough,\n"
        "commonly-misleading simplification since the true distribution is right-skewed. 'Sigma-Equivalent'\n"
        "instead converts the empirical/parametric tail probability into a distribution-agnostic N-sigma\n"
        "figure and is the more defensible headline number for comparing rarity across swimmers."
    )


def save_outputs(records: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    json_swimmers = []
    for r in records:
        m, s = r["model"], r["stats"]
        csv_rows.append({
            "athlete_id": r["athlete_id"], "name": r["name"], "country": r["country"],
            "eg_time": r["eg_time"], "mu": m["mu"], "sigma": m["sigma"], "tau": m["tau"], "pb": m["pb"],
            "n_history_results": r["n_history_results"],
            "z_score": s["z_score"], "pct_vs_mu": s["pct_vs_mu"], "pct_vs_pb": s["pct_vs_pb"],
            "p_empirical": "" if s["p_empirical_is_floor"] else s["p_empirical"],
            "p_empirical_is_floor": s["p_empirical_is_floor"], "n_samples": s["n_samples"],
            "p_parametric": s["p_parametric"], "sigma_equivalent": s["sigma_equivalent"],
        })
        json_swimmers.append({
            "athlete_id": r["athlete_id"], "name": r["name"], "country": r["country"],
            "eg_time": r["eg_time"], "n_history_results": r["n_history_results"],
            "model": m, "stats": s,
        })

    csv_path = RESULTS_DIR / "men_50_free_outlier_analysis.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"\nCSV saved to {csv_path}")

    json_path = RESULTS_DIR / "men_50_free_outlier_analysis.json"
    with open(json_path, "w") as f:
        json.dump({
            "event": EVENT.name,
            "enhanced_games_date": ENHANCED_GAMES_DATE,
            "world_record_current": ENHANCED_GAMES_WR,
            "n_samples": N_SAMPLES,
            "swimmers": json_swimmers,
        }, f, indent=2)
    print(f"JSON saved to {json_path}")


def main() -> None:
    rng = np.random.default_rng()
    records = []
    for swimmer in SWIMMERS:
        print(f"Fetching clean history for {swimmer['name']}...")
        record = analyze_swimmer(swimmer, rng)
        print(f"  {record['n_history_results']} pre-Enhanced-Games LCM 50m free results found")
        records.append(record)

    print_report(records)
    save_outputs(records)

    markers = {r["name"]: r["eg_time"] for r in records}
    models = [r["_model_obj"] for r in records]
    show_distributions_with_markers(models, markers, event_name=EVENT.name, output_dir=str(RESULTS_DIR))


if __name__ == "__main__":
    main()
