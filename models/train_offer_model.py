"""Fit offer risk and acceptance to independent simulated development scenarios."""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import acceptance_assumption, decide, load_model, offer_features, offer_risk
from generate_synthetic_cases import make_case
from evaluate_synthetic import outcome


def scenario(rng, index, family):
    """Create new scenarios without reading the submission testcase file."""
    case = make_case(rng, index)
    history = case["history"]
    last = max((l for l in history if l["status"] == "closed"), key=lambda l: l["disbursed_on"])
    income = case["profile"]["declared_income"]
    request = case["request"]
    late = last["max_days_late"]
    active = any(l["status"] == "active" for l in history)
    written = any(l["status"] == "written_off" for l in history)
    cash = income * request["tenure_months"] * rng.uniform(0.09, 0.36)
    history_capacity = last["amount"] * rng.uniform(1.1, 4.8)
    if family == "cashflow":
        capacity = min(cash, history_capacity * rng.uniform(0.8, 1.5))
    elif family == "history":
        capacity = min(history_capacity, cash * rng.uniform(0.8, 1.5))
    else:
        capacity = min(cash, history_capacity)
    capacity *= math.exp(-min(1.4, late / 100) * rng.uniform(0.25, 1.25))
    capacity *= math.exp(rng.gauss(0, 0.22))
    if active:
        capacity *= rng.uniform(0.65, 1.0)
    if written or rng.random() < 0.025:
        capacity = 0
    requested = request["amount"]
    if rng.random() < 0.75:
        threshold = requested * rng.uniform(0.33, 1.0)
    else:
        threshold = min(requested, last["amount"] * rng.uniform(0.8, 2.8))
    case["truth"] = {
        "repays_up_to": min(requested, max(0, int(capacity))),
        "accepts_from": max(1, min(requested, int(threshold))),
    }
    return case


def public(case):
    return {k: case[k] for k in ("case_id", "profile", "history", "request")}


def dataset(seed, count, home_model):
    rng = random.Random(seed)
    cases, risk_x, risk_y, accept_x, accept_y = [], [], [], [], []
    for i in range(count):
        family = rng.choice(["cashflow", "history", "mixed"])
        case = scenario(rng, i + 1, family)
        cases.append(public(case) | {"truth": case["truth"]})
        requested = case["request"]["amount"]
        # Randomized offers provide coverage across sizes, including full requests.
        fractions = [rng.uniform(0.12, 1), rng.uniform(0.12, 1), rng.uniform(0.12, 1), 1.0]
        for fraction in fractions:
            amount = max(1, int(requested * fraction))
            accepted = amount >= case["truth"]["accepts_from"]
            accept_x.append([amount / requested])
            accept_y.append(int(accepted))
            if accepted:
                risk_x.append(offer_features(case, home_model, amount))
                risk_y.append(int(amount > case["truth"]["repays_up_to"]))
    return (cases, np.asarray(risk_x), np.asarray(risk_y),
            np.asarray(accept_x), np.asarray(accept_y))


def fit_logistic(x, y, positive=()):
    """Regularized logistic fit with optional nonnegative feature coefficients."""
    n, width = x.shape

    def objective(params):
        weights, intercept = params[:-1], params[-1]
        raw = np.einsum("ij,j->i", x, weights) + intercept
        loss = np.logaddexp(0, raw).sum() - np.dot(y, raw) + 0.5 * np.dot(weights, weights)
        error = expit(raw) - y
        gradient = np.concatenate((np.einsum("ij,i->j", x, error) + weights, [error.sum()]))
        return loss, gradient

    bounds = [(0, None) if i in positive else (None, None) for i in range(width)] + [(None, None)]
    result = minimize(objective, np.zeros(width + 1), jac=True, bounds=bounds,
                      method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:-1], float(result.x[-1])


def predict(x, weights, intercept):
    return np.einsum("ij,j->i", x, weights) + intercept


def summary(y, probabilities):
    return {
        "n": int(len(y)), "observed": float(y.mean()), "predicted": float(probabilities.mean()),
        "brier": float(np.mean((probabilities - y) ** 2)),
    }


def calibration_bins(y, probabilities):
    bins = []
    for lower, upper in zip((0, 0.04, 0.08, 0.15, 0.30), (0.04, 0.08, 0.15, 0.30, 1.01)):
        mask = (probabilities >= lower) & (probabilities < upper)
        if mask.any():
            bins.append({"range": [lower, min(1, upper)], **summary(y[mask], probabilities[mask])})
    return bins


def compare_policies(cases, home):
    """Compare frozen policies on a separate simulated validation sample."""
    configurations = [
        ("ladder", "ladder", False), ("legacy_risk", "risk", False),
        ("legacy_value", "value", False), ("new_risk", "risk", True),
        ("new_value", "value", True),
    ]
    results = {}
    for label, policy, use_simulation in configurations:
        profit, counts = 0.0, Counter()
        accepted_risk, accepted_labels, predicted_acceptance, accepted = [], [], [], []
        for case in cases:
            offer = decide(public(case), policy, home, use_simulation=use_simulation)
            amount = offer["offer_amount"]
            state, value = outcome(amount, case["truth"])
            counts[state] += 1
            profit += value
            if amount > 0:
                predicted_acceptance.append(acceptance_assumption(
                    amount, case["request"]["amount"], use_simulation
                ))
                accepted.append(int(state in ("repaid", "defaulted")))
            if state in ("repaid", "defaulted"):
                accepted_risk.append(offer_risk(public(case), home, amount,
                                                offer["offer_tenure_months"], use_simulation))
                accepted_labels.append(int(state == "defaulted"))
        results[label] = {"profit": round(profit, 2), "counts": dict(counts)}
        if accepted_labels:
            results[label]["selected_offer_risk"] = summary(
                np.array(accepted_labels), np.array(accepted_risk)
            )
        if accepted:
            results[label]["selected_offer_acceptance"] = summary(
                np.array(accepted), np.array(predicted_acceptance)
            )
    ladder = results["ladder"]["profit"]
    oracle = sum(outcome(c["truth"]["repays_up_to"], c["truth"])[1]
                 if c["truth"]["repays_up_to"] >= c["truth"]["accepts_from"] else 0 for c in cases)
    for result in results.values():
        result["score"] = round(100 * min(1, max(0, (result["profit"] - ladder) / (oracle - ladder))), 2) \
            if oracle > ladder else 0
    return {"cases": len(cases), "oracle_profit": round(oracle, 2), "policies": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-count", type=int, default=12000)
    parser.add_argument("--calibration-count", type=int, default=3000)
    parser.add_argument("--validation-count", type=int, default=3000)
    args = parser.parse_args()
    home = load_model()
    _, x, y, ax, ay = dataset(74103, args.train_count, home)
    _, cx, cy, cax, cay = dataset(85214, args.calibration_count, home)
    validation_cases, vx, vy, vax, vay = dataset(96325, args.validation_count, home)
    # The first five features increase with the offer amount for a fixed request.
    weights, intercept = fit_logistic(x, y, positive=range(5))
    calibration_w, calibration_b = fit_logistic(
        predict(cx, weights, intercept).reshape(-1, 1), cy, positive=(0,)
    )
    accept_w, accept_b = fit_logistic(ax, ay, positive=(0,))
    model = {
        "risk_coefficients": weights.tolist(), "risk_intercept": intercept,
        "calibration_slope": float(calibration_w[0]), "calibration_intercept": calibration_b,
        "acceptance_slope": float(accept_w[0]), "acceptance_intercept": accept_b,
        "risk_buffer": 0.005,
        "target": "P(offer exceeds simulated repayment capacity | borrower accepts)",
        "seeds": [74103, 85214, 96325],
        "scenario_counts": [args.train_count, args.calibration_count, args.validation_count],
        "home_credit_model": home,
    }
    risk_p = expit(calibration_b + calibration_w[0] * predict(vx, weights, intercept))
    accept_p = expit(accept_b + np.einsum("ij,j->i", vax, accept_w))
    metrics = {
        "risk_conditional_on_acceptance": summary(vy, risk_p),
        "risk_calibration_bins": calibration_bins(vy, risk_p),
        "acceptance": summary(vay, accept_p),
        "note": "Independent synthetic validation. Buffer and policy selection are assumptions.",
    }
    (ROOT / "models" / "offer_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    metrics["policy_comparison"] = compare_policies(validation_cases[:1000], home)
    (ROOT / "report" / "offer_model_validation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
