"""Compare frozen offer objectives on independent simulated scenarios."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import acceptance_assumption, candidates, decide, load_model, offer_risk
from train_offer_model import public, scenario
from evaluate_synthetic import outcome


def compare(seed, count):
    rng = random.Random(seed)
    model = load_model()
    limits = (0.04, 0.05, 0.06, 0.07, 0.08)
    names = ["current", "dense_risk_0.06"] + [f"value_risk_{limit:.2f}" for limit in limits]
    totals = {name: {"profit": 0.0, "principal": 0, "default_principal": 0,
                     "counts": Counter()} for name in names}
    for i in range(count):
        case = scenario(rng, i + 1, rng.choice(("cashflow", "history", "mixed")))
        borrower = public(case)
        requested = borrower["request"]["amount"]
        current = decide(borrower, "risk", model)["offer_amount"]
        offers = {"current": current}
        choices, risk_choices = [], []
        if not any(l["status"] == "written_off" for l in borrower["history"]):
            for amount, tenure in candidates(borrower, dense=True):
                risk = offer_risk(borrower, model, amount, tenure)
                if risk <= 0.06:
                    risk_choices.append(amount)
                value = acceptance_assumption(amount, requested) * amount * (0.05 * (1 - risk) - 0.50 * risk)
                if value > 0:
                    choices.append((value, amount, -abs(borrower["request"]["tenure_months"] - tenure), risk))
        offers["dense_risk_0.06"] = max(risk_choices, default=0)
        for limit in limits:
            eligible = [c for c in choices if c[3] <= limit]
            offers[f"value_risk_{limit:.2f}"] = max(eligible)[1] if eligible else 0
        for name, amount in offers.items():
            state, profit = outcome(amount, case["truth"])
            t = totals[name]
            t["profit"] += profit
            t["counts"][state] += 1
            if state in ("repaid", "defaulted"):
                t["principal"] += amount
            if state == "defaulted":
                t["default_principal"] += amount
    for t in totals.values():
        t["profit"] = round(t["profit"], 2)
        t["loss_rate"] = round(0.5 * t["default_principal"] / max(1, t["principal"]), 5)
    return {"seed": seed, "cases": count, "policies": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=197431)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(compare(args.seed, args.count), indent=2))
