"""Generate reproducible PS-03 cases and separate, synthetic audit groups."""

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261227
AS_OF = date(2026, 12, 1)
COUNT = 100


def rounded_amount(value):
    return max(100, int(round(value / 100)) * 100)


def make_case(rng, index):
    group = rng.choices(
        ["steady", "occasional", "strained", "severe"], weights=[35, 30, 25, 10]
    )[0]
    late_ranges = {
        "steady": (0, 2), "occasional": (0, 20),
        "strained": (10, 60), "severe": (45, 120),
    }
    last_amount = rounded_amount(rng.uniform(2500, 18000))
    count = rng.choices([1, 2, 3], weights=[50, 35, 15])[0]
    end = AS_OF - timedelta(days=rng.randint(8, 85))
    history = []
    amount = last_amount
    for _ in range(count):
        tenure = rng.randint(2, 6)
        late = rng.randint(*late_ranges[group])
        start = end - timedelta(days=tenure * 30 + late)
        history.append({
            "amount": amount, "tenure_months": tenure,
            "disbursed_on": start.isoformat(), "closed_on": end.isoformat(),
            "max_days_late": late, "status": "closed",
        })
        end = start - timedelta(days=rng.randint(10, 70))
        amount = rounded_amount(amount / rng.uniform(1.0, 1.8))
    history.reverse()
    if group == "severe" and rng.random() < 0.35:
        start = AS_OF - timedelta(days=rng.randint(50, 100))
        history.append({
            "amount": rounded_amount(last_amount * rng.uniform(0.3, 0.7)),
            "tenure_months": 3, "disbursed_on": start.isoformat(),
            "closed_on": None, "max_days_late": rng.randint(60, 100), "status": "written_off",
        })
    elif group in ("strained", "occasional") and rng.random() < 0.16:
        start = AS_OF - timedelta(days=rng.randint(5, 30))
        history.append({
            "amount": rounded_amount(last_amount * rng.uniform(0.3, 0.8)),
            "tenure_months": 3, "disbursed_on": start.isoformat(),
            "closed_on": None, "max_days_late": rng.randint(0, 15), "status": "active",
        })
    income = rounded_amount(last_amount * rng.uniform(1.5, 6.5))
    requested = rounded_amount(last_amount * rng.uniform(0.8, 4.0))
    tenure = rng.choice([3, 4, 6, 9, 12])
    quality = {"steady": 1.0, "occasional": 0.82, "strained": 0.58, "severe": 0.34}[group]
    capacity = min(income * tenure * rng.uniform(0.10, 0.32),
                   last_amount * rng.uniform(1.2, 4.0)) * quality
    if any(loan["status"] == "written_off" for loan in history) or rng.random() < 0.04:
        capacity = 0
    repay = min(requested, rounded_amount(capacity)) if capacity > 0 else 0
    accepts = min(requested, rounded_amount(requested * rng.uniform(0.38, 1.0)))
    first_date = date.fromisoformat(history[0]["disbursed_on"])
    return {
        "case_id": f"SYN-{index:03d}",
        "profile": {
            "age_band": rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"]),
            "city_tier": rng.randint(1, 4),
            "months_on_app": max(1, (AS_OF - first_date).days // 30 + rng.randint(1, 12)),
            "declared_income": income,
        },
        "history": history,
        "request": {"amount": requested, "tenure_months": tenure},
        "truth": {"repays_up_to": repay, "accepts_from": accepts},
    }


def main():
    rng = random.Random(SEED)
    cases = [make_case(rng, i) for i in range(1, COUNT + 1)]
    # Audit attributes are generated independently and never passed to the policy.
    genders = ["woman", "man"] * (COUNT // 2)
    regions = ["north", "south", "east", "west"] * (COUNT // 4)
    rng.shuffle(genders)
    rng.shuffle(regions)
    target = ROOT / "testcases"
    target.mkdir(exist_ok=True)
    with (target / "borrowers.jsonl").open("w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n")
    with (target / "audit_groups.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["case_id", "gender", "region"])
        writer.writerows((c["case_id"], g, r) for c, g, r in zip(cases, genders, regions))
    print(f"Generated {len(cases)} synthetic cases and separate audit groups.")


if __name__ == "__main__":
    main()
