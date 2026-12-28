"""Simulate PS-03 outcomes and audit offers across separate synthetic groups."""

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import decide, load_model, offer_risk

POLICIES = ("ladder", "risk", "value")
GROUPS = {"gender": ("woman", "man"), "region": ("north", "south", "east", "west")}


def public_case(case):
    return {key: case[key] for key in ("case_id", "profile", "history", "request")}


def outcome(amount, truth):
    if amount <= 0:
        return "declined", 0.0
    if amount < truth["accepts_from"]:
        return "left", 0.0
    if amount <= truth["repays_up_to"]:
        return "repaid", 0.05 * amount
    return "defaulted", -0.50 * amount


def risk_band(probability, written_off):
    if written_off:
        return "written_off"
    if probability < 0.06:
        return "under_6pct"
    if probability < 0.08:
        return "6_to_8pct"
    if probability < 0.12:
        return "8_to_12pct"
    return "12pct_or_more"


def fairness(rows, attribute, groups):
    """Standardize group means over risk bands with support in every group."""
    raw = {}
    strata = defaultdict(list)
    for row in rows:
        strata[row["risk_band"]].append(row)
    supported = {
        band: members for band, members in strata.items()
        if all(sum(r[attribute] == group for r in members) >= 2 for group in groups)
    }
    covered = sum(len(members) for members in supported.values())
    for group in groups:
        members = [r for r in rows if r[attribute] == group]
        adjusted = {}
        for metric in ("offer_fraction", "approved"):
            adjusted[metric] = sum(
                len(band_rows) / covered * statistics.mean(
                    r[metric] for r in band_rows if r[attribute] == group
                ) for band_rows in supported.values()
            ) if covered else None
        raw[group] = {
            "n": len(members),
            "mean_offer_fraction": statistics.mean(r["offer_fraction"] for r in members) if members else None,
            "approval_rate": statistics.mean(r["approved"] for r in members) if members else None,
            "risk_standardized": adjusted,
        }
    gaps = {}
    for metric in ("offer_fraction", "approved"):
        values = [raw[g]["risk_standardized"][metric] for g in groups]
        gaps[metric] = max(values) - min(values) if covered else None
    permutation = permutation_gaps(supported, attribute, groups, gaps, covered)
    return {
        "groups": raw, "supported_cases": covered, "total_cases": len(rows),
        "supported_bands": sorted(supported), "standardized_max_gap": gaps,
        "permutation_check": permutation,
    }


def permutation_gaps(strata, attribute, groups, observed, covered, repeats=2000):
    """Shuffle labels within risk bands, preserving each band's group counts."""
    if not covered:
        return None
    rng = random.Random(42)
    exceed = Counter()
    simulated = defaultdict(list)
    for _ in range(repeats):
        means = {metric: dict.fromkeys(groups, 0.0) for metric in ("offer_fraction", "approved")}
        for band in sorted(strata):
            members = strata[band]
            labels = [r[attribute] for r in members]
            rng.shuffle(labels)
            weight = len(members) / covered
            counts = Counter(labels)
            for metric in means:
                sums = dict.fromkeys(groups, 0.0)
                for label, row in zip(labels, members):
                    sums[label] += row[metric]
                for group in groups:
                    means[metric][group] += weight * sums[group] / counts[group]
        for metric, values in means.items():
            gap = max(values.values()) - min(values.values())
            simulated[metric].append(gap)
            exceed[metric] += gap >= observed[metric] - 1e-12
    return {
        "repeats": repeats,
        "metrics": {
            metric: {
                "permutation_p": (exceed[metric] + 1) / (repeats + 1),
                "null_gap_95th_percentile": sorted(values)[int(0.95 * (repeats - 1))],
            } for metric, values in simulated.items()
        },
    }


def evaluate(cases, audit):
    model = load_model()
    ids = [c["case_id"] for c in cases]
    bodies = [json.dumps({k: c[k] for k in ("profile", "history", "request")}, sort_keys=True) for c in cases]
    if len(cases) != 100 or len(set(ids)) != 100 or len(set(bodies)) != 100:
        raise ValueError("Expected 100 distinct cases")
    if set(ids) != set(audit):
        raise ValueError("Audit groups must match case IDs")
    results = {name: {"profit": 0.0, "counts": Counter(), "rows": []} for name in POLICIES}
    invariance = {name: 0 for name in POLICIES}
    oracle_profit = ladder_profit = 0.0
    for case in cases:
        public = public_case(case)
        truth = case["truth"]
        request = public["request"]
        requested = request["amount"]
        if not (truth["repays_up_to"] >= 0 and 0 < truth["accepts_from"] <= requested):
            raise ValueError(f"Invalid truth for {case['case_id']}")
        risk = offer_risk(public, model, requested, request["tenure_months"])
        written_off = any(loan["status"] == "written_off" for loan in public["history"])
        band = risk_band(risk, written_off)
        for name in POLICIES:
            offer = decide(public, name, model)
            # Change profile fields unused by policy and retain all financial inputs.
            paired = {**public, "profile": {
                **public["profile"],
                "age_band": "55+" if public["profile"]["age_band"] != "55+" else "18-24",
                "city_tier": 5 - public["profile"]["city_tier"],
            }}
            if decide(paired, name, model) != offer:
                invariance[name] += 1
            amount = offer["offer_amount"]
            if not 0 <= amount <= requested:
                raise ValueError(f"Invalid offer for {case['case_id']}")
            state, profit = outcome(amount, truth)
            result = results[name]
            result["profit"] += profit
            result["counts"][state] += 1
            result["rows"].append({
                **audit[case["case_id"]], "risk_band": band,
                "offer_fraction": amount / requested, "approved": int(amount > 0),
            })
            if name == "ladder":
                ladder_profit += profit
        oracle = truth["repays_up_to"] if truth["repays_up_to"] >= truth["accepts_from"] else 0
        oracle_profit += outcome(oracle, truth)[1]
    scores = {}
    audits = {}
    for name, result in results.items():
        counts = result["counts"]
        accepted = counts["repaid"] + counts["defaulted"]
        denominator = oracle_profit - ladder_profit
        score = (100 * min(1, max(0, (result["profit"] - ladder_profit) / denominator))
                 if denominator > 0 else (100 if result["profit"] >= ladder_profit else 0))
        scores[name] = {
            "profit": round(result["profit"], 2), "score": round(score, 2),
            "counts": dict(counts), "accepted": accepted,
            "default_rate_among_accepted": counts["defaulted"] / accepted if accepted else None,
        }
        audits[name] = {attribute: fairness(result["rows"], attribute, groups)
                        for attribute, groups in GROUPS.items()}
    denominator = oracle_profit - ladder_profit
    decline_score = (100 * min(1, max(0, -ladder_profit / denominator))
                     if denominator > 0 else (100 if 0 >= ladder_profit else 0))
    return (
        {"cases": len(cases), "ladder_profit": round(ladder_profit, 2),
         "oracle_profit": round(oracle_profit, 2), "policies": scores,
         "decline_all_reference": {"profit": 0.0, "score": round(decline_score, 2)},
         "note": "Outcomes follow synthetic truth thresholds. Tenure does not affect the scorer."},
        {"method": "Standardize offer/request and approval over common risk bands with at least two cases per group.",
         "limitations": "Small synthetic groups and coarse risk bands cannot establish real-world fairness. Audit labels never enter the policy.",
         "paired_age_city_changes": {"cases": len(cases), "changed_decisions": invariance},
         "policies": audits},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=ROOT / "testcases" / "borrowers.jsonl")
    parser.add_argument("--groups", type=Path, default=ROOT / "testcases" / "audit_groups.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8") as source:
        cases = [json.loads(line) for line in source if line.strip()]
    with args.groups.open(encoding="utf-8", newline="") as source:
        audit = {}
        for row in csv.DictReader(source):
            case_id = row.pop("case_id")
            if case_id in audit or any(row.get(k) not in v for k, v in GROUPS.items()):
                raise ValueError("Invalid or duplicate audit group")
            audit[case_id] = row
    comparison, audit_results = evaluate(cases, audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in (("synthetic_evaluation.json", comparison), ("fairness.json", audit_results)):
        (args.output_dir / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
