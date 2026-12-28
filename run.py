"""Offline PS-03 offer runner using a Home Credit payment difficulty model."""

import argparse
import csv
import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "risk_model.json"
PRIORS_PATH = Path(__file__).resolve().parent / "models" / "home_credit_priors.json"
OFFER_MODEL_PATH = Path(__file__).resolve().parent / "models" / "offer_model.json"
LOSS_LIMIT = 0.04
LOSS_GIVEN_DEFAULT = 0.50


def severity_features(severities):
    """Summarize up to three observations, oldest first, on a 0–3 scale."""
    values = [min(3, max(0, float(v))) for v in severities[-3:]] or [0]
    return [
        values[-1] / 3,
        sum(values) / len(values) / 3,
        max(values) / 3,
        sum(v > 0 for v in values) / len(values),
    ]


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-40, min(40, value))))


def history_features(borrower):
    history = sorted(
        (loan for loan in borrower["history"] if loan["status"] == "closed"),
        key=lambda loan: loan["disbursed_on"],
    )
    # The model uses completed prior loans, ordered from oldest to newest.
    return severity_features([
        math.ceil(max(0, float(loan.get("max_days_late") or 0)) / 30)
        for loan in history[-3:]
    ])


def load_model():
    with MODEL_PATH.open(encoding="utf-8") as source:
        return json.load(source)


@lru_cache(maxsize=1)
def load_priors():
    with PRIORS_PATH.open(encoding="utf-8") as source:
        return json.load(source)


@lru_cache(maxsize=1)
def load_offer_model():
    with OFFER_MODEL_PATH.open(encoding="utf-8") as source:
        fitted = json.load(source)
    if fitted["home_credit_model"] != load_model():
        raise ValueError("Home Credit model changed. Refit models/train_offer_model.py.")
    return fitted


def size_features(amount, annual_income, previous_amount, closed_count):
    """Dimensionless features shared by training and offer scoring."""
    amount = max(0, float(amount))
    income = max(0, float(annual_income))
    return [
        math.log1p(min(10, amount / max(1, float(previous_amount)))),
        math.log1p(min(5, amount / income)) if income > 0 else math.log1p(5),
        min(3, max(0, closed_count)) / 3,
    ]


def estimate_risk(borrower, model, amount):
    previous = last_closed(borrower)
    closed_count = sum(loan["status"] == "closed" for loan in borrower["history"])
    features = history_features(borrower) + size_features(
        amount, float(borrower["profile"]["declared_income"]) * 12,
        previous["amount"], closed_count,
    )
    raw = model["intercept"] + sum(w * x for w, x in zip(model["coefficients"], features))
    return sigmoid(model["calibration_intercept"] + model["calibration_slope"] * raw)


def last_closed(borrower):
    return max(
        (loan for loan in borrower["history"] if loan["status"] == "closed"),
        key=lambda loan: loan["disbursed_on"],
    )


def legacy_offer_risk(borrower, model, amount, tenure):
    """Home Credit difficulty proxy with the original duration adjustment."""
    previous = last_closed(borrower)
    base_risk = estimate_risk(borrower, model, amount)
    if any(loan["status"] == "active" for loan in borrower["history"]):
        base_risk = min(0.99, base_risk + 0.03)
    duration = max(0.85, min(1.5, math.sqrt(tenure / max(1, previous["tenure_months"]))))
    return min(0.99, base_risk * duration)


def offer_features(borrower, model, amount):
    """Features for conditional repayment risk in the simulated offer setting."""
    previous = last_closed(borrower)
    request = borrower["request"]
    income = max(1, float(borrower["profile"]["declared_income"]))
    last_amount = max(1, float(previous["amount"]))
    requested = max(1, float(request["amount"]))
    months = max(1, int(request["tenure_months"]))
    amount = max(1, float(amount))
    severity = history_features(borrower)
    size = max(-4, min(4, math.log(amount / last_amount)))
    burden = max(-8, min(3, math.log(amount / (income * months))))
    return [
        size, burden, min(1, amount / requested),
        size * severity[0], burden * severity[0],
        *severity,
        max(-4, min(4, math.log(requested / last_amount))),
        max(-4, min(4, math.log(income / last_amount))),
        max(-3, min(3, math.log(months / max(1, previous["tenure_months"])))),
        min(3, sum(l["status"] == "closed" for l in borrower["history"])) / 3,
        int(any(l["status"] == "active" for l in borrower["history"])),
        int(any(l["status"] == "written_off" for l in borrower["history"])),
        estimate_risk(borrower, model, requested),
    ]


def offer_risk(borrower, model, amount, tenure, use_simulation=True):
    if not use_simulation:
        return legacy_offer_risk(borrower, model, amount, tenure)
    fitted = load_offer_model()
    features = offer_features(borrower, model, amount)
    raw = fitted["risk_intercept"] + sum(w * x for w, x in zip(fitted["risk_coefficients"], features))
    risk = sigmoid(fitted["calibration_intercept"] + fitted["calibration_slope"] * raw)
    # A shorter repayment period raises the assumed monthly burden.
    duration = max(0.0, math.log(max(1, borrower["request"]["tenure_months"]) / max(1, tenure)))
    return min(0.99, risk + fitted["risk_buffer"] + 0.02 * duration)


def candidates(borrower, dense=False):
    request = borrower["request"]
    requested = int(request["amount"])
    months = int(request["tenure_months"])
    income = max(0, float(borrower["profile"]["declared_income"]))
    previous = last_closed(borrower)
    priors = load_priors()
    # Principal-only affordability cap. Interest and other debts are unknown.
    tenures = {1, months, max(1, math.ceil(months * 0.75)), max(1, math.ceil(months * 0.5)),
               min(months, int(previous["tenure_months"]))}
    tenures.update(min(months, max(1, round(t))) for t in priors["tenure_month_quantiles"])
    for tenure in sorted(tenures):
        cap = min(requested, int(income * tenure * 0.20))
        amounts = {cap, requested}
        amounts.update(int(requested * fraction) for fraction in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
        if dense:
            amounts.update(int(requested * step / 100) for step in range(1, 100))
        amounts.update(int(previous["amount"] * multiple) for multiple in (1, 1.25, 1.5, 2, 3))
        amounts.update(int(requested * ratio) for ratio in priors["approved_fraction_quantiles"])
        amounts.update(int(previous["amount"] * ratio) for ratio in priors["successive_amount_ratio_quantiles"])
        for amount in sorted(amounts):
            if 0 < amount <= cap:
                yield amount, tenure


def acceptance_assumption(amount, requested, use_simulation=True):
    fraction = max(0.0, min(1.0, amount / max(1, requested)))
    if not use_simulation:
        return max(0.0, min(1.0, (fraction - 0.35) / 0.55))
    fitted = load_offer_model()
    return sigmoid(fitted["acceptance_intercept"] + fitted["acceptance_slope"] * fraction)


def decide(borrower, policy="risk", model=None, use_simulation=True):
    request = borrower["request"]
    requested = int(request["amount"])
    months = int(request["tenure_months"])
    previous = last_closed(borrower)
    if policy == "ladder":
        amount = min(requested, 2 * int(previous["amount"]))
        tenure = months
        code = "ladder" if amount < requested else "full"
    else:
        if policy not in ("risk", "value", "conservative_value", "guarded_risk"):
            raise ValueError("Unknown policy")
        if any(loan["status"] == "written_off" for loan in borrower["history"]):
            return {"offer_amount": 0, "offer_tenure_months": months, "reason_code": "history"}
        model = model if model is not None else load_model()
        choices = []
        for amount, tenure in candidates(borrower, dense=(policy in ("conservative_value", "guarded_risk"))):
            risk = offer_risk(borrower, model, amount, tenure, use_simulation)
            limit = 0.03 if policy in ("conservative_value", "guarded_risk") else LOSS_LIMIT
            if risk * LOSS_GIVEN_DEFAULT > limit:
                continue
            if policy in ("risk", "guarded_risk"):
                rank = (amount, -abs(months - tenure), -risk)
            else:
                margin = amount * (0.05 * (1 - risk) - LOSS_GIVEN_DEFAULT * risk)
                accept = acceptance_assumption(amount, requested, use_simulation)
                value = accept * margin
                if value <= 0:
                    continue
                rank = (value, amount, -abs(months - tenure))
            choices.append((rank, amount, tenure))
        if not choices:
            return {"offer_amount": 0, "offer_tenure_months": months, "reason_code": "review"}
        _, amount, tenure = max(choices)
        code = "full" if amount == requested else "limited"
    return {"offer_amount": amount, "offer_tenure_months": tenure, "reason_code": code}


def explain(code):
    messages = {
        "full": (
            "Your repayment history and the amount you requested support this offer. Paying on time may help when we review a future request.",
            "आपके पिछले भुगतान और माँगी गई राशि के आधार पर यह प्रस्ताव दिया गया है। समय पर भुगतान करने से भविष्य के अनुरोध की समीक्षा में मदद मिल सकती है।",
        ),
        "limited": (
            "We can offer a smaller amount based on your repayment history and estimated ability to pay. Paying on time may help with a future review.",
            "पिछले भुगतान और अनुमानित भुगतान क्षमता के आधार पर हम कम राशि का प्रस्ताव दे सकते हैं। समय पर भुगतान भविष्य की समीक्षा में मदद कर सकता है।",
        ),
        "review": (
            "We cannot offer a loan on these terms because the estimated repayments may be difficult to manage. You can review your budget and consider a smaller request later.",
            "अनुमानित किस्तों को संभालना कठिन हो सकता है, इसलिए हम इन शर्तों पर ऋण नहीं दे सकते। आप अपना बजट देखकर बाद में कम राशि का अनुरोध कर सकते हैं।",
        ),
        "history": (
            "A previous loan is recorded as written off, so we cannot offer another loan now. You can check that record and review your repayment options.",
            "पिछला ऋण बट्टे खाते में दर्ज है, इसलिए अभी हम नया ऋण नहीं दे सकते। आप उस रिकॉर्ड और भुगतान के विकल्पों की जाँच कर सकते हैं।",
        ),
        "ladder": (
            "Your offer follows the step up from your last closed loan. Paying on time may help with a future review.",
            "यह प्रस्ताव पिछले बंद ऋण की राशि के आधार पर धीरे-धीरे सीमा बढ़ाने के नियम से दिया गया है। समय पर भुगतान भविष्य की समीक्षा में मदद कर सकता है।",
        ),
    }
    en, hi = messages[code]
    return {"reason_en": en, "reason_hi": hi}


def read_borrowers(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                raw = json.loads(line)
                yield {key: raw[key] for key in ("case_id", "profile", "history", "request")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--english-only", action="store_true", help="Write a local view without Hindi")
    args = parser.parse_args()
    model = load_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case_id", "offer_amount", "offer_tenure_months", "reason_en", "reason_hi"]
    if args.english_only:
        fields.remove("reason_hi")
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for borrower in read_borrowers(args.input):
            offer = decide(borrower, model=model)
            row = {
                "case_id": borrower["case_id"],
                "offer_amount": offer["offer_amount"],
                "offer_tenure_months": offer["offer_tenure_months"],
                **explain(offer["reason_code"]),
            }
            if args.english_only:
                row.pop("reason_hi")
            writer.writerow(row)


if __name__ == "__main__":
    main()
