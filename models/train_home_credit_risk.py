"""Train a returning borrower risk proxy from Home Credit data."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import acceptance_assumption, decide, offer_risk, severity_features, size_features

SEED = 42
PAY_FIELDS = [
    "SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_VERSION",
    "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
    "AMT_INSTALMENT", "AMT_PAYMENT",
]


def validate_dictionary(path):
    with path.open(encoding="cp1252", newline="") as source:
        rows = list(csv.DictReader(source))
    fields = {(r["Table"], r["Row"].strip()) for r in rows}
    required = {("installments_payments.csv", f) for f in PAY_FIELDS}
    required.add(("application_{train|test}.csv", "TARGET"))
    if not required <= fields:
        raise ValueError(f"Missing data dictionary entries {sorted(required - fields)}")


def read_applications(train_path, test_path, previous_path):
    app_fields = ["SK_ID_CURR", "AMT_CREDIT", "AMT_INCOME_TOTAL"]
    train = pd.read_csv(train_path, usecols=app_fields + ["TARGET"])
    test = pd.read_csv(test_path, usecols=app_fields)
    if train.SK_ID_CURR.duplicated().any() or test.SK_ID_CURR.duplicated().any():
        raise ValueError("Application IDs must be unique")
    if set(train.SK_ID_CURR) & set(test.SK_ID_CURR):
        raise ValueError("Train and test application IDs overlap")
    previous = pd.read_csv(previous_path, usecols=[
        "SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS",
        "FLAG_LAST_APPL_PER_CONTRACT", "DAYS_DECISION", "CNT_PAYMENT",
        "DAYS_LAST_DUE_1ST_VERSION", "AMT_CREDIT",
    ])
    # Only original scheduled installment loans that should have matured
    # before the current application can contribute a closed history.
    previous = previous.loc[
        (previous.NAME_CONTRACT_STATUS == "Approved")
        & (previous.FLAG_LAST_APPL_PER_CONTRACT == "Y")
        & (previous.DAYS_DECISION < 0)
        & (previous.DAYS_LAST_DUE_1ST_VERSION <= 0)
        & (previous.AMT_CREDIT > 0)
        & previous.CNT_PAYMENT.between(1, 120)
        & previous.SK_ID_CURR.isin(pd.concat([train.SK_ID_CURR, test.SK_ID_CURR]))
    ].drop_duplicates(["SK_ID_PREV", "SK_ID_CURR"])
    return train, test, previous


def payment_history(path, previous):
    """Reconstruct original installments using only payments known at day zero."""
    loan_ids = set(previous.SK_ID_PREV)
    keys = ["SK_ID_PREV", "SK_ID_CURR", "NUM_INSTALMENT_NUMBER"]
    parts = []
    for chunk in pd.read_csv(path, usecols=PAY_FIELDS, chunksize=500_000):
        chunk = chunk.loc[
            chunk.SK_ID_PREV.isin(loan_ids)
            & (chunk.NUM_INSTALMENT_VERSION == 1)
            & (chunk.DAYS_INSTALMENT <= 0)
            & (chunk.AMT_INSTALMENT > 0)
        ].copy()
        if chunk.empty:
            continue
        known = chunk.DAYS_ENTRY_PAYMENT.notna() & (chunk.DAYS_ENTRY_PAYMENT <= 0)
        chunk["known_paid"] = chunk.AMT_PAYMENT.where(known, 0).fillna(0).clip(lower=0)
        chunk["known_day"] = chunk.DAYS_ENTRY_PAYMENT.where(known & (chunk.known_paid > 0))
        parts.append(chunk.groupby(keys, as_index=False).agg(
            due=("AMT_INSTALMENT", "max"), due_day=("DAYS_INSTALMENT", "max"),
            paid=("known_paid", "sum"), paid_day=("known_day", "max"),
        ))
    if not parts:
        raise ValueError("No matching original installment records")
    installments = pd.concat(parts, ignore_index=True).groupby(keys, as_index=False).agg(
        due=("due", "max"), due_day=("due_day", "max"),
        paid=("paid", "sum"), paid_day=("paid_day", "max"),
    )
    # Allow small rounding differences between scheduled and paid amounts.
    installments["paid_in_full"] = (
        installments.paid >= installments.due - np.maximum(0.05, installments.due * 0.001)
    ) & installments.paid_day.notna()
    installments["late"] = (installments.paid_day - installments.due_day).clip(lower=0)
    loans = installments.groupby(["SK_ID_PREV", "SK_ID_CURR"], as_index=False).agg(
        observed=("NUM_INSTALMENT_NUMBER", "nunique"),
        last_number=("NUM_INSTALMENT_NUMBER", "max"),
        all_paid=("paid_in_full", "all"),
        max_days_late=("late", "max"),
    )
    loans = loans.merge(previous, on=["SK_ID_PREV", "SK_ID_CURR"], validate="one_to_one")
    # Scheduled maturity and all original installments paid are a proxy for closure.
    loans = loans.loc[
        loans.all_paid & (loans.observed >= loans.CNT_PAYMENT)
        & (loans.last_number >= loans.CNT_PAYMENT)
    ].copy()
    return loans


def histories(loans):
    rows = []
    ordered = loans.sort_values(["SK_ID_CURR", "DAYS_DECISION", "SK_ID_PREV"])
    for current_id, group in ordered.groupby("SK_ID_CURR", sort=False):
        days = group.max_days_late.tail(3).fillna(0).tolist()
        severity = [math.ceil(max(0, day) / 30) for day in days]
        rows.append((current_id, *severity_features(severity), group.AMT_CREDIT.iloc[-1],
                     min(3, len(group)), days))
    return pd.DataFrame(rows, columns=[
        "SK_ID_CURR", "last", "mean", "max", "fraction", "previous_amount", "closed_count", "late_days"
    ])


def feature_matrix(frame):
    return np.array([
        [row.last, row.mean, row.max, row.fraction, *size_features(
            row.AMT_CREDIT, row.AMT_INCOME_TOTAL, row.previous_amount, row.closed_count
        )] for row in frame.itertuples()
    ])


def compare_policies(frame, model):
    """Model based scenarios using synthetic rupee amounts and observed delays."""
    rng = np.random.default_rng(SEED)
    sample = frame.sample(n=min(4500, len(frame)), random_state=SEED)
    totals = {name: {"offers": 0, "expected_principal": 0.0, "expected_loss": 0.0,
                     "expected_margin": 0.0} for name in ("ladder", "risk", "value")}
    for row in sample.itertuples():
        previous = int(rng.integers(3000, 15001) // 100 * 100)
        requested = int(previous * rng.uniform(1.1, 3.5) // 100 * 100)
        months = int(rng.choice([3, 6, 9, 12]))
        history = [
            {"amount": previous, "tenure_months": 3, "disbursed_on": f"2025-0{i + 1}-01",
             "max_days_late": int(days), "status": "closed"}
            for i, days in enumerate(row.late_days)
        ]
        borrower = {"history": history, "profile": {"declared_income": int(rng.integers(12000, 55001))},
                    "request": {"amount": requested, "tenure_months": months}}
        for name, total in totals.items():
            offer = decide(borrower, name, model, use_simulation=False)
            amount, tenure = offer["offer_amount"], offer["offer_tenure_months"]
            if not amount:
                continue
            p = offer_risk(borrower, model, amount, tenure, use_simulation=False)
            accept = acceptance_assumption(amount, requested, use_simulation=False)
            total["offers"] += 1
            total["expected_principal"] += accept * amount
            total["expected_loss"] += accept * amount * 0.5 * p
            total["expected_margin"] += accept * amount * (0.05 * (1 - p) - 0.5 * p)
    for total in totals.values():
        total["modeled_loss_rate"] = (
            total["expected_loss"] / total["expected_principal"] if total["expected_principal"] else 0
        )
    return totals


def metrics(y, p):
    return {
        "n": int(len(y)), "event_rate": float(np.mean(y)),
        "mean_prediction": float(np.mean(p)), "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)),
    }


def logits(classifier, matrix):
    return np.einsum("ij,j->i", matrix, classifier.coef_[0]) + classifier.intercept_[0]


def calibrated_predictions(classifier, calibrator, matrix):
    raw = logits(classifier, matrix)
    return expit(calibrator.intercept_[0] + calibrator.coef_[0, 0] * raw)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "previous", "installments", "columns"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    validate_dictionary(args.columns)
    train, test, previous = read_applications(args.train, args.test, args.previous)
    loans = payment_history(args.installments, previous)
    features = histories(loans)
    labeled = train.merge(features, on="SK_ID_CURR", validate="one_to_one")
    unlabeled = test.merge(features, on="SK_ID_CURR", validate="one_to_one")
    fit, rest = train_test_split(labeled, test_size=0.30, random_state=SEED, stratify=labeled.TARGET)
    calibration, holdout = train_test_split(
        rest, test_size=0.50, random_state=SEED, stratify=rest.TARGET
    )
    classifier = LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED).fit(
        feature_matrix(fit), fit.TARGET
    )
    calibrator = LogisticRegression(solver="liblinear", max_iter=1000, random_state=SEED).fit(
        logits(classifier, feature_matrix(calibration)).reshape(-1, 1), calibration.TARGET
    )
    model = {
        "features": ["last_severity", "mean_severity", "max_severity", "fraction_late",
                     "amount_to_previous", "amount_to_annual_income", "closed_count"],
        "coefficients": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0]),
        "calibration_slope": float(calibrator.coef_[0, 0]),
        "calibration_intercept": float(calibrator.intercept_[0]),
        "seed": SEED, "target": "Home Credit current loan payment difficulties",
        "source": "Home Credit Default Risk",
    }
    predictions = calibrated_predictions(classifier, calibrator, feature_matrix(holdout))
    test_predictions = calibrated_predictions(
        classifier, calibrator, feature_matrix(unlabeled)
    ) if len(unlabeled) else np.array([])
    evaluation = {
        "split": "70/15/15 stratified by current application ID, seed 42",
        "training_applicants": len(fit), "calibration_applicants": len(calibration),
        "labeled_eligible_applicants": len(labeled), "unlabeled_eligible_applicants": len(unlabeled),
        "reconstructed_closed_prior_loans": len(loans),
        "holdout": metrics(holdout.TARGET.to_numpy(), predictions),
        "constant_training_rate_brier": float(brier_score_loss(
            holdout.TARGET, np.full(len(holdout), fit.TARGET.mean())
        )),
        "unlabeled_mean_prediction": float(test_predictions.mean()) if len(test_predictions) else None,
        "policy_scenarios": compare_policies(holdout, model),
        "input_sha256": {name: checksum(path) for name, path in vars(args).items()},
        "limitations": [
            "TARGET measures payment difficulties on the current loan, not full repayment of a second loan.",
            "Closure is approximated using original scheduled installments paid by the application date.",
            "Original schedule version only; revised schedules and credit card records are excluded.",
            "No shared calendar application dates are available for a true chronological split.",
            "Only approved loans and applicants with reconstructed closed histories are observed.",
            "Current granted amount is used in training and candidate offer amount in scoring.",
            "Policy scenarios use synthetic rupee amounts and assumed acceptance and loss rates.",
        ],
    }
    (ROOT / "models" / "risk_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    (ROOT / "models" / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
