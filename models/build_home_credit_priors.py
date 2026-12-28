"""Derive aggregate offer sizing patterns from Home Credit prior applications."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS",
    "FLAG_LAST_APPL_PER_CONTRACT", "AMT_APPLICATION", "AMT_CREDIT",
    "CNT_PAYMENT", "DAYS_DECISION",
]


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values, probabilities):
    return [round(float(x), 3) for x in values.quantile(probabilities)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--applications", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.applications, usecols=FIELDS)
    total = len(frame)
    # Approval and a scheduled term do not establish disbursement or repayment.
    approved = frame.loc[
        (frame.NAME_CONTRACT_STATUS == "Approved")
        & (frame.FLAG_LAST_APPL_PER_CONTRACT == "Y")
        & (frame.DAYS_DECISION < 0)
        & (frame.AMT_APPLICATION > 0)
        & (frame.AMT_CREDIT > 0)
        & frame.CNT_PAYMENT.between(1, 120)
    ].drop_duplicates("SK_ID_PREV").copy()
    approved_ratio = (approved.AMT_CREDIT / approved.AMT_APPLICATION).clip(upper=1)
    ordered = approved.sort_values(["SK_ID_CURR", "DAYS_DECISION", "SK_ID_PREV"])
    groups = ordered.groupby("SK_ID_CURR", sort=False)
    previous_amount = groups.AMT_CREDIT.shift()
    previous_date = groups.DAYS_DECISION.shift()
    growth = (ordered.AMT_CREDIT / previous_amount).loc[
        (ordered.DAYS_DECISION > previous_date) & previous_amount.notna()
    ]
    growth = growth[growth.between(0.1, 10)]
    result = {
        "source": "Home Credit Default Risk previous_application.csv",
        "applications_sha256": checksum(args.applications),
        "input_rows": total,
        "approved_application_rows": len(approved),
        "successive_application_pairs": len(growth),
        "approved_fraction_quantiles": quantiles(approved_ratio, [0.25, 0.5, 0.75]),
        "successive_amount_ratio_quantiles": quantiles(growth, [0.25, 0.5, 0.75, 0.9, 0.95]),
        "tenure_month_quantiles": quantiles(approved.CNT_PAYMENT, [0.25, 0.5, 0.75]),
        "limitation": "Application and approval patterns do not establish repayment or borrower acceptance.",
    }
    destination = ROOT / "models" / "home_credit_priors.json"
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
