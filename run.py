"""File-based offer runner. Replace the scaffold policy with validated logic."""

import argparse
import csv
import json
from pathlib import Path

from backend.explanations.templates import explain
from backend.policies.risk_based import decide


def read_borrowers(path: Path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            # The starter sample includes truth for checking, but the policy
            # receives only the published decision-time fields.
            yield {key: raw[key] for key in ("case_id", "profile", "history", "request")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Borrower JSONL without truth fields")
    parser.add_argument("--output", type=Path, default=Path("outputs/offers.csv"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["case_id", "offer_amount", "offer_tenure_months", "reason_en", "reason_hi"]
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for borrower in read_borrowers(args.input):
            offer = decide(borrower)
            writer.writerow({
                "case_id": borrower["case_id"],
                "offer_amount": offer["offer_amount"],
                "offer_tenure_months": offer["offer_tenure_months"],
                **explain(offer["reason_code"]),
            })


if __name__ == "__main__":
    main()
