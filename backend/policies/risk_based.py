"""Illustrative second-loan policy using the official PS-03 input schema.

This is a scaffold rule, not a trained or validated credit model.
"""


def decide(borrower):
    """Return a small step-up offer based only on the public input fields.

    Reads only profile, history and request. The optional truth block is ignored.
    """
    request = borrower["request"]
    requested = max(0, float(request["amount"]))
    requested_tenure = max(1, int(request["tenure_months"]))
    closed = [loan for loan in borrower["history"] if loan["status"] == "closed"]
    last = max(closed, key=lambda loan: loan["disbursed_on"])
    clean_history = all(int(loan.get("max_days_late") or 0) <= 7 for loan in closed)
    # Illustrative step-up: reward consistently repaid history, while limiting
    # growth when the latest record shows substantial lateness.
    step = 2.0 if clean_history else 1.25
    amount = min(requested, float(last["amount"]) * step)
    reason_code = "repaid_step_up" if clean_history else "cautious_offer"
    return {
        "offer_amount": round(amount, 2),
        "offer_tenure_months": requested_tenure,
        "reason_code": reason_code,
    }
