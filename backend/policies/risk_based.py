"""Adapter for the demo to use the same policy as the submission runner."""

from run import decide as decide_offer


def decide(borrower):
    return decide_offer(borrower)
