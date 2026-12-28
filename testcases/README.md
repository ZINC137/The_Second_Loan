# Synthetic test cases

The 100 PS-03 borrowers are invented and reproducible with seed 20261227. The generator creates one to three closed loans per case, with occasional active or written-off loans. It varies amounts, tenures, payment delays, income, requests, age bands and city tiers. Closed loan dates precede the synthetic application date of 1 December 2026.

Four scenario types vary the delay range and repayment capacity. Capacity is capped at the requested amount and depends on income, tenure, previous loan size and random variation. Some cases have zero capacity. The acceptance threshold varies independently between roughly 38% and 100% of the request. These are assumptions for stress testing and do not estimate real borrower behavior.

Gender and region labels are assigned separately in `audit_groups.csv`. They are never supplied to the decision policy. The labels are synthetic and balanced by count.

From the repository root, run `python models/generate_synthetic_cases.py` to regenerate both files. This overwrites them.
