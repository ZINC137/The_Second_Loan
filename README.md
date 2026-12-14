# The Second Loan

A small demo project for making a responsible second-loan offer to a returning borrower. All demo cases must be synthetic. The starter kit's schema and checker are authoritative; update the input/output contracts here after downloading them.

## Project layout

```text
The_Second_Loan/
├── frontend/                 # Streamlit demo UI
├── backend/                  # Decision logic and optional API
├── data/
│   ├── raw/                   # Public data (do not commit large source files)
│   ├── processed/
│   └── synthetic/             # borrowers.jsonl and evaluation-only truth.jsonl
├── outputs/                   # Generated offers and analysis
├── notebooks/                 # Exploration only
├── tests/                     # Schema and policy checks
├── run.py                     # Required file-based runner
└── requirements.txt
```

## Setup

Use Python 3.10 or newer. Create a virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## PS-03 starter-kit contract

The official input is JSON Lines. Each case has `case_id`, `profile`, `history`, and `request`. The starter sample also includes a `truth` block for evaluation; `run.py` does not pass it to the offer policy. Output columns must be exactly `case_id,offer_amount,offer_tenure_months,reason_en,reason_hi`. An offer of zero means decline; each explanation must be 1–3 plain sentences, nonempty, and explain how to work toward a higher limit without promising one.

The official starter sample is at `data/synthetic/sample_borrowers.jsonl`. It contains five format examples, not the required 100 test cases. Follow the PS-03 brief for distinct-case and truth-block rules when preparing the final set.

## Run the required policy entry point

```bash
python run.py --input data/synthetic/sample_borrowers.jsonl --output outputs/offers.csv
```

The runner accepts JSON Lines, strips the optional `truth` block before calling the policy, and writes the required columns. The current policy is illustrative, not a trained or validated lending model. Run the official checker before submission.

## Run the demo UI

```bash
streamlit run frontend/app.py
```

## Data and evaluation

- Use public datasets for research and synthetic borrowers for the demo and test cases.
- Keep `truth.jsonl` out of the runner and any policy inputs; use it only in offline evaluation.
- Document the repayment target, time-based split, portfolio loss constraint, choice simulator assumptions, selection bias, and fairness results.
- The policy comparison should include a fixed step-up ladder, risk-based policy, and value-based policy.

## Deliverables to confirm against the starter kit

The brief calls for `run.py`, 100 synthetic test cases, `offers.csv`, three policy comparisons and a borrower-choice simulator with stated limits, English and Hindi explanations, fairness analysis, and a 3–5 minute demo. The starter kit checker and published schema take precedence over this scaffold's provisional format.

## Model, data and limitations

This scaffold is for a hackathon demonstration on synthetic cases, not real lending decisions. Record the public dataset versions, repayment target, time-based split, calibration results, and fairness findings here before submission. Repayment is observed only for approved loans, so outcomes for rejected applicants are unknown; describe this selection-bias limitation and any reject-inference assumptions. Confirm that prohibited attributes are not policy inputs. Do not claim model performance until a model has been trained and evaluated.

## Test cases and demo

The official five-case sample is for format reference only. The final test set must contain 100 distinct synthetic borrowers with valid truth fields. Explain how those cases were generated and what they test. For the 3–5 minute demo, show a synthetic borrower decision, compare the three policies under the portfolio loss constraint, explain simulator assumptions and limits, and present calibration and fairness findings.

## Team Members

1. Shubh Satyam
2. Shyam Narayan
3. Smruti Ranjan

