# The Second Loan — PS-03

This prototype chooses a second loan amount and tenure and produces an explanation in English and Hindi. It uses a Home Credit model of payment difficulties and compares three offer policies.

## Run the entry

Use Python 3.11. The runner uses the standard library and the saved JSON files in `models/`.

```bash
python run.py --input testcases/borrowers.jsonl --output outputs/offers.csv
```

To run the included editable example from the repository root, use

```bash
python run.py --input testcases/my_case.jsonl --output my_offers.csv --english-only
```

Edit `testcases/my_case.jsonl` for this command. The root-level `my_case.jsonl` is a separate example. Omit `--english-only` for the required bilingual submission output.

For a local English only view, add `--english-only`. The default output includes both languages as required by PS-03.

The runner removes any truth block before making a decision. The output columns are `case_id,offer_amount,offer_tenure_months,reason_en,reason_hi`.

## Model and policies

The default is the risk policy, selected on separate simulated validation cases. The fixed ladder and value policy are also implemented in `run.py`. Offer candidates include patterns derived from previous Home Credit applications. A second model estimates repayment capacity and acceptance from independently generated development scenarios, using the Home Credit difficulty estimate as an input.

The Home Credit holdout ROC AUC is 0.589, indicating weak discrimination. Home Credit has no shared calendar dates for a time based split. The offer model depends on synthetic assumptions and has no real borrower validation. See the [model notes](models/README.md) and `report/offer_model_validation.json` for details.

## Rebuild

Install the dependencies with `pip install -r requirements.txt`. Obtain the Home Credit files under the [competition rules](https://www.kaggle.com/c/home-credit-default-risk/data), then follow the commands in [the model notes](models/README.md). After fitting the Home Credit model, run `python models/train_offer_model.py` to refit the offer model. Raw data is kept outside the repository.

## Optional demo

```bash
streamlit run frontend/app.py
```

The demo uses the same decision engine as the runner.

## Synthetic evaluation

The 100 synthetic cases are in `testcases/borrowers.jsonl`. The offline simulator compares all three policies using the case truth blocks. Separate audit labels support the fairness analysis and never enter the policy.

```bash
python models/evaluate_synthetic.py
```

Results are saved in `report/synthetic_evaluation.json` and `report/fairness.json`. See [the evaluation notes](report/evaluation_notes.md) for findings and limitations.

The starter checker passed case validation and the deterministic run. The default policy scored 87.25 out of 100 on these cases. The score is sensitive to the synthetic assumptions. The memo and deck are intended for separate preparation; the checker will warn when they are absent from `report/`. Confirm that the organizers accept separate uploads for judging.

To rerun the checker with the downloaded starter kit on macOS, use
```bash
unzip -p ~/Downloads/starter-kit.zip bfb_checker.py > /tmp/bfb_checker.py
python /tmp/bfb_checker.py --problem PS-03 --repo . --run
```

## Team Members

1. Shubh Satyam
2. Shyam Narayan
3. Smruti Ranjan
