# Home Credit model

## Data and target

The model uses the [Home Credit Default Risk data](https://www.kaggle.com/c/home-credit-default-risk/data). Follow the competition rules when obtaining the files. Raw records are kept outside the repository.

- `previous_application.csv` identifies approved prior applications, their amounts and scheduled terms.
- `installments_payments.csv` supplies scheduled and actual payment dates and amounts. The script uses original schedule version 1 and payments recorded by the current application date.
- `application_train.csv` supplies the current loan's `TARGET` and the amount and income used in training.
- `application_test.csv` is used for an unlabeled coverage and prediction summary. It is excluded from fitting and evaluation.
- `HomeCredit_columns_description.csv` checks the target and installment field definitions.

The target is payment difficulty on the current loan. It is not a direct measure of full repayment. Prior closure is approximated by a matured original schedule with all installments observed and paid by the application date. Revised schedules and credit card records are excluded.

## Features and split

Logistic regression uses the latest, mean and maximum delay severity and the fraction of late loans over up to three completed prior loans. It also uses the candidate amount relative to the previous loan and annual income, plus the number of completed loans capped at three. At runtime declared income is assumed to be monthly and multiplied by 12.

The data use dates relative to each current application. A shared calendar date is unavailable, so the evaluation uses a seeded, stratified split of current application IDs. It cannot establish performance on a later calendar period. The split is 70% training, 15% calibration and 15% holdout.

The holdout has 28,209 applications. ROC AUC is 0.589 and Brier score is 0.071, compared with 0.0712 for a constant training rate. Discrimination is weak. Full metrics, file hashes and policy scenarios are in `evaluation.json`.

## Policy assumptions

The risk policy maximizes the offered amount within a modeled 4% loss limit and a principal only payment cap of 20% of monthly income. The value policy maximizes assumed acceptance weighted margin within the same limits. The ladder remains the unconstrained baseline. The risk policy is the default after comparison on separate simulated validation cases.

The Home Credit model predicts payment difficulty on historically granted loans. Applying it to alternative amounts does not establish their causal effect. The earlier policy comparison in `evaluation.json` uses this proxy and assumed acceptance and loss rates.

The offer model in `offer_model.json` uses the Home Credit prediction as one input. It fits conditional repayment risk and acceptance from 12,000 new simulated scenarios, with 3,000 separate calibration and 3,000 validation scenarios. It constrains risk to increase with offer amount for fixed borrower inputs. A 0.5 percentage point risk buffer and a shorter tenure adjustment are assumptions. The 50% loss given default and 4% modeled loss limit cannot guarantee actual portfolio loss. The offer model has not been validated on real second loan outcomes.

Run `python models/train_offer_model.py` after training the Home Credit model. Results are written to `report/offer_model_validation.json`. The policy comparison there uses 1,000 validation scenarios. Retraining the Home Credit model requires refitting the offer model.

## Reproduce

From the repository root, run

```bash
python models/build_home_credit_priors.py --applications /path/to/previous_application.csv
python models/train_home_credit_risk.py --train /path/to/application_train.csv --test /path/to/application_test.csv --previous /path/to/previous_application.csv --installments /path/to/installments_payments.csv --columns /path/to/HomeCredit_columns_description.csv
```

The first command creates offer sizing aggregates. The second reconstructs histories, fits and calibrates the model, and writes `risk_model.json` and `evaluation.json`. The runner loads the saved JSON files without network access.
