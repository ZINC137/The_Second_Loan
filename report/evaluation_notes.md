# Synthetic evaluation

The simulator uses the truth thresholds in the 100 cases. An offer below the acceptance threshold is rejected by the borrower. An accepted offer earns 5% of principal if it is within repayment capacity and loses 50% if it exceeds capacity. A zero offer is a decline. Tenure does not affect the official score. The policy receives only the public case fields.

| Policy | Repaid | Defaulted | Left | Declined | Profit | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed ladder | 34 | 35 | 31 | 0 | -269,720 | 0.0 |
| Risk | 12 | 0 | 82 | 6 | 5,852.5 | 87.25 |
| Value | 12 | 0 | 82 | 6 | 5,371.5 | 87.1 |

The oracle profit is 46,120. Declining every request would earn zero and score 85.4 on this set. The default risk policy improves on that reference by a small amount. Most borrowers still leave. The score is sensitive to the synthetic capacity and acceptance assumptions.

## Policy development

The previous value policy scored 39.1 on this benchmark. The revised policy uses a model trained on 12,000 new simulated development cases, calibrated on 3,000 and evaluated on 3,000 more. The Home Credit difficulty estimate is one input. The training script never reads the benchmark truth file.

On 1,000 separate validation scenarios, the new risk policy scored 78.39 and the new value policy scored 77.5. The legacy value policy scored 37.63. The risk policy was selected from those results. Its selected offers had 6 defaults among 190 accepted, against 6.4% mean predicted risk. Only 190 of 964 offers were accepted. These results reflect the development simulator and cannot establish real repayment performance.

## Fairness

Audit groups are assigned independently and withheld from the policy. The audit standardizes approval rate and offer/request over shared bands of predicted risk, requiring at least two cases per group in each band. The paired check also changes age band and city tier while keeping financial inputs fixed.

The risk policy's standardized offer fraction gap was 2.1 percentage points by gender and 9.9 points by region. The comparisons cover 92 and 86 cases respectively. The unadjusted permutation p-values for these gaps were 0.50 and 0.20. These exploratory checks use small synthetic groups and coarse risk bands. They cannot establish real-world fairness.

Full results are in `synthetic_evaluation.json`, `fairness.json` and `offer_model_validation.json`. Regenerate benchmark results with `python models/evaluate_synthetic.py`.
