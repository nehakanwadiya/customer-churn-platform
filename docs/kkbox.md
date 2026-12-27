# The KKBox workflow

KKBox is a music streaming service. Its dataset has 392 million rows of listening data,
so this part of the project shows how to work with data that does not fit in memory, and
how to test a model on a later month.

It is separate from the Telco workflow: other data, other features, another model. Both
share the parts that do not know the data, such as metrics, model versions, the decision
about offers and the drift check.

## The question

At the end of a month, which users whose membership ends in the next month will not renew
it within 30 days?

```mermaid
flowchart LR
    zip[ZIP file] --> import[Import to Parquet] --> check[Checks]
    check --> prepare[Features per user and month]
    prepare --> compare[Comparison] --> tune[Tuning] --> train[Final model]
    train --> month[Predictions for a month] --> dashboard[Dashboard]
    train --> api[Prediction service]
    train --> monitor[Monitoring]
```

## Which month is used for what

Whether a user churned is known only 30 days after the membership ended. So there is
always a month between the last month a model learns from and the month it is judged on.
Without this gap, the model would use outcomes that nobody knew at that time.

| Months | Role |
| --- | --- |
| September to November 2016 | Choose the model: learn |
| January 2017 | Choose the model: judge |
| October to December 2016 | Final model: learn |
| February 2017 | Final model: test |
| March 2017 | New users, as in production. Their outcome is not fully known |

The months are set in `configs/config.yaml`. The code refuses a combination without the
gap.

## Decisions and their reasons

| Decision | Reason |
| --- | --- |
| DuckDB and Parquet | DuckDB reads only the needed columns from disk and stays within a memory limit. No server or cluster is needed |
| Own labels instead of KKBox's | KKBox marks many users as churned who bought again within 30 days ([Analysis](../reports/kkbox_eda.md)) |
| One query for all features | Training, monthly predictions and the service cannot calculate them differently |
| Users without member data look like users with empty fields | The missing row itself reveals the outcome. It was probably removed later |
| Outcomes after a day with missing payments count as unknown | A missing payment makes loyal users look like churners. The preparation finds such days by itself ([Features](../reports/kkbox_features.md)) |
| PR-AUC as the main measure | Only about 4% of the users churn |
| LightGBM as the final model | Practically as good as CatBoost, but trained five times faster ([Comparison](../reports/kkbox_model_comparison.md)) |
| Starting settings instead of the tuned ones | They give better results on all rows ([Tuning](../reports/kkbox_tuning.md)) |
| Tuning on a part of the rows | All rows would take well over an hour longer. The best settings are checked on all rows, and the final model learns from all rows |
| Totals only in reports and in the dashboard | The rules of the competition do not allow passing the data on |

## Why the model was trained three times

The first final model reached a PR-AUC of only 0.390 on February 2017, although the same
kind of model had 0.576 on January. The search for the reason showed two things:

- **February is harder.** It has fewer obvious cases, such as users on a free trial or
  days with a mass of endings. Even a model that learns from one half of February reaches
  only 0.457 on the other half.
- **The training data had an error.** On 5 December 2016, about 15,000 automatic payments
  of one payment method are missing. The users who were due that day look like churners,
  but 98% of them paid again exactly 31 days later. They were more than a fifth of all
  churners in December, and the model learned this false pattern.

The preparation now looks for such days, and models do not learn from the users who were
due. The test month itself did not change.

| Version | Left out of the training | PR-AUC, February |
| --- | --- | --- |
| v1 | Nobody | 0.390 |
| v2 | 19,216 users whose membership ended that day | 0.404 |
| v3 | Also 1,679 users who pay one day before the end | 0.448 |

The results of v2 and v3 are not a completely fresh test, because the first result led to
the search. But the reason for each change is in the payments of the training months. The
second group was found with January, not with February.

## Every month in production

1. `python -m scripts.predict_kkbox` scores all users whose membership ends next month.
   The file with the results stays next to the KKBox data.
2. `python -m scripts.monitor_kkbox` compares these users with the training months.
3. When the outcomes of an earlier month are known, `python -m scripts.monitor_kkbox
   --month 2017-02` compares them with the predictions.

For February and March 2017, the report says "Investigate". Three changes cause this, and
all of them come from the calendar or the dataset, not from the behavior of the users:

- `member_days` and `transactions` grow every month, because the dataset starts in 2015.
- `days_left` cannot be above 28 in February.

The results on February are as good as expected, so there is no reason to retrain.

If the report asks for retraining, move the months in `configs/config.yaml` forward, then
run `scripts.prepare_kkbox` and `scripts.train_kkbox`. This saves a new version. To go
back, set `model_version` to the old one.

## Limits

- The model finds only some of the churners with automatic renewal. In January 2017, 78%
  of them cancelled after the day of the prediction, and until then they looked like loyal
  users. Two one-off tests on January looked for a way around this:
  - 19 more signals, such as price changes, the time since the last cancellation and finer
    listening trends, raised the PR-AUC only from 0.573 to 0.576. So they were left out.
  - A second calculation in the middle of the month raised it from 0.464 to 0.495 for the
    users who were still members then. The prediction service can do this for any day,
    with `as_of`. But most users who cancel lose their membership on the same day.
- The dataset ends in March 2017. The results show how well the model works one or two
  months after training, not years later.
- The first months of 2015 have no history before them, so the time as a member is too
  short for users who joined earlier.
- The cost and the success of an offer are assumptions, as for Telco.
