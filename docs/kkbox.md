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
| February 2017 | Final model: test, used once |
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
| PR-AUC as the main measure | Only about 4% of the users churn |
| LightGBM as the final model | Practically as good as CatBoost, but trained five times faster ([Comparison](../reports/kkbox_model_comparison.md)) |
| Starting settings instead of the tuned ones | They are better on all rows. Tuning only confirmed them ([Tuning](../reports/kkbox_tuning.md)) |
| Tuning on a part of the rows | All rows would take well over an hour longer. The best settings are checked on all rows, and the final model learns from all rows |
| Totals only in reports and in the dashboard | The rules of the competition do not allow passing the data on |

## Every month in production

1. `python -m scripts.predict_kkbox` scores all users whose membership ends next month.
   The file with the results stays next to the KKBox data.
2. `python -m scripts.monitor_kkbox` compares these users with the training months.
3. When the outcomes of an earlier month are known, `python -m scripts.monitor_kkbox
   --month 2017-02` compares them with the predictions.

If the report asks for retraining, move the months in `configs/config.yaml` forward, then
run `scripts.prepare_kkbox` and `scripts.train_kkbox`. This saves a new version. To go
back, set `model_version` to the old one.

## Limits

- The dataset ends in March 2017. The results show how well the model works one or two
  months after training, not years later.
- The first months of 2015 have no history before them, so the time as a member is too
  short for users who joined earlier.
- The cost and the success of an offer are assumptions, as for Telco.
