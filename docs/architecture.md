# Architecture

How the parts of the project work together, and why they are built this way.

This page describes the Telco workflow and the shared parts. [KKBox](kkbox.md) has its own
page.

## From raw data to a decision

```mermaid
flowchart LR
    raw[Raw CSV] --> check[Validation] --> clean[Cleaning and splits]
    clean --> train[Training and test] --> store[(Model versions)]
    store --> predictor[TelcoPredictor]
    predictor --> batch[Batch script]
    predictor --> api[Prediction service]
    predictor --> dashboard[Dashboard]
    api --> log[(Stored predictions)]
    outcomes[Known outcomes] --> log
    log --> monitor[Monitoring report]
    monitor -- if needed --> retrain[Retraining] --> store
```

1. **Validation** (`src/data/telco.py`) checks columns, values and contradictions, and
   stops if anything is wrong.
2. **Cleaning and splits** (`src/data/telco_cleaning.py`, `src/data/splitting.py`) create
   training, validation and test sets with the same churn rate.
3. **Training** (`scripts/train_telco.py`) fits the preprocessing and the model together,
   as one pipeline. It saves them as a numbered version with test results, settings, the
   Git commit and a checksum.
4. **Prediction** (`src/models/telco_predictor.py`) turns raw customers into a risk, a
   decision and reasons.
5. **Monitoring** (`monitoring/`) compares recent customers and outcomes with the training.

## Folders

| Folder | Role | May import from |
| --- | --- | --- |
| `src/data`, `src/features` | Loading, checks, cleaning, features | `src` |
| `src/models` | Models, tuning, explanations, decisions, model versions | `src` |
| `src/evaluation` | Metrics, cross-validation, comparisons | `src` |
| `src/utils` | Settings, logging, charts, experiment tracking | `src` |
| `monitoring` | Drift, stored predictions, health check | `src` |
| `api`, `dashboard` | The two ways to use the model | `src`, `monitoring` |
| `scripts` | One file per workflow step, without reusable code | everything |

Files with `telco` or `kkbox` in the name belong to one dataset. The other files in `src`
and `monitoring` are shared and can be reused for another churn dataset.

## Decisions and their reasons

| Decision | Reason |
| --- | --- |
| Logistic regression as the final model | As good as the tuned boosted trees, with realistic risks and exact explanations ([Tuning](../reports/telco_tuning.md), [Evaluation](../reports/telco_evaluation.md)) |
| PR-AUC as the main measure | Only about 27% of customers churn, so accuracy looks good even for a useless model |
| No class weights or resampling | They raise recall, but make the risks too high. The decision rule needs realistic risks |
| Contact customers by expected benefit | A fixed risk limit ignores that customers pay different bills |
| One predictor for the script, the API and the dashboard | The same customer gets the same answer everywhere |
| Preprocessing inside the saved model | Nothing can be prepared differently in production than in training |
| The test set never decides anything | Choosing a model with it would make the result look too good |
| SQLite for stored predictions | Enough for one service, and needs no extra server |

## Protection against data leakage

- The data is split before anything is learned from it. Averages and scales come from the
  training part only, also inside cross-validation. Only the first exploration looked at
  all customers, before the split.
- Tuned settings are compared on other folds than those used for tuning.
- In monitoring, an outcome counts only if it was recorded after the prediction.

## Limits

- The Telco dataset is a snapshot without dates. The tests cannot show how well the model
  works for later customers, which is why monitoring matters.
- The model finds patterns, not causes. Only an experiment with a control group shows
  whether an offer works.
- Cost, success rate and duration of the offer are assumptions in `configs/config.yaml`.
- The service has one key for all callers. It does not limit how often they call or tell
  them apart. That needs an API gateway in front of it.
