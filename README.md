# Customer Intelligence & Churn Prediction Platform

Predicts which customers are likely to leave, explains why, and shows for whom a retention
offer pays off. It covers the whole path from raw data to a monitored service.

It works with two datasets from two domains: a small one of a fictional telephone company
(Telco, made by IBM as an example), and a large one with real users of a music streaming
service (KKBox) with 392 million rows of listening data.

## Results

**Telco:** logistic regression, tested on 1,409 customers that were kept out of the
training.

| Measure | Result | For comparison |
| --- | --- | --- |
| PR-AUC | 0.666 | 0.265 by guessing |
| ROC-AUC | 0.848 | 0.5 by guessing |
| Churners among high-risk customers | 67% | 26.5% of all customers |
| Net benefit of offers, per 1,000 customers | $37,602 | $19,534 if everyone gets an offer |

**KKBox:** LightGBM, trained on October to December 2016 and tested on the 879,537 users
whose membership ended in February 2017.

| Measure | Result | For comparison |
| --- | --- | --- |
| PR-AUC | 0.448 | 0.040 by guessing |
| ROC-AUC | 0.877 | 0.5 by guessing |
| Churners among high-risk users | 69% | 4.0% of all users |
| Churners found in the 5% with the highest risk | 53% | 5% by guessing |
| Net benefit of offers, per 1,000 users | NT$3,264 | -NT$39,606 if everyone gets an offer |

- The first KKBox model reached only 0.390. The reason was a day with missing payments in
  the data, which made loyal users look like churners. The preparation now finds such
  days. As the test month was used three times, 0.448 can be slightly too good.
- The KKBox model misses many churners with automatic renewal, because most of them cancel
  only after the day of the prediction. The [KKBox guide](docs/kkbox.md) explains both.
- The benefits depend on assumptions about the offer, which you can change in
  `configs/config.yaml` or in the dashboard.

Details: [final Telco model](reports/telco_final_model.md) and
[final KKBox model](reports/kkbox_final_model.md).

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.verify_setup
```

Run every command from the project root, with the virtual environment active.

- If `py` does not find Python 3.12, install it from [python.org](https://www.python.org/).
  If you use [uv](https://docs.astral.sh/uv/), replace the first command with
  `uv venv --python 3.12 --seed .venv`.
- If PowerShell does not allow the second command, skip it and write
  `.\.venv\Scripts\python.exe` instead of `python` in every command.

## Quick start

Download the [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset, put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/raw/telco/`, and run:

```powershell
python -m scripts.validate_telco
python -m scripts.prepare_telco
python -m scripts.train_telco
python -m streamlit run dashboard/app.py
```

The dashboard shows the Telco customers of the test set, or your own in a CSV file. With
the KKBox model, it also shows totals for the KKBox users of the newest month. Without the
Telco dataset, it shows made-up customers. The trained Telco model is part of the
repository, so the last command also works on its own.

| Page | What it shows |
| --- | --- |
| Start | What the project does and how, and a customer to describe and try it with |
| Who to call | The best customers for a retention offer, as a list to download |
| All customers | Risk levels, the riskiest groups and what drives the risk |
| One customer | The risk of one customer, with the reasons |
| Can you trust it? | Results of the final test |

## All steps for Telco

| Command | What it does | Report |
| --- | --- | --- |
| `python -m scripts.validate_telco` | Checks the raw data | [Validation](reports/telco_data_validation.md) |
| `python -m scripts.telco_eda` | Explores churn patterns and draws charts | [Analysis](reports/telco_eda.md) |
| `python -m scripts.prepare_telco` | Cleans the data and creates the splits | [Preprocessing](reports/telco_preprocessing.md) |
| `python -m scripts.compare_telco_features` | Tests which features help | [Features](reports/telco_feature_engineering.md) |
| `python -m scripts.compare_telco_models` | Compares seven algorithms | [Models](reports/telco_model_comparison.md) |
| `python -m scripts.tune_telco_models` | Tunes the best models with Optuna | [Tuning](reports/telco_tuning.md) |
| `python -m scripts.evaluate_telco_models` | Checks probabilities, costs and errors | [Evaluation](reports/telco_evaluation.md) |
| `python -m scripts.explain_telco_model` | Explains what drives the predictions | [Explanations](reports/telco_explanations.md) |
| `python -m scripts.train_telco` | Tests the final model and saves it | [Final model](reports/telco_final_model.md) |
| `python -m scripts.predict_telco customers.csv` | Scores a file with customers | |
| `python -m scripts.monitor_telco` | Checks the model in production | [Example](reports/telco_monitoring_simulated_changed.md) |
| `python -m scripts.retrain_telco` | Trains a new version and keeps it if it is better | |

To look at the recorded experiments, run
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## All steps for KKBox

KKBox is large: the ZIP file has 9 GB. So `configs/config.yaml` stores it in
`D:/CICPP_data/kkbox`. Create that folder with `raw` and `processed` inside it, or change
the two paths. Then sign in to Kaggle, accept the competition rules, put the ZIP file from
"Download All" in `raw`, and run:

| Command | What it does | Report |
| --- | --- | --- |
| `python -m scripts.import_kkbox` | Unpacks the files and converts them to Parquet | |
| `python -m scripts.validate_kkbox` | Checks the tables | [Validation](reports/kkbox_data_validation.md) |
| `python -m scripts.kkbox_eda` | Analyzes who leaves, and checks KKBox's own labels | [Analysis](reports/kkbox_eda.md) |
| `python -m scripts.prepare_kkbox` | Calculates the features and outcomes of every month | [Features](reports/kkbox_features.md) |
| `python -m scripts.compare_kkbox_models` | Compares six algorithms on a later month | [Models](reports/kkbox_model_comparison.md) |
| `python -m scripts.tune_kkbox_models` | Tunes the best two with Optuna | [Tuning](reports/kkbox_tuning.md) |
| `python -m scripts.train_kkbox` | Tests the final model and saves it | [Final model](reports/kkbox_final_model.md) |
| `python -m scripts.explain_kkbox_model` | Explains what drives the predictions | [Explanations](reports/kkbox_explanations.md) |
| `python -m scripts.predict_kkbox` | Scores all users of the newest month | |
| `python -m scripts.monitor_kkbox` | Compares these users with the training | [Monitoring](reports/kkbox_monitoring_2017-03.md) |

The rules of the competition do not allow passing the data on, so all reports contain
totals only.

## Prediction service

```powershell
python -m uvicorn api.main:app --port 8000
```

| Request | What it returns |
| --- | --- |
| `GET /health` | Whether the service is ready |
| `GET /model` | The model version and its test results |
| `POST /predict` | Risk, decision and reasons for one customer |
| `POST /predict/batch` | The same for up to 1,000 customers |
| `GET /kkbox/model` | The KKBox model version and its test results |
| `POST /kkbox/predict` | Risk, decision and reasons for one KKBox user |

## Guides

- [Architecture](docs/architecture.md): how the parts work together, and why
- [KKBox](docs/kkbox.md): the workflow for the large dataset, month by month
- [Usage](docs/usage.md): examples for the service and for Python
- [Deployment](docs/deployment.md): the dashboard on Streamlit Community Cloud, and the
  service in Docker
- [Monitoring](docs/monitoring.md): checking and retraining the model

## Tests

```powershell
python -m pytest
```

The tests use made-up customers, so they need no dataset. They cover the single parts, the
service, the dashboard, and the whole path from raw data to monitoring. To skip the slow
end-to-end tests, add
`--ignore=tests/test_workflow.py --ignore=tests/test_kkbox_workflow.py`.

## Datasets

| Dataset | Used for |
| --- | --- |
| [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Building and validating the full workflow on a small dataset |
| [KKBox Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge) | Large-scale, time-based churn modelling |

The two datasets are never combined, and neither is stored in this repository. Download
them from Kaggle under their own terms.

## Structure

| Folder | Contents |
| --- | --- |
| `scripts/` | Executable workflows |
| `src/` | Reusable modules |
| `api/` | Prediction service |
| `dashboard/` | Dashboard for business users |
| `online/` | Start file and packages of the public dashboard |
| `monitoring/` | Drift, stored predictions and health checks |
| `configs/` | Settings, kept separate from code |
| `data/` | Raw and processed data (not committed) |
| `models/` | Saved model versions (only the Telco model of the public dashboard is committed) |
| `reports/` | Generated reports, figures and metrics |
| `docs/` | Guides |
| `tests/` | Automated tests |
