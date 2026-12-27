# Customer Intelligence & Churn Prediction Platform

An end-to-end machine learning system that predicts customer churn and turns the
predictions into retention insights. Work in progress: Phase 14 (dashboard).

## Datasets

| Dataset | Used for |
| --- | --- |
| [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Building and validating the full workflow on a small dataset |
| [KKBox Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge) | Large-scale, time-based churn modelling |

The two datasets are never combined, and neither is stored in this repository.
Download them from Kaggle under their own terms.

Put `WA_Fn-UseC_-Telco-Customer-Churn.csv` directly in `data/raw/telco/`, then run the
Telco steps in order:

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
| `python -m scripts.train_telco` | Tests the final model once and saves it | [Final model](reports/telco_final_model.md) |
| `python -m scripts.predict_telco customers.csv` | Scores a file with customers | |
| `python -m scripts.monitor_telco` | Checks the model in production | [Example](reports/telco_monitoring_simulated_changed.md) |
| `python -m scripts.retrain_telco` | Trains a new version and keeps it if it is better | |

To explore the results, open the dashboard. It shows the customers of the test set, or
your own in a CSV file:

```powershell
python -m streamlit run dashboard/app.py
```

| Page | What it shows |
| --- | --- |
| Overview | Risk levels, the riskiest groups and what drives the risk |
| Who to contact | The best customers for a retention offer, as a list to download |
| Customer | The risk of one customer, with the reasons |
| Model quality | Results on customers who were kept out of the training |

To start the prediction service, run this and open <http://127.0.0.1:8000/docs>:

```powershell
python -m uvicorn api.main:app --port 8000
```

| Request | What it returns |
| --- | --- |
| `GET /health` | Whether the service is ready |
| `GET /model` | The model version and its test results |
| `POST /predict` | Risk, decision and reasons for one customer |
| `POST /predict/batch` | The same for up to 1,000 customers |

To run the service in Docker, see [Deployment](docs/deployment.md). To check the model
in production and retrain it, see [Monitoring](docs/monitoring.md).

KKBox is large, so `configs/config.yaml` stores it in `D:/CICPP_data/kkbox`.
Create that folder with `raw` and `processed` inside it, or change the two paths.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m scripts.verify_setup
```

Run every script from the project root as a module (`python -m scripts.<name>`),
so that `src` can be imported. Run the tests with `python -m pytest`.

## Structure

| Folder | Contents |
| --- | --- |
| `scripts/` | Executable workflows |
| `src/` | Reusable modules |
| `configs/` | Settings, kept separate from code |
| `data/` | Raw and processed data (not committed) |
| `models/` | Saved model artifacts (not committed) |
| `reports/` | Generated figures and metrics |
| `api/` | Prediction service |
| `dashboard/` | Dashboard for business users |
| `docs/` | Guides |
| `monitoring/` | Production monitoring |
| `tests/` | Automated tests |
