# Monitoring and retraining

A model gets worse when customers or the market change. This is how to notice it and
what to do about it. The steps are for Telco. KKBox works month by month, as described in
[KKBox](kkbox.md).

```text
service --> stored predictions --> monitoring report --> OK / Investigate / Retrain
                  ^                                                        |
          known outcomes                      new version, only if clearly better
```

## 1. The service remembers its predictions

Every prediction goes into a small database, `data/monitoring/telco.db`, together with
the customer data it is based on. The database is not committed to Git. It contains
customer data, so protect it and delete old entries when you no longer need them.

In Docker, the database needs a folder outside the container, or it is lost when the
container is removed. Run this from the project root:

```powershell
docker run -d --name cicpp-api --read-only --cap-drop ALL -p 127.0.0.1:8000:8000 -v "${PWD}/data/monitoring:/app/data/monitoring" cicpp-api:v1
```

## 2. Check the model regularly

```powershell
python -m scripts.monitor_telco
```

Once you know who churned, add a CSV file with the columns `customerID` and `Churn`
(Yes or No):

```powershell
python -m scripts.monitor_telco --outcomes outcomes.csv
```

The report compares the customers of the last 30 days with the training data, and the
predictions with the outcomes.

| Result | When | What to do |
| --- | --- | --- |
| OK | No large change | Nothing |
| Investigate | A feature or the predicted risk changed a lot | Find out why. The model may still be fine |
| Retrain | It separates churners clearly less well, or the predicted churn rate is clearly wrong | Retrain |

The exact limits are at the top of `monitoring/drift.py` and `monitoring/health.py`. For
"Retrain" the script ends with exit code 2, so that a scheduler such as the Windows Task
Scheduler can react to it.

**Keep a control group.** A successful offer keeps a customer who would have left, and
then the correct prediction looks wrong. To measure the model and the offers fairly, make
no offer to a small random group.

## 3. Retrain

```powershell
python -m scripts.retrain_telco
```

This trains with the original customers and the recent ones, and gives both groups the
same total weight. The new model is saved as a new version only if its predictions for
recent customers are clearly better. Restart the service to use it, or build a new Docker
image. To go back, set `model_version` in `configs/config.yaml` to the old version.

## Try it with simulated customers

There are no real production customers in this project. The simulation makes some up:

```powershell
python -m scripts.simulate_telco_traffic changed
```

```powershell
python -m scripts.monitor_telco --database data/monitoring/telco_simulated_changed.db --report reports/telco_monitoring_simulated_changed.md
```

```powershell
python -m scripts.retrain_telco --database data/monitoring/telco_simulated_changed.db --dry-run
```

In this made-up market, fiber gets more expensive and a competitor wins over many fiber
customers. The [report](../reports/telco_monitoring_simulated_changed.md) asks for
retraining, and the new model is clearly better. With `normal` instead of `changed`, the
[report](../reports/telco_monitoring_simulated_normal.md) says OK and the current model
stays.
