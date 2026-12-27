# Using the prediction service

Start the service from the project root:

```powershell
python -m uvicorn api.main:app --port 8000
```

<http://127.0.0.1:8000/docs> shows every field and lets you try out requests.

On your own computer, the service needs no key. The online version does. Then add this to
every request, with the key in the variable `CICPP_API_KEY`:

```powershell
-Headers @{ "X-API-Key" = $env:CICPP_API_KEY }
```

## One customer

From PowerShell:

```powershell
$customer = @{
    customerID = "0001-AAAAA"; gender = "Female"; SeniorCitizen = 0
    Partner = "No"; Dependents = "No"; tenure = 2
    PhoneService = "Yes"; MultipleLines = "No"; InternetService = "Fiber optic"
    OnlineSecurity = "No"; OnlineBackup = "No"; DeviceProtection = "No"
    TechSupport = "No"; StreamingTV = "No"; StreamingMovies = "No"
    Contract = "Month-to-month"; PaperlessBilling = "Yes"
    PaymentMethod = "Electronic check"; MonthlyCharges = 70.7; TotalCharges = 151.65
}
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post `
    -ContentType "application/json" -Body ($customer | ConvertTo-Json)
```

The answer:

```json
{
  "customerID": "0001-AAAAA",
  "churn_risk": 0.7512,
  "risk_level": "High",
  "expected_benefit": 141.18,
  "contact": true,
  "reasons": [
    {"feature": "tenure", "value": 2, "direction": "raises risk", "effect": 1.347},
    {"feature": "InternetService", "value": "Fiber optic", "direction": "raises risk", "effect": 0.639},
    {"feature": "Contract", "value": "Month-to-month", "direction": "raises risk", "effect": 0.542}
  ],
  "model_version": "v1"
}
```

| Field | Meaning |
| --- | --- |
| `churn_risk` | Probability that the customer leaves |
| `risk_level` | High from 50%, Medium from 25%, otherwise Low |
| `expected_benefit` | Average gain from a retention offer, in dollars, after its cost |
| `contact` | Whether the offer is worth it (`expected_benefit` above 0) |
| `reasons` | The features that move the risk the most, compared with the average customer |

## One KKBox user

`POST /kkbox/predict` takes the raw history of a user: the transactions, the days with
listening and the member data. The service calculates the features itself, so they cannot
differ from the training. <http://127.0.0.1:8000/docs> has a complete example.

`as_of` is the day of the prediction. Everything after it is ignored. The membership must
end within the 31 days after it, because the model has only learned from such users.

Without a KKBox model, these requests return the status 503, and Telco still works.

## Many customers

`POST /predict/batch` takes up to 1,000 customers at once, which is much faster than
single requests:

```json
{"customers": [{"customerID": "0001-AAAAA", "...": "..."}]}
```

For a CSV file you do not need the service:

```powershell
python -m scripts.predict_telco customers.csv --output predictions.csv
```

For all KKBox users of a month, use `python -m scripts.predict_kkbox`.

## Errors

| Status | Meaning |
| --- | --- |
| 422 | A value is missing, not allowed or contradicts another one. The answer names the field, but does not repeat the value |
| 500 | An unexpected problem. The log of the service has the details |
| 503 | There is no KKBox model in this service |

## From Python

```python
from src.data.telco import load_raw_telco
from src.models.telco_predictor import load_telco_predictor
from src.utils.config import load_config

predictor = load_telco_predictor(load_config(), "latest")
for customer in predictor.predict(load_raw_telco("customers.csv")):
    print(customer.customer_id, customer.churn_risk, customer.contact)
```
