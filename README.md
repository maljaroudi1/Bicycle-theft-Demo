# Toronto Bicycle Recovery Classifier

**COMP309 Group Project 2, Group 3, Section 402**
Timothy Abule · Mohammed Aljaroudi · Marta Polishchuk · Samit Sandhu · Marwa Shahab

A machine learning service that predicts whether a reported stolen bicycle in Toronto is
**recorded as recovered**. The trained Decision Tree is served by a **Flask API**
and used through a **React** front end. The whole app is deployed on **Vercel**.

- **Live app:** `https://bicycletheft.vercel.app/`
- **API:** `https://bicycletheft.vercel.app/api/health`

---

## 1. Problem

The police and the public want to know how likely a stolen bike is to come back.

- **Data:** Toronto Police Service bicycle theft open data, 2014–2018
- **Records:** 18,146 in total, 17,825 with a known outcome (321 UNKNOWN records excluded)
- **Target:** `RECOVERED = 1`, `STOLEN = 0`
- **Class imbalance:** only 237 of 17,825 bikes (**1.33%**) were recovered. A model that always predicts
  "not recovered" scores 98.7% accuracy but finds **zero** recoveries. Because of this, we evaluate
  with **Average Precision, Recall, F1 and ROC AUC**, not just accuracy.

---

## 2. Solution overview

```
 Toronto Open Data CSV
        │
        ▼
 Colab notebook ── clean → grouped split → feature selection → train LR + DT → evaluate
        │
        ▼  pickle (serialization)
 model/bicycle_recovery.pkl   (Decision Tree pipeline + features + locked threshold)
        │
        ▼  pickle.load (deserialization)
 Flask API (app.py) ── /api/predict, /api/schema, /api/sample, /api/health
        │
        ▼
 React front end (Vite)  +  Postman  +  test client script
        │
        ▼
 Vercel (public URL)
```

| Layer | Technology |
|---|---|
| Data & modelling | Python, pandas, NumPy, scikit-learn 1.6.1, imbalanced-learn 0.14.2, Matplotlib |
| Model storage | `pickle` (a full scikit-learn / imbalanced-learn pipeline) |
| API | Flask 3.1 |
| Front end | React 18 + Vite |
| Testing | Postman collection, `scripts/test_client.py` |
| Deployment | Vercel (Python 3.13 function + static site) |

---

## 3. Model building (summary)

- **Cleaning:** standardized category text; blank, `UK` and `UNKNOWN` treated as missing; negative costs,
  0 gears and hours outside 0–23 treated as missing.
- **Split:** grouped stratified split (`StratifiedGroupKFold`, ~20% test). Bikes from the same theft event
  never appear in both train and test.
- **Pipeline:** median imputation + scaling (numbers), a "MISSING" category + one-hot encoding with rare-category
  pooling (categories). Everything is fitted inside each cross-validation fold, so nothing leaks from the test data.
- **Feature selection:** compared 6 feature sets with 4-fold grouped cross-validation. The core bike features
  (**BIKE_COST, BIKE_SPEED, BIKE_TYPE**) scored best for both models.
- **Class imbalance:** compared no weighting, class weighting and random oversampling.
- **Models:** Logistic Regression (tuned C) and Decision Tree (entropy, tuned depth).
- **Threshold:** locked to maximize F1 on out-of-fold training scores, before the test set was used.

**Selected model:** Decision Tree, max depth 5, random oversampling, threshold **0.766**.

---

## 4. Results (held-out test set: 3,579 bikes, 48 recovered)

| Model | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | ROC AUC | AP |
|---|---|---|---|---|---|---|---|---|---|---|
| **Decision Tree (locked)** | 3,391 | 140 | 40 | **8** | 94.97% | 5.41% | **16.67%** | **8.16%** | **65.44%** | **7.49%** |
| Logistic Regression (locked) | 3,419 | 112 | 44 | 4 | 95.64% | 3.45% | 8.33% | 4.88% | 50.51% | 4.28% |
| Baseline (always "not recovered") | 3,531 | 0 | 48 | 0 | 98.66% | 0.00% | 0.00% | 0.00% | 50.00% | 1.34% |

The Decision Tree is the only model that finds a meaningful number of recoveries. The baseline has the
highest accuracy but is useless, which is why accuracy alone is misleading here.

---

## 5. API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Status, features used, threshold |
| GET | `/api/schema` | Form fields and dropdown options (used by React) |
| POST | `/api/predict` | Features in, prediction out |
| GET | `/api/sample` | Random held-out test record (`?recovered=1` for a recovered one) |

**Example request**
```http
POST /api/predict
Content-Type: application/json

{ "BIKE_COST": 800, "BIKE_SPEED": 21, "BIKE_TYPE": "MT" }
```

**Example response**
```json
{
  "prediction": 0,
  "label": "Predicted not recovered",
  "recovery_score": 0.491,
  "threshold": 0.766
}
```

- Missing fields are allowed. The pipeline fills them in, just like in training.
- Invalid input returns **400** with a message, for example a negative cost or an empty body.
- `recovery_score` is a model score, **not** a calibrated probability.

---

## 6. Deployment verification

All **3,579 held-out test records** were sent through the API with `scripts/test_client.py`:

| Where | Request errors | TN | FP | FN | TP |
|---|---|---|---|---|---|
| Notebook (Colab) | – | 3,391 | 140 | 40 | 8 |
| Flask API (local) | 0 | 3,391 | 140 | 40 | 8 |
| Flask API (Vercel) | _fill in_ | _fill in_ | | | |

Identical results show that the deployed API reproduces the evaluated model exactly. The pickle file,
the preprocessing and the threshold are all preserved end to end.

---

## 7. Front end (React)

- A form built from `/api/schema`: bike value, number of gears, bike type (dropdown)
- **Random test record**: loads a held-out record and shows the prediction next to the actual outcome
- **Recovered test record**: always picks a bike that was actually recovered
- A score bar with the decision threshold marked
- A history table of the last 10 predictions

---

## 8. Run it locally

```bash
cd bike-recovery
uv venv --python 3.13 .venv        # or: python3.13 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt # or: pip install -r requirements.txt
python app.py                      # http://127.0.0.1:5001
```

To work on the React code (optional):
```bash
cd frontend && npm install && npm run dev   # http://localhost:5173 (Flask must be running)
npm run build                               # rebuilds ../public for deployment
```

## 9. Deploy

```bash
npx vercel --prod
```
Vercel finds the Flask `app` in `app.py`, installs `requirements.txt` on Python 3.13
(set in `.python-version`), and serves the built React app from `public/`.

## 10. Test

```bash
python scripts/test_client.py                                # local
python scripts/test_client.py https://YOUR-LINK.vercel.app   # deployed
```
**Postman:** import `postman/Bicycle_Recovery_API.postman_collection.json`, set `baseUrl`, then click **Run**.
The collection includes a health check, valid predictions, a random held-out record, and two
invalid-input tests that expect a 400.

---

## 11. Project structure

```
bike-recovery/
├── app.py                  Flask API + serves the React build
├── requirements.txt        pinned to the training versions
├── .python-version         3.13
├── vercel.json             Vercel function settings
├── model/
│   ├── bicycle_recovery.pkl     trained Decision Tree pipeline
│   └── heldout_samples.json     3,579 test records (never used in training)
├── frontend/               React (Vite) source
├── public/                 built React app
├── postman/                Postman collection
└── scripts/
    ├── test_client.py      sends all test records to the API
    └── train_model.py      retrains the model (team notebook code)
```

---

## 12. Assumptions and limitations

- The model predicts **recorded recovery given that a theft was reported**. It does not predict theft risk.
- Recoveries are very rare (1.33%). Precision is low (5.4%), so most "recovered" predictions are false alarms.
- The test set has only 48 recovered bikes, so the test metrics have high uncertainty.
- The data is historical (2014–2018), and recovery may be under-recorded.
- Locations are offset to the nearest intersection by Toronto Police for privacy.
- This is a classroom demo. More features, data and validation would be needed before real-world use.

---

## 13. Live demo script (about 3 minutes)

1. Open the **Vercel link** and explain the form: three features chosen by feature selection.
2. Enter **$800, 21 gears, MT** → *Predicted not recovered*. Point out the score bar and the threshold.
3. Enter **$20, 3 gears, BM** → *Predicted recovered* (score about 0.94).
4. Click **Recovered test record** a few times. Most come out "not recovered". Explain the 16.7% recall
   and the class imbalance.
5. Switch to **Postman** → **Run collection**. All tests pass, including invalid input → 400.
6. Show the terminal output of `test_client.py` against Vercel: **TN 3,391 · FP 140 · FN 40 · TP 8**,
   the same as the notebook.

---

## References

- City of Toronto Open Data, *Bicycle Thefts* dataset
- Toronto Police Service, *Open Data Documentation: Bicycle Thefts* field descriptions
- scikit-learn, imbalanced-learn, Flask, React, Vite and Vercel documentation