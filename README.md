# NYC Airbnb Room Type Predictor

An end-to-end machine learning web application that predicts an NYC Airbnb listing's **`room_type`** — **`Entire home/apt`**, **`Private room`**, or **`Shared room`** — along with class probabilities, using listing location, pricing, availability, host listing count, and review activity.

---

## Architecture

```text
Kaggle AB_NYC_2019.csv (48,895 rows, 16 columns)
        │
        ▼
nyc_airbnb_room_type_classification.ipynb
        │
        ▼
Model_Pipeline.pkl (ColumnTransformer + tuned RandomForestClassifier, ~37.7 MB)
        │
        ▼
main.py (FastAPI + Pydantic)
GET /  |  POST /predict
        ▲
        │ fetch JSON
index.html + style.css + script.js (Web UI)
```

---

## Repository Structure

| Path | Description |
| --- | --- |
| `nyc_airbnb_room_type_classification.ipynb` | Full ML workflow: Kaggle dataset download, EDA, cleaning, outlier clipping, stratified split, `ColumnTransformer` preprocessing, 4-model CV comparison, `RandomizedSearchCV` tuning, evaluation, and pipeline export. |
| `Model_Pipeline.pkl` | Compressed `joblib` artifact (`compress=3`, ~37.7 MB) containing the full preprocessing + tuned `RandomForestClassifier` pipeline. |
| `main.py` | FastAPI backend serving `GET /` and `POST /predict` with Pydantic input validation and permissive CORS (`allow_origins=["*"]`). |
| `requirements.txt` | Pinned Python dependencies (`fastapi==0.115.6`, `uvicorn[standard]==0.34.0`, `pydantic==2.10.4`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `joblib==1.4.2`). |
| `runtime.txt` | Python runtime pin for deployment (`python-3.12.7`). |
| `index.html` | Single-page frontend UI (*Room Type Predictor · NYC Airbnb*) with a 10-field listing form, preset example loader, and result panel. |
| `style.css` | Dark skyline theme and responsive layout using Space Grotesk, Inter, and JetBrains Mono fonts. |
| `script.js` | Frontend logic: ambient skyline lights, preset examples (Midtown, Bedford-Stuyvesant, Flushing), API health check, `POST /predict` calls, building visualization, and animated probability bars. |
| `the_build_line_guide.html` | Companion visual guide (*The Build Line — From Data to Deployed*). |
| `__pycache__/` | Committed Python bytecode cache (`main.cpython-312.pyc`). |

---

## Dataset Overview

- **Source:** [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) (`AB_NYC_2019.csv`, downloaded in the notebook via `kagglehub`; not committed to the repo).
- **Shape:** `48,895` rows × `16` columns.
- **Target:** `room_type` — 3 imbalanced classes: `Entire home/apt`, `Private room`, `Shared room` (minority).
- **Missing values found in raw CSV:** `name` (`16`), `host_name` (`21`), `last_review` (`10,052`), `reviews_per_month` (`10,052`).

| Input Feature | Type | API Validation (`Features`) | Raw CSV Notes |
| --- | --- | --- | --- |
| `latitude` | `float` | `-90` to `90` | `40.4998` – `40.9131` |
| `longitude` | `float` | `-180` to `180` | `-74.2444` – `-73.7130` |
| `neighbourhood_group` | `str` | non-empty (`min_length=1`) | 5 NYC boroughs (`Manhattan`, `Brooklyn`, `Queens`, `Bronx`, `Staten Island`) |
| `neighbourhood` | `str` | non-empty (`min_length=1`) | Specific NYC neighbourhood |
| `price` | `float` | `> 0` | Raw `0` – `10,000` (clipped at 99th percentile in training) |
| `minimum_nights` | `int` | `1` to `365` | Raw `1` – `1,250` (clipped at 99th percentile in training) |
| `number_of_reviews` | `int` | `>= 0` | `0` – `629` |
| `reviews_per_month` | `float` | `>= 0` | `NaN` filled with `0`; max `58.50` |
| `calculated_host_listings_count` | `int` | `>= 0` | `1` – `327` |
| `availability_365` | `int` | `0` to `365` | `0` – `365` |

---

## Machine Learning Pipeline (`nyc_airbnb_room_type_classification.ipynb`)

1. **Data Cleaning**
   - Drops non-feature / identifier columns: `id`, `name`, `host_id`, `host_name`, `last_review`.
   - Fills missing `reviews_per_month` with `0`.
   - Clips upper outliers of `price` and `minimum_nights` at the 99th percentile (`quantile(0.99)`).
2. **Train / Test Split**
   - Stratified split: `train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)` (67% train / 33% test).
3. **Preprocessing (`ColumnTransformer`)**
   - **Numeric (8 features):** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical (`neighbourhood_group`, `neighbourhood`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
4. **Cross-Validation Comparison (3-fold CV on training set)**

| Model | Class Weight | CV Accuracy | CV Macro-F1 |
| --- | --- | :---: | :---: |
| Logistic Regression | `balanced` | `0.659` | `0.522` |
| Decision Tree | `balanced` | `0.782` | `0.647` |
| **Random Forest** *(selected)* | `balanced` | **`0.851`** | **`0.715`** |
| Gradient Boosting | *(default)* | `0.850` | `0.705` |

   *Macro-F1 is prioritized alongside accuracy because `Shared room` is a minority class.*

5. **Hyperparameter Tuning (`RandomizedSearchCV`)**
   - Estimator: `Pipeline([preprocessor, RandomForestClassifier(class_weight="balanced")])`
   - Search space: `n_estimators` `[100, 150, 200, 300]`, `max_depth` `[8, 12, 15, 20, None]`, `min_samples_split` `[2, 5, 10]`
   - Settings: `n_iter=10`, `cv=3`, `scoring="f1_macro"`, `random_state=42`
   - Best params: `n_estimators=200`, `min_samples_split=10`, `max_depth=None`
   - Best CV Macro-F1: **`0.7300`**
6. **Held-Out Test Set Evaluation (33% split)**
   - **Accuracy:** `0.8559`
   - **Macro-F1:** `0.7410`
7. **Artifact Export**
   - Saved with `joblib.dump(best_pipeline, "Model_Pipeline.pkl", compress=3)`.

---

## API Reference (`main.py`)

### `GET /`

Simple health/greeting endpoint checked by the frontend on page load.

```json
"Hello Guyss"
```

### `POST /predict`

Validates 10 listing fields via the `Features` Pydantic model and returns the predicted class plus class probabilities (`model.predict_proba` order matches `model.classes_`: `["Entire home/apt", "Private room", "Shared room"]`).

**Example `curl`:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 40.7484,
    "longitude": -73.9857,
    "price": 120,
    "minimum_nights": 2,
    "number_of_reviews": 84,
    "reviews_per_month": 2.3,
    "calculated_host_listings_count": 1,
    "availability_365": 210,
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Midtown"
  }'
```

**Response shape (`200 OK`):**

```json
{
  "Predicted_room_type": "Entire home/apt",
  "Probability": [0.72, 0.26, 0.02]
}
```

*(Example probabilities shown for illustration of response format.)*

Interactive API documentation is automatically available at `/docs` (Swagger UI) and `/redoc`.

---

## Running Locally

### 1. Install Dependencies

Recommended runtime from `runtime.txt`: **Python `3.12.7`**.

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend

```bash
uvicorn main:app --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive docs: `http://127.0.0.1:8000/docs`

### 3. Open the Frontend

By default, `script.js` points to the deployed Render service:

```js
const API_BASE_URL = "https://nyc-airbnb-room-type-predictor.onrender.com";
```

To test against your local server, temporarily set `API_BASE_URL` in `script.js` to `"http://127.0.0.1:8000"`, then open `index.html` in a browser (or serve it with `python -m http.server`).

---

## Notes & Known Quirks

- **CSS selector mismatch:** `style.css` line 510 targets `.building.lit .win`, while `script.js` line 211 adds `.lit` to each individual `.win` element (`w.classList.add("lit")`). Changing the selector to `.building .win.lit` enables the individual lit-window amber highlight.
- **Notebook markdown vs. executed code:**
  - Cell 28 describes a 20% test holdout, while cell 29 executes `test_size=0.33` (67/33 split).
  - The overview in cell 0 lists baseline and feature importance sections that are not present as executed cells in the notebook.
- **Outlier clipping scope:** `price` and `minimum_nights` are clipped at the 99th percentile on `df_clean` before the train/test split rather than inside the saved pipeline; `main.py` passes raw Pydantic-validated inputs to `Model_Pipeline.pkl`.
- **Pydantic v2 API:** `main.py` calls `features.dict()` (still supported in `pydantic==2.10.4`, deprecated in favor of `model_dump()`).
- **Tracked bytecode:** `__pycache__/main.cpython-312.pyc` is committed to the repository.

---

## Contributors & Credits

- **Original Project Author:** [tanishq-latent](https://github.com/tanishq-latent) — ML model, FastAPI backend, frontend, and original commit history ([tanishq-latent/NYC-Airbnb-Room-Type-Predictor](https://github.com/tanishq-latent/NYC-Airbnb-Room-Type-Predictor)).
- **Documentation & Maintenance:** [Rahul Kumar (@jkrahu2005)](https://github.com/jkrahu2005) — comprehensive `README.md` documentation and repository maintenance.
