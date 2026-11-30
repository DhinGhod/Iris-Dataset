# Iris Classification & Evaluation Web App (Vercel-Ready Flask App)

End-to-end Iris species classification using `sklearn.datasets.load_iris`, comprehensive multi-class evaluation metrics, and an interactive **Flask** web app configured for **Vercel** serverless deployment.

## Project Structure

- `iris_pipeline.py` — Loads `load_iris()`, benchmarks 4 standardized `scikit-learn` classifiers (`Logistic Regression`, `Support Vector Machine (RBF)`, `Random Forest`, `K-Nearest Neighbors`), computes test + 5-fold stratified CV metrics, and saves `artifacts/iris_model.joblib` & `artifacts/metrics.json` (with automatic in-memory fallback on read-only serverless filesystems).
- `app.py` + `templates/index.html` — Flask WSGI web app (`app` entrypoint) with interactive dashboard UI and JSON REST API (`/health`, `/api/metrics`, `/api/predict`).
- `vercel.json` — Routes incoming traffic to the Flask serverless function (`app.py`).
- `requirements.txt` — Lean runtime dependencies (`Flask`, `scikit-learn`, `numpy`, `joblib`) sized for Vercel Serverless Functions.
- `tests/test_iris_app.py` — Automated verification tests for metrics and Flask API endpoints.

## Run Locally

1. (Optional) Re-train & regenerate metrics artifacts:
   ```bash
   python iris_pipeline.py
   ```
2. Run the Flask web app locally:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000`
3. Or emulate Vercel locally with Vercel CLI:
   ```bash
   vercel dev
   ```

## Deploy to Vercel

1. Push this directory to a GitHub/GitLab/Bitbucket repository (or deploy directly with `vercel` CLI from inside `iris-classifier/`).
2. Import the repository in Vercel and deploy — Vercel detects `app.py`, `requirements.txt`, and `vercel.json` automatically.
