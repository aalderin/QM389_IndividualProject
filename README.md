# ViralIQ — deployment guide

## Deploy
1. Extract the ZIP. Create a GitHub repository (for example `ViralIQ`). Upload the **contents** of the extracted directory to the repository root, not the ZIP itself. Keep all CSV, PNG, JSON and joblib files next to `app.py`. The optional `.streamlit/config.toml` sets the visual theme; create this path manually in GitHub if your upload skips hidden folders.
2. Sign into https://share.streamlit.io/ and connect GitHub. Create a new app from the repository, select its branch (usually `main`), and set the main file path to `app.py`. In advanced settings choose Python 3.12 if available. Deploy. No secrets or API keys are needed.
3. Open the deployed URL. Make it accessible to the instructor and verify in a private/incognito window before submitting. Follow the dataset source's redistribution terms before making the repository public.

## Acceptance checks
- Data Explorer: default totals 12,000 videos, 20% viral, 15 categories; change filters, then clear them to test empty-state handling.
- Virality Predictor: use both models, change category and thumbnail, check cutoffs 25% and 26%; verify the full model warning.
- Strategy Simulator: compare identical inputs (zero difference), then change category; test holding subscriber count constant in full mode.
- Model Insights: check test ROC-AUC 0.9034 and 0.6653, thresholds, algorithm comparison, confusion matrices, and both feature-importance plots.
- Confirm the public URL works without your GitHub session. If deployment fails, inspect Streamlit logs and confirm scikit-learn==1.6.1 and files in repository root.

## Local run (optional)
Use Python 3.12, a virtual environment, `pip install -r requirements.txt`, then `streamlit run app.py` from this directory.

## Notes
The supplied models are unchanged; no retraining is performed. The app defaults to the more conservative content-only model. Inputs are restricted to observed dataset ranges; this does not ensure every combination is realistic. The 0.5 percentage point near-tie display rule is a UI convention, not a statistical significance test. Scores are not calibrated or externally validated. The saved model version is 1.6.1; the authoring sandbox had 1.8.0 and lacked Streamlit, and network access prevented installation. Syntax checked; live rendering and model inference in the pinned environment still require deployment verification.
