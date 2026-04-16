# MindTrace

Multimodal mental-health risk analytics: behavioral signals, text/emotion models, addiction scoring, and fusion into dashboard-ready outputs.

## Layout

- `data/` — raw, interim, and processed artifacts by source and modality
- `notebooks/` — EDA, feature work, modeling, and validation
- `src/` — configuration, loaders, preprocessing, features, models, scoring, evaluation, dashboard prep, utilities
- `app/` — Streamlit application
- `outputs/` — saved models, metrics, figures, reports, predictions

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```
