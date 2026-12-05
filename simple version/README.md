# AegisBank – Loan Default Prediction (simplified)

Files: `train.py`, `app.py`, `templates/index.html`, `static/style.css`, `requirements.txt`, `README.md`

```
pip install -r requirements.txt
python train.py     # optional: put your CSV at data/loan_dataset.csv, else demo data is used
python app.py       # open http://127.0.0.1:5000
```
API: `POST /api/v1/predict` with JSON of the 9 features.
Risk bands: ≤0.40 Low (Repay), ≤0.60 Medium (Review), >0.60 High (Default); loan > 5× income = High override.
