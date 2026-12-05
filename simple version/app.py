import json, os, datetime, joblib, pandas as pd, xgboost as xgb
from flask import Flask, render_template, request, jsonify

FEATURES = ["loan_amnt", "int_rate", "annual_inc", "dti", "fico_range_low",
            "revol_util", "delinq_2yrs", "inq_last_6mths", "open_acc"]
app = Flask(__name__)
model = joblib.load("model.pkl")
HISTORY = "history.json"

def load(path, default):
    return json.load(open(path)) if os.path.exists(path) else default

def assess(data):
    row = pd.DataFrame([{f: float(data[f]) for f in FEATURES}])
    prob = float(model.predict_proba(row)[0][1])
    # top 5 risk drivers (XGBoost built-in contributions, no SHAP needed)
    contrib = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
    drivers = sorted(zip(FEATURES, contrib), key=lambda x: -abs(x[1]))[:5]
    override = row.loan_amnt[0] > 5 * row.annual_inc[0]
    if override or prob > 0.60: label, verdict = "HIGH RISK", "Default"
    elif prob > 0.40:           label, verdict = "MEDIUM RISK", "Review"
    else:                       label, verdict = "LOW RISK", "Repay"
    return {"probability": round(prob, 4), "risk": label, "verdict": verdict, "override": bool(override),
            "drivers": [{"feature": f, "impact": round(float(v), 3)} for f, v in drivers]}

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        result = assess(request.form)
        history = load(HISTORY, [])
        history.insert(0, {"time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                           "loan_amnt": request.form["loan_amnt"], **{k: result[k] for k in ("probability", "risk", "verdict")}})
        json.dump(history[:500], open(HISTORY, "w"))
    return render_template("index.html", result=result, history=load(HISTORY, [])[:20],
                           metrics=load("metrics.json", {}), features=FEATURES)

@app.route("/api/v1/predict", methods=["POST"])
def api():
    try: return jsonify(assess(request.get_json()))
    except (KeyError, ValueError, TypeError) as e: return jsonify(error=f"Bad input: {e}"), 400

if __name__ == "__main__":
    app.run(debug=True)
