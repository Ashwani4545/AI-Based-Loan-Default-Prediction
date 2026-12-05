import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from src.inference_preprocessing import prepare_live_input


def test_live_preprocessing_sanitizes_categories_and_uses_saved_imputer():
    names = ["loan_amnt", "annual_inc", "term__60_months", "loan_to_income"]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(pd.DataFrame({
        "loan_amnt": [1000.0, 2000.0],
        "annual_inc": [20000.0, 40000.0],
        "term__60_months": [0.0, 1.0],
        "loan_to_income": [0.05, 0.05],
    }, columns=names))

    result = prepare_live_input(
        {"loan_amnt": "1500", "annual_inc": "30000", "term": "60_months"},
        names,
        imputer,
        {"term": [" 36 months", " 60 months"]},
    )

    assert list(result.columns) == names
    assert result.loc[0, "term__60_months"] == 1.0
    assert np.isfinite(result.to_numpy()).all()


def test_live_preprocessing_imputes_missing_values_with_training_medians():
    names = ["loan_amnt", "annual_inc", "term__60_months", "loan_to_income"]
    train = pd.DataFrame({
        "loan_amnt": [1000.0, 3000.0],
        "annual_inc": [20000.0, 40000.0],
        "term__60_months": [0.0, 1.0],
        "loan_to_income": [0.05, 0.075],
    }, columns=names)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(train)

    result = prepare_live_input({"term": "60_months"}, names, imputer, {"term": [" 36 months", " 60 months"]})

    assert result.loc[0, "loan_amnt"] == 2000.0
    assert result.loc[0, "annual_inc"] == 30000.0
    assert result.loc[0, "term__60_months"] == 1.0
    assert np.isfinite(result.to_numpy()).all()


def test_training_baseline_category_stays_all_zero():
    names = ["term__60_months"]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(pd.DataFrame({"term__60_months": [0.0, 1.0]}))

    result = prepare_live_input(
        {"term": "36_months"},
        names,
        imputer,
        {"term": [" 36 months", " 60 months"]},
    )

    # " 36 months" is the first/drop_first baseline in the training schema.
    # It must remain zero even when the dummy-column median is 0.5.
    assert result.loc[0, "term__60_months"] == 0.0
