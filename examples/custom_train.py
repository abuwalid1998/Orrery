"""Custom training code for the `custom` template.

Upload in the console (Training → New run → template "custom") or via
POST /api/v1/training-runs/custom. Orrery runs it in an isolated worker process,
captures its digest as the code revision, and evaluates the returned estimator
with the same runtime adapter that will serve it.
"""

from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def train(ctx):
    x = ctx.train.drop(columns=[ctx.target])
    y = ctx.train[ctx.target]
    pre = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_include=object)),
        remainder="passthrough",
    )
    model = make_pipeline(pre, RandomForestClassifier(n_estimators=ctx.params.get("n_estimators", 300),
                                                      class_weight="balanced", random_state=ctx.seed))
    model.fit(x, y)
    ctx.log_metric("train_rows", len(x))
    return model  # any object with predict()/predict_proba() on a DataFrame
