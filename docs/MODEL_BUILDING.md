# Building models from scratch

This guide answers four questions:

- How do I create a model?
- How do I choose supervised or unsupervised learning?
- How do I pick the algorithm?
- How do I set its parameters?

Everything here works the same in the console (**Training Jobs → Build a model**), the Python SDK and the REST API.

---

## 1. Pick the learning type and the task

The goal you choose decides the learning type, and the learning type decides whether you need a target column.

| Learning type | Task (`task_type`) | You need | Typical use |
|---|---|---|---|
| **Supervised** | `classification` | a target column holding labels | default yes/no, churn, fraud |
| | `regression` | a numeric target column | price, demand, risk score |
| **Unsupervised** | `clustering` | no target | customer segments |
| | `anomaly_detection` | no target (labels, if you have them, are used only to *evaluate*) | suspicious transactions |
| | `dimensionality_reduction` | no target | visualisation, compression |
| **Generative** | `text_generation` | prompt/response examples | fine-tune an LLM (see [LLM_GUIDE.md](LLM_GUIDE.md)) |

`GET /api/v1/training-tasks` returns this catalog and lists the algorithms that fit each task.

## 2. Let the advisor suggest an algorithm

The advisor reads the dataset profile and:

- infers the problem when you don't name it;
- ranks the algorithms that fit, with a plain-language reason for each;
- suggests starting parameters.

```python
from orrery.sdk import Client
c = Client("http://localhost:8600", username="admin", password="…")

c.recommend(dataset_id)                         # no target → clustering (or LLM fine-tuning for instruction data)
c.recommend(dataset_id, target="default")       # categorical target → classification
c.recommend(dataset_id, target="label", task_type="anomaly_detection")
```

Example output for an imbalanced credit dataset:

```json
{
  "task_type": "classification", "learning": "supervised", "primary_metric": "f1",
  "reasons": ["target 'default' has 2 distinct values — predict a category",
              "classes are imbalanced (minority 'yes' ≈ 2%) — class weighting is suggested and F1/PR-AUC matter more than accuracy"],
  "warnings": [],
  "recommendations": [
    {"rank": 1, "template": "gradient_boosting", "score": 92, "available": true,
     "reasons": ["usually the most accurate on tabular data", "handles missing values natively"],
     "params": {"learning_rate": 0.1, "max_iter": 200, "class_weight": "balanced", "...": "..."},
     "tuning": {"enabled": true, "method": "random", "trials": 20, "cv": 3}},
    {"rank": 2, "template": "logistic_regression", "...": "..."}
  ]
}
```

The rules are deliberately simple and you can read them in `services/advisor.py`:

- Sample size decides whether a baseline or a boosted model ranks first.
- Class imbalance adds `class_weight="balanced"` and switches the main metric to F1.
- For anomaly detection, known labels are used to estimate `contamination`.
- When the agent has a GPU, LLM fine-tuning uses QLoRA.

An algorithm whose library isn't installed on the target agent is marked `available: false`.

## 3. The algorithm catalog

| Task | Algorithms (template name) |
|---|---|
| classification | `logistic_regression`, `random_forest`, `gradient_boosting`, `extra_trees`, `mlp`, `knn`, `xgboost`*, `lightgbm`*, `pytorch_mlp`* |
| regression | `ridge`, `linear_regression`, `random_forest`, `gradient_boosting`, `extra_trees`, `mlp`, `knn`, `xgboost`*, `lightgbm`*, `pytorch_mlp`* |
| clustering | `kmeans`, `gaussian_mixture`, `birch` |
| anomaly_detection | `isolation_forest`, `local_outlier_factor`, `one_class_svm` |
| dimensionality_reduction | `pca` |
| text_generation | `llm_finetune` (LoRA / QLoRA / full)* |
| any | `custom` — upload your own `train.py` |

\* needs an optional extra on the agent: `pip install "orrery[xgboost]"`, `[lightgbm]`, `[torch]` or `[llm]`.

Each template carries guidance (when to use it, strengths, caveats). `GET /api/v1/training-templates` returns it.

## 4. Parameters are typed and checked

Every parameter has a type (`int`, `float`, `choice`, `bool`, `str`), a default, an allowed range or list of
choices, and a description. The console turns this into a form. The API checks values *before* a job is queued:

```text
POST /api/v1/training-runs  {"template": "random_forest", "params": {"n_estimators": 0}, …}
→ 400  parameter 'n_estimators'=0 is below the minimum 10
```

Parameters you don't set keep their defaults. Parameter names the template doesn't know are passed straight to
the estimator, for experts who need them.

## 5. Train, with optional auto-tuning

```python
# supervised, with cross-validated random search over each parameter's search range
run = c.train(project_id, dataset_id, "gradient_boosting", task_type="classification", target="default",
              tuning={"enabled": True, "method": "random", "trials": 30, "cv": 5, "metric": "f1"},
              register_as="credit-model")

# unsupervised: auto-tune picks the number of clusters by silhouette score
run = c.train(project_id, dataset_id, "kmeans", task_type="clustering",
              exclude_columns=["customer_id"], tuning={"enabled": True}, register_as="segments")

# anomaly detection; the 'label' column is only used to evaluate (precision / recall / ROC-AUC)
run = c.train(project_id, dataset_id, "isolation_forest", task_type="anomaly_detection", target="label",
              params={"contamination": 0.02}, register_as="fraud-screen")
```

To compare candidates, train several (the console's **Model Builder** can launch more than one at once) and open the
experiment's comparison table.

## 6. What you get back

| Task | Metrics | Serving output |
|---|---|---|
| classification | accuracy, precision, recall, F1, ROC-AUC, PR-AUC, log-loss, confusion matrix | `prediction`, `probabilities`, `score` |
| regression | MAE, MSE, RMSE, R², MAPE | `prediction` |
| clustering | silhouette, Davies-Bouldin, Calinski-Harabasz, cluster sizes (+ ARI/NMI against labels) | `cluster`, `probability` (GMM) |
| anomaly_detection | anomaly rate, score quantiles (+ precision/recall/F1/ROC-AUC against labels) | `is_anomaly`, `anomaly_score`, `prediction` |
| dimensionality_reduction | explained variance, reconstruction error | `components` |
| text_generation | eval loss, perplexity (vs. base), exact match, token F1, sample answers | `text`, OpenAI chat format |

Every run records the data digest, parameters, seed, library versions and hardware, so any model can be reproduced.
Then evaluate it against quality gates, run a [readiness check](DEPLOYMENT.md#readiness-preflight-and-isolated-environments)
and deploy.
