# Getting started: your first model in 7 steps

This guide takes you from nothing to a **validated, deployed, monitored model you can call over HTTP**, in about
five minutes. It works fully offline: the example datasets ship with Orrery.

There are three ways to follow it. All three do exactly the same thing on the platform.

| | |
|---|---|
| 🖱️ **In the console** | Open **Get started** in the sidebar (or *Help → Getting started guide*). Every step runs live, with an explanation of what is happening. |
| 🐍 **Python SDK** | [Section B](#b-the-same-in-python) |
| 🌐 **cURL / any language** | [Section C](#c-the-same-with-curl) |

New to the console? Start with the **system tour** (*Help → Take the system tour*). It opens automatically on your
first sign-in and walks through every area in about two minutes.

---

## 0. Install and start

```bash
pip install "git+https://github.com/abuwalid1998/Orrery.git"
orrery up
```

Open http://localhost:8600 and sign in as `admin`. The password is printed by `orrery up` and saved in
`~/.orrery/admin-password.txt` (`%USERPROFILE%\.orrery\admin-password.txt` on Windows).

> **Windows: `orrery` is "not recognized"?** pip put `orrery.exe` in a Scripts folder that is not on your PATH
> (it prints a warning naming the folder during install). Either run `python -m orrery up` (works everywhere), or
> add that folder to PATH: `py -m site --user-base` shows the base — the command lives in its `Scripts`
> subfolder (for the Microsoft Store Python it is under `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation...`).
> Using a virtual environment avoids this: `py -m venv .venv`, `.venv\Scripts\activate`, then `pip install …`.

> **Corporate network?** Orrery talks to itself directly even when `HTTP(S)_PROXY` is set. Importing from
> Hugging Face or Kaggle goes out through your proxy; if it needs credentials, put them in the proxy URL, e.g.
> `HTTPS_PROXY=http://user:pass@proxy.bank.local:8080`.

---

## A. The 7 steps (console)

### 1 · Choose a project
A **project** groups everything about one ML use case: data, experiments, models, deployments, alerts and audit
history. The guide creates `my-first-model` for you.

### 2 · Bring in data
Pick an example dataset, or import your own:

| Example | Task | Rows | Target | Good first algorithm |
|---|---|---|---|---|
| **Breast cancer diagnosis** *(recommended)* | classification | 569 | `diagnosis` (malignant/benign) | gradient_boosting |
| Credit default risk *(synthetic)* | classification (imbalanced) | 3,000 | `default` | gradient_boosting |
| Iris species | classification (3 classes) | 150 | `species` | logistic_regression |
| Wine cultivar | classification (3 classes) | 178 | `cultivar` | random_forest |
| Diabetes progression | regression | 442 | `progression` | ridge |

Every dataset becomes an **immutable, content-addressed snapshot**. Its SHA-256 digest is recorded, so every
model can be traced back to the exact bytes it learned from.

**From Hugging Face** (*Data → Import → Hugging Face*): enter `owner/name` or paste the dataset URL, e.g.
`scikit-learn/adult-census-income`. Click **Find splits**, pick a config/split (or a raw file such as
`data/train.csv`), then **Preview**, choose the target column, and **Import**. Private or gated datasets need an
access token from huggingface.co/settings/tokens. It is stored encrypted as `secret://huggingface-token`.

**From Kaggle** (*Data → Import → Kaggle*): enter `owner/dataset-slug` or the URL, e.g. `uciml/iris`, plus your
Kaggle **username** and **API key** (Kaggle → Settings → API → *Create New Token*; the key is in `kaggle.json`).
Click **List files**, pick a CSV/Parquet/JSON/Excel file, then **Preview** and **Import**. The key is stored
encrypted as `secret://kaggle-token` and never shown again.

Each import also saves a **data source**, so you can re-import it later or schedule it (*Automation → Ingest from a
data source*).

### 3 · Inspect & validate
Validation is a **mandatory gate**. Rules check row counts, missing values, duplicates, outliers, PII, class
balance and target leakage:

* **PASS**: continue.
* **PASS_WITH_WARNINGS**: you may continue. Your reason is recorded in the audit trail.
* **FAIL**: training is blocked. Each finding comes with a suggested fix.

Confirm the **target column** (what to predict) and the **kind of problem** (classification or regression).

### 4 · Train a model
Choose an algorithm (the recommended one is preselected) and click **Start training**. Training runs on an
**agent**, in an isolated worker process, never inside the control plane. The run records the data digest,
parameters, seed, library versions and hardware, and registers the result as an immutable **model version** in
stage `candidate`.

### 5 · Pass a quality gate
A quality gate is a rule the model must satisfy before deployment, such as `roc_auc >= 0.95` for breast cancer
or `r2 >= 0.3` for diabetes. Passing promotes the version from `candidate` to `validated`.

> **Honest metrics:** the guide evaluates on the same dataset you trained on, so scores look optimistic.
> For real work, evaluate on data the model has not seen. A pipeline with a `train_test_split` step creates it.

### 6 · Deploy it
Choose an endpoint name and click **Deploy to localhost**. The agent starts a model server beside any previous
version, waits for its health check and a **smoke-test prediction**, and only then switches traffic. If
anything fails, the previous version keeps serving.

### 7 · Call your model
Create an **API key** (scope `inference`, expires in 90 days; it is shown once), then **Send a test prediction**.
The guide uses the first row of your dataset and shows copy-paste cURL and Python snippets.

🎉 Your model is live. Next you can:
* watch it on **Deployments → your endpoint** (latency, errors, drift);
* read its auto-generated **model card** (*Model Registry → model → Model card*);
* set up **gated, canary-guarded retraining** on the **Automation** page;
* **shadow-test** a challenger with zero user impact (*Shadow & Testing*).

---

## B. The same in Python

```python
from orrery.sdk import Client

ml = Client("http://localhost:8600", username="admin", password="…")

# 1 · project
project = ml.get_or_create_project("my-first-model")

# 2 · data: a built-in example…
ds = ml._json("POST", "/api/v1/samples/breast-cancer/import", json={"project_id": project["id"]})
# …or Hugging Face / Kaggle:
# ds = ml._json("POST", "/api/v1/datasets/import", json={"project_id": project["id"], "provider": "huggingface",
#               "name": "adult", "config": {"repo": "scikit-learn/adult-census-income"}, "target_column": "income"})
# ds = ml._json("POST", "/api/v1/datasets/import", json={"project_id": project["id"], "provider": "kaggle",
#               "name": "iris", "config": {"dataset": "uciml/iris", "username": "me", "file": "Iris.csv"},
#               "token": "<kaggle api key>", "target_column": "Species"})

# 3 · validation already ran on import
print(ds["validation_status"])                       # PASS / PASS_WITH_WARNINGS / FAIL

# 4 · train and register
run = ml.wait_run(ml.train(project["id"], ds["id"], "gradient_boosting", register_as="breast-cancer-model")["id"])
mv = run["model_version_id"]

# 5 · quality gate
ev = ml.wait_evaluation(ml.evaluate(mv, ds["id"], [{"metric": "roc_auc", "op": ">=", "threshold": 0.95}])["id"])
assert ev["status"] == "passed"

# 6 · deploy
dep = ml.wait_deployment(ml.deploy(project["id"], "breast-cancer", mv)["id"])

# 7 · call it like an application would
key = ml.create_api_key("my-app", project["id"])["key"]
app = Client("http://localhost:8600", api_key=key)
example = next(s for s in ml._json("GET", "/api/v1/samples") if s["key"] == "breast-cancer")["example"]
print(app.predict("breast-cancer", example).outputs)   # {'prediction': 'malignant', 'probabilities': {...}, 'score': ...}
```

## C. The same with cURL

```bash
B=http://localhost:8600/api/v1
TOKEN=$(curl -s $B/auth/login -H 'content-type: application/json' \
  -d "{\"username\":\"admin\",\"password\":\"$ORRERY_PASSWORD\"}" | jq -r .token)
H="Authorization: Bearer $TOKEN"; J='content-type: application/json'

P=$(curl -s $B/projects -H "$H" -H "$J" -d '{"name":"my-first-model"}' | jq -r .id)
DS=$(curl -s $B/samples/breast-cancer/import -H "$H" -H "$J" -d "{\"project_id\":\"$P\"}" | jq -r .id)
RUN=$(curl -s $B/training-runs -H "$H" -H "$J" -d "{\"project_id\":\"$P\",\"dataset_id\":\"$DS\",\"template\":\"gradient_boosting\",\"register_as\":\"breast-cancer-model\"}" | jq -r .id)
# poll until "succeeded"
curl -s $B/training-runs/$RUN -H "$H" | jq -r .status
MV=$(curl -s $B/training-runs/$RUN -H "$H" | jq -r .model_version_id)
curl -s $B/model-versions/$MV/evaluate -H "$H" -H "$J" \
  -d "{\"dataset_id\":\"$DS\",\"gates\":[{\"metric\":\"roc_auc\",\"op\":\">=\",\"threshold\":0.95}]}"
curl -s $B/deployments -H "$H" -H "$J" -d "{\"project_id\":\"$P\",\"name\":\"breast-cancer\",\"model_version_id\":\"$MV\"}"
KEY=$(curl -s $B/api-keys -H "$H" -H "$J" -d "{\"name\":\"my-app\",\"project_id\":\"$P\",\"expires_in_days\":90}" | jq -r .key)
curl -s http://localhost:8600/inference/v1/deployments/breast-cancer/predict \
  -H "Authorization: Bearer $KEY" -H "$J" \
  -d "$(curl -s $B/samples -H "$H" | jq '{inputs: (.[] | select(.key=="breast-cancer") | .example)}')"
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `407 Proxy Authentication Required` in logs | Upgrade to ≥ 0.1.1 (internal traffic bypasses the proxy). For HF/Kaggle imports, add proxy credentials to `HTTPS_PROXY`. |
| Hugging Face: *access denied* | The dataset is private or gated: accept its terms on huggingface.co and paste an access token. |
| Hugging Face: *no viewer splits* | The dataset has no auto-converted Parquet. Import a raw file path instead (e.g. `data/train.csv`). |
| Kaggle: *access denied* | Check the username/key pair in `kaggle.json`. Competition data needs the rules accepted on kaggle.com first. |
| Kaggle: *no tabular files* | The dataset has only images/audio. Orrery imports tabular files (CSV, TSV, JSON/JSONL, Parquet, ORC, Excel, Avro). |
| Validation **FAIL** | Open the dataset's *Validation* tab: each failed rule has a suggested fix. |
| Quality gate failed | Try another algorithm in step 4, or set a realistic threshold. |
