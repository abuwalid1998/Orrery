"""End-to-end with the Python SDK: upload → validate → train → gate → deploy → predict.

    orrery up            # in another terminal
    python examples/quickstart_sdk.py --password "$(sed -n 's/password: //p' ~/.orrery/admin-password.txt)"
"""

import argparse

from sklearn.datasets import load_breast_cancer

from orrery.sdk import Client

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8600")
ap.add_argument("--password", required=True)
a = ap.parse_args()

client = Client(a.url, username="admin", password=a.password)
project = client.get_or_create_project("oncology", "Breast cancer diagnosis (sklearn sample data)")

df = load_breast_cancer(as_frame=True).frame.rename(columns=lambda c: c.replace(" ", "_"))
df.to_csv("/tmp/cancer.csv", index=False)
ds = client.upload_dataset(project["id"], "cancer", "/tmp/cancer.csv", target_column="target")
print("validation:", ds["validation_status"])

run = client.wait_run(client.train(project["id"], ds["id"], "random_forest", register_as="cancer-rf",
                                   allow_warnings=True, override_reason="sample data")["id"])
print("run:", run["status"], {k: round(v, 3) for k, v in run["metrics"].items() if k.startswith("test_")})

mv_id = run["model_version_id"]
ev = client.wait_evaluation(client.evaluate(mv_id, ds["id"], [{"metric": "roc_auc", "op": ">=", "threshold": 0.95}])["id"])
print("quality gates:", ev["status"])

dep = client.wait_deployment(client.deploy(project["id"], "cancer-rf", mv_id)["id"])
key = client.create_api_key("quickstart", project["id"])["key"]

app = Client(a.url, api_key=key)  # what an application developer would do
row = df.drop(columns=["target"]).iloc[0].to_dict()
res = app.predict("cancer-rf", row)
print("prediction:", res.outputs, "model version:", res.model_version, f"({res.latency_ms} ms)")
