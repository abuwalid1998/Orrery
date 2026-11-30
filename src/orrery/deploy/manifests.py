"""Deployment manifest generation & export (FR-DEP-15): Kubernetes, Docker Compose, systemd."""

from __future__ import annotations

import os
from typing import Any

import yaml

RUNTIME_IMAGE = os.environ.get("ORRERY_RUNTIME_IMAGE", "ghcr.io/abuwalid1998/orrery:latest")


def _k8s_name(name: str) -> str:
    return "orrery-" + "".join(ch if ch.isalnum() else "-" for ch in name.lower())[:50].strip("-")


def kubernetes(spec: dict[str, Any], model_url: str, image: str = RUNTIME_IMAGE, namespace: str = "orrery-models") -> str:
    name = _k8s_name(spec["name"])
    res = spec.get("resources") or {}
    auto = spec.get("autoscaling") or {}
    labels = {"app.kubernetes.io/name": name, "app.kubernetes.io/part-of": "orrery",
              "orrery.io/deployment": spec["deployment_id"], "orrery.io/revision": str(spec["revision"])}
    requests = {"cpu": str(res.get("cpu", "500m")), "memory": f"{res.get('memory_mb', 512)}Mi"}
    limits = {"cpu": str(res.get("cpu_limit", res.get("cpu", "1"))), "memory": f"{res.get('memory_limit_mb', res.get('memory_mb', 512) * 2)}Mi"}
    if res.get("gpu"):
        limits["nvidia.com/gpu"] = str(res["gpu"])
    env = [
        {"name": "ORRERY_MODEL_DIR", "value": "/model"},
        {"name": "ORRERY_DEPLOYMENT", "value": spec["name"]},
        {"name": "ORRERY_MODEL_VERSION", "value": str(spec.get("model_version", "?"))},
        {"name": "ORRERY_TIMEOUT_S", "value": str((spec.get("serving") or {}).get("timeout_s", 30))},
        {"name": "ORRERY_CONCURRENCY", "value": str((spec.get("serving") or {}).get("concurrency", 8))},
    ]
    docs: list[dict[str, Any]] = [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "spec": {
                "replicas": int(spec.get("replicas", 1)),
                "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1}},
                "selector": {"matchLabels": {"app.kubernetes.io/name": name}},
                "template": {
                    "metadata": {"labels": labels, "annotations": {"orrery.io/model-digest": spec["model_digest"],
                                                                   "prometheus.io/scrape": "true", "prometheus.io/port": "9000"}},
                    "spec": {
                        "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "fsGroup": 10001},
                        "initContainers": [{
                            "name": "fetch-model",
                            "image": image,
                            "command": ["python", "-m", "orrery.runtime.fetch"],
                            "env": [{"name": "ORRERY_MODEL_URL", "value": model_url},
                                    {"name": "ORRERY_MODEL_DIGEST", "value": spec["model_digest"]},
                                    {"name": "ORRERY_MODEL_DIR", "value": "/model"}],
                            "volumeMounts": [{"name": "model", "mountPath": "/model"}],
                        }],
                        "containers": [{
                            "name": "runtime",
                            "image": image,
                            "command": ["python", "-m", "orrery.runtime.server", "--port", "9000"],
                            "ports": [{"containerPort": 9000, "name": "http"}],
                            "env": env,
                            "resources": {"requests": requests, "limits": limits},
                            "readinessProbe": {"httpGet": {"path": "/health/ready", "port": 9000}, "periodSeconds": 5},
                            "livenessProbe": {"httpGet": {"path": "/health/live", "port": 9000}, "periodSeconds": 10},
                            "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
                                                "capabilities": {"drop": ["ALL"]}},
                            "volumeMounts": [{"name": "model", "mountPath": "/model", "readOnly": True},
                                             {"name": "tmp", "mountPath": "/tmp"}],
                        }],
                        "volumes": [{"name": "model", "emptyDir": {}}, {"name": "tmp", "emptyDir": {}}],
                    },
                },
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "spec": {"selector": {"app.kubernetes.io/name": name}, "ports": [{"port": 80, "targetPort": 9000, "name": "http"}]},
        },
    ]
    if auto.get("enabled"):
        metrics = []
        if auto.get("target_cpu_percent"):
            metrics.append({"type": "Resource", "resource": {"name": "cpu", "target": {
                "type": "Utilization", "averageUtilization": int(auto["target_cpu_percent"])}}})
        if auto.get("target_memory_percent"):
            metrics.append({"type": "Resource", "resource": {"name": "memory", "target": {
                "type": "Utilization", "averageUtilization": int(auto["target_memory_percent"])}}})
        docs.append({
            "apiVersion": "autoscaling/v2",
            "kind": "HorizontalPodAutoscaler",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "spec": {
                "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": name},
                "minReplicas": int(auto.get("min_replicas", 1)),
                "maxReplicas": int(auto.get("max_replicas", 5)),
                "metrics": metrics or [{"type": "Resource", "resource": {"name": "cpu", "target": {
                    "type": "Utilization", "averageUtilization": 70}}}],
                "behavior": {
                    "scaleUp": {"stabilizationWindowSeconds": int(auto.get("scale_up_window_s", 30))},
                    "scaleDown": {"stabilizationWindowSeconds": int(auto.get("scale_down_window_s", 300))},
                },
            },
        })
    return yaml.safe_dump_all(docs, sort_keys=False)


def docker_compose(spec: dict[str, Any], model_url: str, image: str = RUNTIME_IMAGE) -> str:
    name = _k8s_name(spec["name"])
    res = spec.get("resources") or {}
    svc = {
        "image": image,
        "entrypoint": ["/bin/sh", "-c"],
        "command": ["python -m orrery.runtime.fetch && exec python -m orrery.runtime.server --port 9000"],
        "environment": {
            "ORRERY_MODEL_URL": model_url,
            "ORRERY_MODEL_DIGEST": spec["model_digest"],
            "ORRERY_MODEL_DIR": "/model",
            "ORRERY_DEPLOYMENT": spec["name"],
            "ORRERY_MODEL_VERSION": str(spec.get("model_version", "?")),
        },
        "ports": ["9000:9000"],
        "deploy": {"replicas": int(spec.get("replicas", 1)),
                   "resources": {"limits": {"memory": f"{res.get('memory_mb', 512) * 2}M"}}},
        "healthcheck": {"test": ["CMD", "python", "-c",
                                 "import urllib.request;urllib.request.urlopen('http://localhost:9000/health/ready')"],
                        "interval": "10s"},
        "read_only": True,
        "tmpfs": ["/tmp", "/model"],
        "restart": "unless-stopped",
    }
    return yaml.safe_dump({"services": {name: svc}}, sort_keys=False)


def systemd(spec: dict[str, Any]) -> str:
    name = _k8s_name(spec["name"])
    return f"""[Unit]
Description=Orrery model runtime {spec['name']} (revision {spec['revision']})
After=network-online.target

[Service]
Type=simple
User=orrery
Environment=ORRERY_DEPLOYMENT={spec['name']}
Environment=ORRERY_MODEL_VERSION={spec.get('model_version', '?')}
ExecStart=/opt/orrery/bin/python -m orrery.runtime.server --model-dir /var/lib/orrery/models/{name} --port 9000
Restart=on-failure
NoNewPrivileges=true
ProtectSystem=strict
ReadOnlyPaths=/var/lib/orrery/models

[Install]
WantedBy=multi-user.target
"""
