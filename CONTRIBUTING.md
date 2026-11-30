# Contributing to Orrery

Thanks for helping keep every model in orbit! ✦

## Dev setup
```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
npm --prefix console install
```

- Backend: `orrery up --home /tmp/orrery-dev` (auto-creates an admin and prints the password)
- Console: `npm --prefix console run dev` → http://localhost:5173 (proxies `/api` and `/inference` to :8600)
- Build the console into the package before committing UI changes: `npm --prefix console run build`

## Checks
```bash
ruff check src tests
pytest            # unit tests + the AT-01…AT-17 acceptance suite (starts real agents & runtimes)
```

## Extending Orrery
Most extension points are small registries. Add an entry; no core changes needed:

| Extend | Where |
|---|---|
| Data connector | `@register_connector("name")` in `src/orrery/data/connectors.py` |
| Validation rule | `@rule("name", "description")` in `src/orrery/data/validation.py` |
| Pipeline op | `@op("name", "description")` in `src/orrery/data/transforms.py` |
| Training template | `_add(Template(...))` in `src/orrery/ml/templates.py` |
| Runtime flavor | `FLAVORS` in `src/orrery/ml/flavors.py` |
| Deployment target | subclass `Adapter` in `src/orrery/agent/adapters.py` |
| Notification channel | `_deliver` in `src/orrery/services/notify.py` |

Please keep the invariants: user code never runs in the control plane; artifacts are immutable and
digest-verified; every significant state change writes an audit event.
