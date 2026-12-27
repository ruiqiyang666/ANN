"""Read-only experiment records for the training workbench.

Everything served here was produced elsewhere and is only read: the training
contract inside the 28-input bundle and the frozen evaluation exported with the
electrode-warning bundle. No training is started from the panel.
"""

def register_workbench(app):
    cache = {}

    def real28_record(service):
        bundle, contract = service.bundle, service.bundle.contract
        return dict(
            version=bundle.version, name=contract["model_name"], run=contract.get("run"),
            trained_through=contract["model_trained_through"], replay_period=contract["replay_period"],
            prediction_interval_seconds=bundle.prediction_seconds,
            fields=len(bundle.field_keys), features=len(bundle.feature_names),
            landmarks=int(len(bundle.landmarks)), architecture=(contract.get("neural") or {}).get("architecture"),
            tasks=contract["tasks"], neural=contract.get("parity_with_training"),
            folds=contract.get("neural_comparison"), lifetime=contract.get("lifetime"),
            alarm_policy=contract.get("alarm_policy"), limits=contract["limits"],
            segments=[dict(name=s["name"], label=s["label"]) for s in bundle.segments],
        )

    @app.get("/api/real/experiments")
    def workbench():
        service = getattr(app.state, "real28", None)
        if "record" not in cache:
            electrode = getattr(service, "electrode", None)
            life = getattr(service, "life", None)
            survival = getattr(service, "survival", None)
            cache["record"] = dict(
                real28=real28_record(service) if service is not None else None,
                electrode=dict(electrode.workbench(), version=electrode.version, summary=electrode.summary())
                if electrode is not None else None,
                life=dict(life.workbench(), version=life.version, summary=life.summary()) if life is not None else None,
                survival=dict(survival.workbench(), version=survival.version, limits=survival.manifest["limits"],
                              models=[model.summary() for model in survival.models.values()]) if survival is not None else None,
            )
        return cache["record"]
