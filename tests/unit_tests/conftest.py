import optuna
import pytest


@pytest.fixture
def study_storage(monkeypatch):
    """Tiny search trials use memory storage and Python's normal garbage collection."""
    storage = optuna.storages.InMemoryStorage()
    create_study = optuna.create_study

    def in_memory_study(**kwargs):
        kwargs["storage"] = storage
        study = create_study(**kwargs)
        optimize = study.optimize

        def optimize_tiny_trials(*args, **options):
            options["gc_after_trial"] = False
            return optimize(*args, **options)

        monkeypatch.setattr(study, "optimize", optimize_tiny_trials)
        return study

    monkeypatch.setattr(optuna, "create_study", in_memory_study)
    return storage
