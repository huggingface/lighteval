# MIT License

# Copyright (c) 2024 The HuggingFace Team

from lighteval.tasks import registry


def test_swiss_legal_task_dump_includes_search_metadata(tmp_path, monkeypatch):
    # Limit discovery to the Swiss legal module so unrelated tasks cannot trigger downloads.
    (tmp_path / "tasks").mkdir()
    multilingual = tmp_path / "multilingual" / "tasks"
    multilingual.mkdir(parents=True)
    (multilingual / "swiss_legal_evals.py").touch()
    monkeypatch.setattr(registry, "__file__", str(tmp_path / "registry.py"))

    [entry] = registry.Registry(load_multilingual=True).get_tasks_dump()
    metadata = entry["docstring"]

    assert set(metadata["dataset"]) == {task["config"]["hf_repo"] for task in entry["tasks"]}
    assert set(metadata["languages"]) == {"english", "french", "german", "italian", "romansh"}
    assert {"legal", "translation", "summarization", "multiple-choice"} <= set(metadata["tags"])
