import json

from lighteval.logging.evaluation_tracker import EvaluationTracker


def test_results_are_saved_as_utf8_with_a_non_utf8_default(tmp_path, monkeypatch):
    tracker = EvaluationTracker(output_dir=str(tmp_path))
    tracker.general_config_logger.model_name = "model"
    original_open = tracker.fs.open

    def open_with_ascii_default(path, mode, **kwargs):
        kwargs.setdefault("encoding", "ascii")
        return original_open(path, mode, **kwargs)

    monkeypatch.setattr(tracker.fs, "open", open_with_ascii_default)
    results = {"config": {"system_prompt": "答えを示してください"}}

    tracker.save_results("example", results)

    saved = tmp_path / "results" / "model" / "results_example.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == results
