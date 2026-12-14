"""
name:
Multi-SWE-bench

dataset:
ByteDance-Seed/Multi-SWE-bench

abstract:
Evaluate whether a model can fix real GitHub issues in several programming
languages. The model sees the public issue and returns a unified diff. The
official Multi-SWE-bench harness applies that diff in Docker and decides if
the instance is resolved.

languages:
c, cpp, go, java, javascript, kotlin, python, rust, typescript

tags:
code-generation

paper:
https://arxiv.org/abs/2504.02605
"""

import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from aenum import extend_enum

from lighteval.metrics.metrics import Metrics, SampleLevelMetric
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


DATASET_REPO = "ByteDance-Seed/Multi-SWE-bench"

# Paths are relative to the dataset repository. One task is registered per language.
LANGUAGE_FILES = {
    "c": [
        "c/facebook__zstd_dataset.jsonl",
        "c/jqlang__jq_dataset.jsonl",
        "c/ponylang__ponyc_dataset.jsonl",
    ],
    "cpp": [
        "cpp/catchorg__Catch2_dataset.jsonl",
        "cpp/fmtlib__fmt_dataset.jsonl",
        "cpp/nlohmann__json_dataset.jsonl",
        "cpp/simdjson__simdjson_dataset.jsonl",
        "cpp/yhirose__cpp-httplib_dataset.jsonl",
    ],
    "go": [
        "go/cli__cli_dataset.jsonl",
        "go/grpc__grpc-go_dataset.jsonl",
        "go/zeromicro__go-zero_dataset.jsonl",
    ],
    "java": [
        "java/alibaba__fastjson2_dataset.jsonl",
        "java/apache__dubbo_dataset.jsonl",
        "java/elastic__logstash_dataset.jsonl",
        "java/fasterxml__jackson-core_dataset.jsonl",
        "java/fasterxml__jackson-databind_dataset.jsonl",
        "java/fasterxml__jackson-dataformat-xml_dataset.jsonl",
        "java/google__gson_dataset.jsonl",
        "java/googlecontainertools__jib_dataset.jsonl",
        "java/mockito__mockito_dataset.jsonl",
    ],
    "js": [
        "js/Kong__insomnia_dataset.jsonl",
        "js/anuraghazra__github-readme-stats_dataset.jsonl",
        "js/axios__axios_dataset.jsonl",
        "js/expressjs__express_dataset.jsonl",
        "js/iamkun__dayjs_dataset.jsonl",
        "js/sveltejs__svelte_dataset.jsonl",
    ],
    "kotlin": [
        "kotlin/GradleUp__shadow_dataset.jsonl",
        "kotlin/Hannah-Sten__TeXiFy-IDEA_dataset.jsonl",
        "kotlin/Kotlin__dataframe_dataset.jsonl",
        "kotlin/ankidroid__Anki-Android_dataset.jsonl",
        "kotlin/detekt__detekt_dataset.jsonl",
        "kotlin/oss-review-toolkit__ort_dataset.jsonl",
        "kotlin/pinterest__ktlint_dataset.jsonl",
        "kotlin/square__okhttp_dataset.jsonl",
    ],
    "python": [
        "python/multi_swe_bench_python.jsonl",
    ],
    "rust": [
        "rust/BurntSushi__ripgrep_dataset.jsonl",
        "rust/clap-rs__clap_dataset.jsonl",
        "rust/nushell__nushell_dataset.jsonl",
        "rust/rayon-rs__rayon_dataset.jsonl",
        "rust/serde-rs__serde_dataset.jsonl",
        "rust/sharkdp__bat_dataset.jsonl",
        "rust/sharkdp__fd_dataset.jsonl",
        "rust/tokio-rs__bytes_dataset.jsonl",
        "rust/tokio-rs__tokio_dataset.jsonl",
        "rust/tokio-rs__tracing_dataset.jsonl",
    ],
    "ts": [
        "ts/darkreader__darkreader_dataset.jsonl",
        "ts/mui__material-ui_dataset.jsonl",
        "ts/vuejs__core_dataset.jsonl",
    ],
}


def _issue_text(issue) -> str:
    if isinstance(issue, str):
        return issue.strip()
    if not isinstance(issue, dict):
        return ""
    number = issue.get("number")
    title = (issue.get("title") or "").strip()
    body = (issue.get("body") or "").strip()
    heading = f"Issue {number}: {title}" if number else title
    return f"{heading}\n{body}".strip() if body else heading


def multi_swe_bench_prompt(line: dict, task_name: str = None) -> Doc:
    """Build a prompt from the public issue only.

    The reference patch, test patch, and hints stay in ``specific`` for the
    official harness. They are not part of ``query``, which is what the model sees.
    """
    base = line.get("base") if isinstance(line.get("base"), dict) else {}
    issues = line.get("resolved_issues") or []
    public_issues = "\n\n".join(text for text in (_issue_text(issue) for issue in issues) if text)
    query = (
        f"Repository: {line['org']}/{line['repo']}\n"
        f"Base commit: {base.get('sha', '')}\n\n"
        f"{public_issues}\n\n"
        "Fix the issue. Return a unified diff and nothing else. "
        "The diff must start with a line of the form `diff --git`."
    )
    return Doc(
        task_name=task_name,
        query=query,
        choices=[""],
        gold_index=0,
        specific={"instance": json.loads(json.dumps(line, default=str))},
    )


def extract_unified_diff(text: str) -> str:
    """Return the unified diff from a model completion, or an empty string."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:diff|patch)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = blocks or [text]
    for candidate in candidates:
        start = candidate.find("diff --git")
        if start >= 0:
            diff = candidate[start:].strip()
            return diff if diff.endswith("\n") else diff + "\n"
    return ""


def _repo_dir() -> Path:
    configured = os.environ.get("MULTI_SWE_BENCH_REPO_DIR")
    if configured:
        path = Path(configured)
    else:
        cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        path = cache_root / "multi-swe-bench" / "repos"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _instance_id(instance: dict) -> str:
    return f"{instance['org']}/{instance['repo']}:pr-{int(instance['number'])}"


def _release_log_files(log_dir: Path) -> None:
    """Close harness log handlers so the temporary directory can be removed on Windows."""
    import logging

    target = str(log_dir.resolve()).lower()
    loggers = [logging.getLogger()]
    loggers.extend(
        logger for logger in logging.Logger.manager.loggerDict.values() if isinstance(logger, logging.Logger)
    )
    for logger in loggers:
        for handler in list(logger.handlers):
            base = getattr(handler, "baseFilename", "") or ""
            stream_name = getattr(getattr(handler, "stream", None), "name", "") or ""
            if target in base.lower() or target in stream_name.lower():
                handler.close()
                logger.removeHandler(handler)


def run_official_harness(instance: dict, patch: str) -> bool:
    """Apply ``patch`` with the official harness. True only when it reports resolved."""
    from multi_swe_bench.harness.run_evaluation import CliArgs

    with tempfile.TemporaryDirectory(prefix="multi-swe-bench-", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        workdir = root / "work"
        output_dir = root / "output"
        log_dir = root / "logs"
        for directory in (workdir, output_dir, log_dir):
            directory.mkdir()
        dataset_path = root / "dataset.jsonl"
        patch_path = root / "patches.jsonl"
        dataset_path.write_text(json.dumps(instance, ensure_ascii=False) + "\n", encoding="utf-8")
        patch_row = {
            "org": instance["org"],
            "repo": instance["repo"],
            "number": int(instance["number"]),
            "fix_patch": patch,
        }
        patch_path.write_text(json.dumps(patch_row, ensure_ascii=False) + "\n", encoding="utf-8")
        CliArgs(
            mode="evaluation",
            workdir=workdir,
            patch_files=[str(patch_path)],
            dataset_files=[str(dataset_path)],
            force_build=False,
            output_dir=output_dir,
            specifics=None,
            skips=None,
            repo_dir=_repo_dir(),
            need_clone=True,
            global_env=None,
            clear_env=True,
            stop_on_error=False,
            max_workers=1,
            max_workers_build_image=1,
            max_workers_run_instance=1,
            fix_patch_run_cmd="",
            log_dir=log_dir,
            log_level="INFO",
            log_to_console=False,
            human_mode=True,
        ).run()
        report_path = output_dir / "final_report.json"
        if not report_path.exists():
            log_path = log_dir / "run_evaluation.log"
            detail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.exists() else ""
            _release_log_files(log_dir)
            raise RuntimeError(f"official harness wrote no final_report.json\n{detail}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        sample_id = _instance_id(instance)
        _release_log_files(log_dir)
        if sample_id in report.get("resolved_ids", []):
            return True
        if sample_id in report.get("unresolved_ids", []):
            return False
        raise RuntimeError(f"official harness did not finish {sample_id}: {report}")


class MultiSWEBenchResolved(SampleLevelComputation):
    """Score one generated diff by running the official Multi-SWE-bench harness."""

    def compute(self, model_response: ModelResponse, doc: Doc, **kwargs) -> float:
        prediction = model_response.final_text[0] if model_response.final_text else ""
        patch = extract_unified_diff(prediction)
        if not patch:
            return 0.0
        if doc.specific is None or "instance" not in doc.specific:
            raise ValueError("multi_swe_bench doc is missing the dataset instance")
        return 1.0 if run_official_harness(doc.specific["instance"], patch) else 0.0


resolved_metric = SampleLevelMetric(
    metric_name="resolved",
    category=SamplingMethod.GENERATIVE,
    higher_is_better=True,
    sample_level_fn=MultiSWEBenchResolved(),
    corpus_level_fn=np.mean,
)

extend_enum(Metrics, "multi_swe_bench_resolved", resolved_metric)


def _task(name: str, files: list[str]) -> LightevalTaskConfig:
    return LightevalTaskConfig(
        name=name,
        prompt_function=multi_swe_bench_prompt,
        hf_repo=DATASET_REPO,
        hf_subset="",
        hf_data_files={"test": files},
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        generation_size=32768,
        metrics=[Metrics.multi_swe_bench_resolved],
        stop_sequence=[],
        version=0,
    )


TASKS_TABLE = [_task("multi_swe_bench", [path for paths in LANGUAGE_FILES.values() for path in paths])]
TASKS_TABLE.extend(_task(f"multi_swe_bench:{language}", paths) for language, paths in LANGUAGE_FILES.items())
