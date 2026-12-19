"""
name:
MizanBench / ArabRLVR-Test (v1.1)

dataset:
MizanBench/ArabRLVR-Test

abstract:
MizanBench (ArabRLVR-Test v1.1) is a 220-item zero-leakage procedural Arabic
and Pan-GCC statutory reasoning benchmark spanning 11 deterministically verified
domains: Saudi Qudrat quantitative reasoning, number theory, combinatorics,
Saudi ZATCA VAT/RETT, Saudi Labor Law Art. 84-85 / Mirath / Zakat, Z3-verified
optimization, Eastern Abjad orthography, multi-constraint Arabic IFEval, UAE
Corporate Tax (Decree-Law 47) & 5% VAT, UAE Labor Law EOSB (Decree-Law 33),
and Qatar Labor Law No. 14 & QFC finance. All items are scored strictly on
visible output outside <think> blocks via exact zero-float rational arithmetic
or deterministic constraint checks without LLM-as-a-judge.

languages:
arabic

tags:
arabic, math, multilingual, reasoning

paper:
https://doi.org/10.5281/zenodo.25425557
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import Any

import numpy as np

from lighteval.metrics.utils.metric_utils import SampleLevelComputation, SampleLevelMetric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


ARAB_RLVR_REPO = "MizanBench/ArabRLVR-Test"

ARAB_RLVR_DOMAINS: tuple[str, ...] = (
    "qudrat_multi_step",
    "number_theory_mod",
    "combinatorics_prob",
    "saudi_zatca_finance",
    "saudi_labor_mirath_zakat",
    "z3_optimization",
    "arabic_orthography_abjad",
    "arabic_ifeval_constraints",
    "uae_corporate_tax_vat",
    "uae_labor_eosb",
    "qatar_labor_finance",
)

_ARABIC_DIGITS = str.maketrans(
    {
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٫": ".",
        "٬": "",
        "−": "-",
    }
)


def _normalize_num_str(text: str) -> str:
    return text.translate(_ARABIC_DIGITS).strip()


def _strip_think_blocks(raw_response: str) -> str:
    """Return strictly visible output outside <think>...</think> blocks; unclosed <think> yields empty string."""
    text = raw_response.strip()
    if "<think>" not in text.lower():
        return text
    if "</think>" not in text.lower():
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()


def _extract_final_answer(raw_response: str) -> str:
    """Extract the final answer from FINAL_ANSWER:, \\boxed{}, Arabic markers, or trailing numbers."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return ""

    fa_matches = re.findall(r"FINAL_ANSWER[\*`_\s]*[:=][\*`_\s]*([^\n]+)", text, flags=re.IGNORECASE)
    if fa_matches:
        ans = fa_matches[-1].strip().strip("`*$ .،")
        inner_box = re.findall(r"\\boxed\{([^{}]+)\}", ans)
        if inner_box:
            ans = inner_box[-1].strip()
        return _normalize_num_str(ans)

    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return _normalize_num_str(boxed[-1].strip())

    ar_matches = re.findall(r"(?:الإجابة\s*النهائية|الناتج\s*النهائي)[\*`_\s]*[:=][\*`_\s]*([^\n]+)", text)
    if ar_matches:
        return _normalize_num_str(ar_matches[-1].strip().strip("`*$ .،"))

    nums = re.findall(r"-?\d+(?:/\d+)?", _normalize_num_str(text))
    return nums[-1] if nums else ""


def _verify_exact_rational(raw_response: str, expected_str: str) -> bool:
    """Zero-float exact comparison using Python's fractions.Fraction."""
    extracted = _extract_final_answer(raw_response)
    if not extracted:
        return False

    cleaned = extracted.replace(",", "").replace(" ", "")
    frac_match = re.search(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if frac_match:
        cleaned = f"{frac_match.group(1)}/{frac_match.group(2)}"

    tok_match = re.search(r"-?\d+(?:/\d+)?(?:\.\d+)?", cleaned)
    if not tok_match:
        return False

    try:
        return Fraction(tok_match.group(0)) == Fraction(expected_str)
    except (ValueError, ZeroDivisionError):
        return False


def _check_word_constraints(text: str, constraints: dict[str, Any]) -> bool:
    has_required = all(word in text for word in constraints.get("required_words", []))
    has_no_forbidden = all(word not in text for word in constraints.get("forbidden_words", []))
    return has_required and has_no_forbidden


def _check_json_constraint(text: str, constraints: dict[str, Any]) -> bool:
    if not constraints.get("json_only"):
        return True
    cleaned = text
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.S | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        obj = json.loads(cleaned)
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != set(constraints.get("required_json_keys", [])):
        return False
    list_key = constraints.get("json_list_key")
    if list_key:
        val = obj.get(list_key)
        return isinstance(val, list) and len(val) == constraints.get("json_list_len")
    return True


def _check_structure_constraints(text: str, constraints: dict[str, Any]) -> bool:
    if "exact_bullets" in constraints:
        dash_bullets = [ln for ln in text.splitlines() if re.match(r"^\s*-\s+\S", ln)]
        if len(dash_bullets) != constraints["exact_bullets"]:
            return False
    if "exact_ending" in constraints and not text.rstrip().endswith(constraints["exact_ending"]):
        return False
    if constraints.get("has_angle_title") and not re.search(r"<<[^<>\n]{2,120}>>", text):
        return False
    if "exact_paragraphs" in constraints:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != constraints["exact_paragraphs"]:
            return False
    if "min_words" in constraints or "max_words" in constraints:
        wc = len(re.findall(r"\S+", text))
        if wc < constraints.get("min_words", 0) or wc > constraints.get("max_words", 10**9):
            return False
    return True


def _verify_ifeval_constraints(raw_response: str, constraints_json: str) -> bool:
    """Deterministic multi-constraint verifier for Arabic instruction-following prompts."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return False
    constraints = json.loads(constraints_json)
    return (
        _check_word_constraints(text, constraints)
        and _check_json_constraint(text, constraints)
        and _check_structure_constraints(text, constraints)
    )


def arab_rlvr_prompt_fn(line: dict[str, Any], task_name: str | None = None) -> Doc:
    """Convert a MizanBench/ArabRLVR-Test row into a Lighteval Doc."""
    return Doc(
        task_name=task_name,
        query=str(line["prompt"]),
        choices=[str(line["expected"])],
        gold_index=0,
        specific={
            "id": str(line.get("id", "")),
            "domain": str(line.get("domain", "")),
            "verifier_type": str(line.get("verifier_type", "exact")),
        },
    )


class ArabRLVRMetric(SampleLevelComputation):
    """Deterministic exact-rational and Arabic-IFEval verifier for ArabRLVR-Test."""

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs: Any) -> float:
        prediction = model_response.final_text[0] if model_response.final_text else ""
        expected = doc.choices[0] if doc.choices else ""
        verifier_type = (doc.specific or {}).get("verifier_type", "exact")
        if verifier_type == "ifeval":
            return 1.0 if _verify_ifeval_constraints(prediction, expected) else 0.0
        return 1.0 if _verify_exact_rational(prediction, expected) else 0.0


arab_rlvr_exact_metric = SampleLevelMetric(
    metric_name="arab_rlvr_exact",
    higher_is_better=True,
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=ArabRLVRMetric(),
    corpus_level_fn=np.mean,
)


def _make_domain_filter(domain: str):
    return lambda row: row.get("domain") == domain


class ArabRLVRTask(LightevalTaskConfig):
    """Task configuration for the ArabRLVR-Test benchmark."""

    def __init__(self, domain: str | None = None):
        name = "arab_rlvr_all" if domain is None else f"arab_rlvr:{domain}"
        super().__init__(
            name=name,
            prompt_function=arab_rlvr_prompt_fn,
            hf_repo=ARAB_RLVR_REPO,
            hf_subset="default",
            hf_filter=_make_domain_filter(domain) if domain is not None else None,
            hf_avail_splits=["test"],
            evaluation_splits=["test"],
            few_shots_split=None,
            few_shots_select=None,
            generation_size=1024,
            stop_sequence=None,
            metrics=[arab_rlvr_exact_metric],
            version=1,
        )


TASKS_TABLE = [
    ArabRLVRTask(domain=None),
    *[ArabRLVRTask(domain=dom) for dom in ARAB_RLVR_DOMAINS],
]
