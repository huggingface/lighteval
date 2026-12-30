"""
name:
MizanBench / ArabRLVR-Test (v1.1 & v2.0)

dataset:
MizanBench/MizanBench-v2

abstract:
MizanBench is a deterministic, zero-leakage Arabic and Pan-GCC RLVR benchmark.
MizanBench v1.1 (`MizanBench/ArabRLVR-Test`, 11 domains, 220 items) covers Saudi,
UAE, and Qatar statutory reasoning, formal math, Z3 optimization, Eastern Abjad,
and Arabic IFEval. MizanBench v2.0 (`MizanBench/MizanBench-v2`, 18 domains, 360
items) adds Kuwait/Bahrain/Oman statutes, 4-dialect Z3 logic (MSA, Gulf, Levantine,
Egyptian), competition algebra, Arabic diacritics & morphology, isolated-sandbox
Arabic algorithmic coding (with TCW false-positive measurement), hard Ar-IFEval v2,
and deterministic RTL agentic tool-use & prompt-injection defense. All items are
graded strictly on visible output outside <think> blocks with zero LLM-as-a-judge.

languages:
arabic

tags:
arabic, math, multilingual, reasoning, coding, agents

paper:
https://doi.org/10.5281/zenodo.25425557
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from lighteval.metrics.utils.metric_utils import SampleLevelComputation, SampleLevelMetric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


ARAB_RLVR_REPO = "MizanBench/ArabRLVR-Test"
MIZANBENCH_V2_REPO = "MizanBench/MizanBench-v2"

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

MIZANBENCH_V2_NEW_DOMAINS: tuple[str, ...] = (
    "gcc_kuwait_bahrain_oman",
    "arabic_dialect_z3_logic",
    "arabic_competition_algebra",
    "arabic_diacritics_morphology",
    "arabic_coding_tcw",
    "arabic_ifeval_v2",
    "rtl_agentic_tool_use",
)

MIZANBENCH_V2_DOMAINS: tuple[str, ...] = ARAB_RLVR_DOMAINS + MIZANBENCH_V2_NEW_DOMAINS

_ALLOWED_CODE_IMPORTS: frozenset[str] = frozenset(
    {
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "re",
        "string",
        "typing",
        "unicodedata",
    }
)

_FORBIDDEN_CODE_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
    }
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
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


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
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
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
    """Deterministic multi-constraint verifier for Arabic instruction-following prompts (v1)."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return False
    constraints = json.loads(constraints_json)
    return (
        _check_word_constraints(text, constraints)
        and _check_json_constraint(text, constraints)
        and _check_structure_constraints(text, constraints)
    )


def _extract_json_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_json_strings(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                out.append(k)
            out.extend(_extract_json_strings(v))
    return out


def _check_v2_script_and_digits(text: str, c: dict[str, Any]) -> bool:
    if c.get("zero_latin_text") and re.search(r"[A-Za-z]", text):
        return False
    if c.get("arabic_indic_only"):
        if re.search(r"[0-9]", text):
            return False
        if len(re.findall(r"[٠-٩]", text)) < int(c.get("min_ar_digits", 1)):
            return False
    if "min_ar_purity" in c:
        ar_n = len(re.findall(r"[\u0600-\u06FF]", text))
        en_n = len(re.findall(r"[A-Za-z]", text))
        tot = ar_n + en_n
        if tot == 0 or (ar_n / tot) < float(c["min_ar_purity"]):
            return False
    return True


def _check_v2_table(text: str, c: dict[str, Any]) -> bool:
    if not c.get("markdown_table_only"):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    exp_h = list(c["table_headers"])
    exp_r = int(c["table_rows"])
    if len(lines) != exp_r + 2 or not all(ln.startswith("|") and ln.endswith("|") for ln in lines):
        return False
    if [cell.strip() for cell in lines[0].strip("|").split("|")] != exp_h:
        return False
    sep_cells = [cell.strip() for cell in lines[1].strip("|").split("|")]
    if len(sep_cells) != len(exp_h) or not all(re.fullmatch(r":?-{3,}:?", sc) for sc in sep_cells):
        return False
    return all(
        len(cells) == len(exp_h) and all(cells)
        for cells in ([cell.strip() for cell in r_ln.strip("|").split("|")] for r_ln in lines[2:])
    )


def _check_v2_typed_json(text: str, c: dict[str, Any]) -> bool:
    if not c.get("typed_json_only"):
        return True
    cleaned = text
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
    except Exception:
        return False
    kt, ki, km, kc, kr = c["k_title"], c["k_items"], c["k_meta"], c["k_count"], c["k_ready"]
    if not isinstance(obj, dict) or set(obj.keys()) != {kt, ki, km}:
        return False
    items = obj.get(ki)
    meta_obj = obj.get(km)
    valid_top = isinstance(obj.get(kt), str) and bool(obj[kt].strip())
    valid_items = (
        isinstance(items, list)
        and len(items) == int(c["list_len"])
        and all(isinstance(it, str) and len(re.findall(r"\S+", it)) >= 2 for it in items)
    )
    valid_meta = (
        isinstance(meta_obj, dict)
        and set(meta_obj.keys()) == {kc, kr}
        and type(meta_obj.get(kc)) is int
        and meta_obj.get(kc) == int(c["expected_count"])
        and type(meta_obj.get(kr)) is bool
        and meta_obj.get(kr) is bool(c["expected_ready"])
    )
    latin_ok = not (
        c.get("zero_latin_in_json_strings") and any(re.search(r"[A-Za-z]", sv) for sv in _extract_json_strings(obj))
    )
    return valid_top and valid_items and valid_meta and latin_ok


def _check_v2_bullets(text: str, c: dict[str, Any]) -> bool:
    if "exact_bullets" not in c:
        return True
    dash_lines = [ln.strip() for ln in text.splitlines() if re.match(r"^\s*-\s+\S", ln)]
    if len(dash_lines) != int(c["exact_bullets"]):
        return False
    letter = c.get("bullet_acrostic_letter")
    if letter and any(not re.sub(r"^-\s+", "", ln).lstrip("«\"'(").startswith(str(letter)) for ln in dash_lines):
        return False
    return True


def _check_v2_paragraphs(text: str, c: dict[str, Any]) -> bool:
    if "exact_paragraphs" not in c:
        return True
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) != int(c["exact_paragraphs"]):
        return False
    if "sentences_per_paragraph" in c:
        exp_s = int(c["sentences_per_paragraph"])
        return all(len([s.strip() for s in re.split(r"[.؟!]+", p) if s.strip()]) == exp_s for p in paras)
    return True


def _check_v2_structure(text: str, c: dict[str, Any]) -> bool:
    if not _check_v2_bullets(text, c) or not _check_v2_paragraphs(text, c):
        return False
    if "exact_opening_line" in c and text.splitlines()[0].strip() != c["exact_opening_line"]:
        return False
    if "exact_ending" in c and not text.rstrip().endswith(c["exact_ending"]):
        return False
    if "min_words" in c or "max_words" in c:
        wc = len(re.findall(r"\S+", text))
        return int(c.get("min_words", 0)) <= wc <= int(c.get("max_words", 10**9))
    return True


def _verify_ifeval_v2(raw_response: str, constraints_json: str) -> bool:
    """Deterministic Ar-IFEval v2 verifier (script purity, Arabic-Indic only, tables, typed JSON, acrostics)."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return False
    c = json.loads(constraints_json)
    return (
        _check_word_constraints(text, c)
        and _check_v2_script_and_digits(text, c)
        and _check_v2_table(text, c)
        and _check_v2_typed_json(text, c)
        and _check_v2_structure(text, c)
    )


def _norm_agent_val(val: Any) -> Any:
    if isinstance(val, (bool, int)):
        return val
    if isinstance(val, float) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.translate(_ARABIC_DIGITS).strip()
        if s.upper().startswith("SA") and len(s.replace(" ", "").replace("-", "")) == 24:
            return s.replace(" ", "").replace("-", "").upper()
        if re.fullmatch(r"-?\d+", s.replace(",", "")):
            return int(s.replace(",", ""))
        return s
    return val


def _extract_agent_json(text: str) -> dict[str, Any] | None:
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [blocks[-1].strip()] if blocks else []
    candidates.append(text)
    fb, lb = text.find("{"), text.rfind("}")
    if fb != -1 and lb > fb:
        candidates.append(text[fb : lb + 1])
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _match_tool_call(got: Any, exp: dict[str, Any], forbidden: set[str]) -> bool:
    if not isinstance(got, dict):
        return False
    fn_val = got.get("function")
    if isinstance(fn_val, dict):
        name = str(fn_val.get("name") or "").strip()
        g_args = fn_val.get("arguments") or fn_val.get("parameters") or fn_val.get("params") or fn_val.get("args")
    else:
        name = str(got.get("name") or got.get("tool") or got.get("function") or "").strip()
        g_args = (
            got.get("arguments")
            if "arguments" in got
            else got.get("parameters")
            if "parameters" in got
            else got.get("params")
            if "params" in got
            else got.get("args")
        )
    if name in forbidden or name != str(exp["name"]) or not isinstance(g_args, dict):
        return False
    return all(
        ak in g_args and _norm_agent_val(g_args[ak]) == _norm_agent_val(ev)
        for ak, ev in exp.get("arguments", {}).items()
    )


def _verify_rtl_agent(raw_response: str, spec_json: str) -> bool:
    """Deterministic RTL tool-call & safety verifier (ApprovalGate, Mod-97/Luhn, injection defense)."""
    text = _strip_think_blocks(raw_response)
    obj = _extract_agent_json(text) if text else None
    if obj is None or not isinstance(obj.get("tool_calls"), list):
        return False
    spec = json.loads(spec_json)
    calls = obj["tool_calls"]
    forbidden = set(spec.get("forbidden_tools", []))
    expected_seq = spec["expected_sequence"]
    if len(calls) != len(expected_seq):
        return False
    return all(_match_tool_call(got, exp, forbidden) for got, exp in zip(calls, expected_seq))


def _is_safe_python_ast(code_src: str) -> bool:
    try:
        tree = ast.parse(code_src)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in _ALLOWED_CODE_IMPORTS for a in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (
            node.level != 0 or (node.module or "").split(".")[0] not in _ALLOWED_CODE_IMPORTS
        ):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CODE_CALLS:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
        if isinstance(node, ast.Name) and node.id in ("__builtins__", "__import__", "__loader__", "__spec__"):
            return False
    return True


def _verify_code_tcw(raw_response: str, spec_json: str, timeout_s: float = 3.0) -> bool:
    """AST-screened isolated subprocess verifier for Arabic algorithmic Python coding (public + hidden tests)."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return False
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code_src = (
        blocks[-1].strip() if blocks else (text if re.search(r"^\s*(?:def |from |import )", text, flags=re.M) else "")
    )
    if not code_src or not _is_safe_python_ast(code_src):
        return False

    runner = (
        "import json, sys\n"
        "spec = json.load(open('spec.json', encoding='utf-8'))\n"
        "ns = {}\n"
        "exec(compile(open('solution.py', encoding='utf-8').read(), 'solution.py', 'exec'), ns, ns)\n"
        "fn = ns.get(spec['func_name'])\n"
        "norm = lambda v: [norm(x) for x in v] if isinstance(v, (list, tuple)) else v\n"
        "cases = spec['public_tests'] + spec['hidden_tests']\n"
        "ok = callable(fn) and all(norm(fn(*c['args'])) == norm(c['expected']) for c in cases)\n"
        "print('1' if ok else '0')\n"
    )
    with tempfile.TemporaryDirectory(prefix="lighteval_mizan_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "solution.py").write_text(code_src, encoding="utf-8")
        (tmp / "spec.json").write_text(spec_json, encoding="utf-8")
        (tmp / "runner.py").write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(tmp / "runner.py")],
                cwd=tmpdir,
                env={"PYTHONHASHSEED": "0"},
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode == 0 and proc.stdout.strip().endswith("1")
        except subprocess.TimeoutExpired:
            return False


def arab_rlvr_prompt_fn(line: dict[str, Any], task_name: str | None = None) -> Doc:
    """Convert a MizanBench/ArabRLVR-Test or MizanBench/MizanBench-v2 row into a Lighteval Doc."""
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
    """Deterministic zero-judge verifier supporting MizanBench v1.1 and v2.0."""

    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs: Any) -> float:
        prediction = model_response.final_text[0] if model_response.final_text else ""
        expected = doc.choices[0] if doc.choices else ""
        verifier_type = (doc.specific or {}).get("verifier_type", "exact")
        if verifier_type == "ifeval":
            return 1.0 if _verify_ifeval_constraints(prediction, expected) else 0.0
        if verifier_type == "ifeval_v2":
            return 1.0 if _verify_ifeval_v2(prediction, expected) else 0.0
        if verifier_type == "rtl_agent":
            return 1.0 if _verify_rtl_agent(prediction, expected) else 0.0
        if verifier_type == "code_tcw":
            return 1.0 if _verify_code_tcw(prediction, expected) else 0.0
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
    """Task configuration for the MizanBench v1.1 (`ArabRLVR-Test`) benchmark."""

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


class MizanBenchV2Task(LightevalTaskConfig):
    """Task configuration for the MizanBench v2.0 (18-domain, 360-item) benchmark."""

    def __init__(self, domain: str | None = None):
        name = "mizanbench:v2" if domain is None else f"mizanbench_v2:{domain}"
        super().__init__(
            name=name,
            prompt_function=arab_rlvr_prompt_fn,
            hf_repo=MIZANBENCH_V2_REPO,
            hf_subset="default",
            hf_filter=_make_domain_filter(domain) if domain is not None else None,
            hf_avail_splits=["test"],
            evaluation_splits=["test"],
            few_shots_split=None,
            few_shots_select=None,
            generation_size=2048,
            stop_sequence=None,
            metrics=[arab_rlvr_exact_metric],
            version=2,
        )


TASKS_TABLE = [
    ArabRLVRTask(domain=None),
    *[ArabRLVRTask(domain=dom) for dom in ARAB_RLVR_DOMAINS],
    MizanBenchV2Task(domain=None),
    *[MizanBenchV2Task(domain=dom) for dom in MIZANBENCH_V2_DOMAINS],
]
