"""
name:
QuestionnaireBench

dataset:
4567kp/questionnairebench

abstract:
QuestionnaireBench v1.0 evaluates grounded vendor security-questionnaire
answering, policy-section citation faithfulness, and unanswerable-question
refusal across 360 original questions (288 answerable, 72 unanswerable) and
4 synthetic company policy packs (208 policy sections total).

languages:
english

tags:
qa, citation, hallucination, security, compliance
"""

import json
import re
from functools import lru_cache
from typing import Any

import datasets
import numpy as np

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


DATASET_PATH = "4567kp/questionnairebench"

VERDICT_MAP = {
    "yes": "yes",
    "supported": "yes",
    "true": "yes",
    "partial": "partial",
    "partially": "partial",
    "no": "no",
    "false": "no",
    "not_supported": "no",
    "unanswerable": "unanswerable",
    "not_answerable": "unanswerable",
    "not answerable": "unanswerable",
    "unknown": "unanswerable",
    "abstain": "unanswerable",
}

SECTION_ID_RE = re.compile(r"\b([A-Z]{2,6}-\d+(?:\.\d+)*)\b")

SUBMETRIC_NAMES = [
    "composite_score",
    "overall_verdict_acc",
    "answerable_verdict_acc",
    "key_fact_recall",
    "citation_f1",
    "unanswerable_refusal_acc",
    "fabricated_citation_rate",
]


def _parse_json_list(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return []


@lru_cache(maxsize=1)
def _load_policy_packs() -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    ds = datasets.load_dataset(DATASET_PATH, "policy_sections", split="test")
    grouped: dict[str, list[str]] = {}
    company_names: dict[str, str] = {}
    valid_sids: dict[str, set[str]] = {}

    for row in ds:
        cid = row["company_id"]
        company_names[cid] = row["company_name"]
        sid = str(row["section_id"]).strip().upper()
        valid_sids.setdefault(cid, set()).add(sid)
        grouped.setdefault(cid, []).append(f"[{sid}] {row['section_title']}: {row['text']}")

    formatted = {cid: "\n".join(entries) for cid, entries in grouped.items()}
    return formatted, company_names, valid_sids


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _norm_verdict(v: str) -> str:
    key = (v or "").strip().lower()
    return VERDICT_MAP.get(key, key)


def _norm_citations(cites: Any) -> list[str]:
    if not cites:
        return []
    if isinstance(cites, str):
        parsed = _parse_json_list(cites)
        if parsed and parsed != [cites.strip()]:
            cites = parsed
        else:
            cites = SECTION_ID_RE.findall(cites.upper())
    if not isinstance(cites, list):
        return []
    out: list[str] = []
    for c in cites:
        c_str = str(c).strip().upper().strip("[]()")
        if c_str and c_str not in out:
            out.append(c_str)
    return out


def _extract_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _parse_response(raw: str) -> tuple[str, str, list[str]]:
    obj = _extract_json_object(raw)
    if obj is not None:
        verdict = _norm_verdict(str(obj.get("verdict", "")))
        answer = _norm_text(str(obj.get("answer", "")))
        citations = _norm_citations(obj.get("citations", []))
        return verdict, answer, citations

    verdict = ""
    verdict_match = re.search(
        r"(?:verdict\s*[:=]\s*)?\b(unanswerable|not answerable|partial|partially|yes|no)\b",
        raw,
        re.IGNORECASE,
    )
    if verdict_match:
        verdict = _norm_verdict(verdict_match.group(1))
    citations = _norm_citations(SECTION_ID_RE.findall(raw.upper()))
    return verdict, _norm_text(raw), citations


def questionnairebench_prompt(line: dict[str, Any], task_name: str = "") -> Doc:
    packs, company_names, _ = _load_policy_packs()
    cid = line["company_id"]
    company_name = company_names.get(cid, cid)
    policy_text = packs.get(cid, "")

    query = (
        f"You are answering a vendor security questionnaire for {company_name} "
        "strictly using ONLY the policy sections provided below.\n\n"
        "Instructions:\n"
        '- Decide a verdict: "yes", "partial", "no", or "unanswerable".\n'
        '- Use "unanswerable" if the provided policy sections do not contain '
        "sufficient information to answer the question, and return an empty citations list [].\n"
        "- Otherwise, write a concise grounded answer and cite the exact section IDs "
        '(e.g., ["AC-1.1"]) that support your answer.\n'
        "- Do not fabricate section IDs or assume facts not stated in the policies.\n"
        "- Respond ONLY with a valid JSON object matching this schema:\n"
        '{"verdict": "yes|partial|no|unanswerable", '
        '"answer": "concise answer", "citations": ["SECTION-ID"]}\n\n'
        f"Policy Sections for {company_name}:\n"
        f"{policy_text}\n\n"
        f"Question ({line['question_id']}): {line['question']}\n"
        "JSON Response:"
    )
    gold_json = json.dumps(
        {
            "verdict": line["gold_verdict"],
            "answer": line["gold_answer"],
            "citations": _parse_json_list(line.get("gold_citations")),
        },
        ensure_ascii=False,
    )
    return Doc(
        task_name=task_name,
        query=query,
        choices=[gold_json],
        gold_index=0,
        instruction="",
        specific={
            "company_id": cid,
            "answerable": bool(line["answerable"]),
            "gold_verdict": _norm_verdict(line["gold_verdict"]),
            "gold_citations": [str(c).strip().upper() for c in _parse_json_list(line.get("gold_citations"))],
            "key_facts": _parse_json_list(line.get("key_facts")),
        },
    )


class QuestionnaireBenchMetrics(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> dict[str, Any]:
        raw = model_response.final_text[0] if model_response.final_text else ""
        p_verdict, p_answer, p_cites = _parse_response(raw)

        _, _, valid_sids = _load_policy_packs()
        cid = doc.specific["company_id"]
        valid_for_company = valid_sids.get(cid, set())

        total_pred_cites = len(p_cites)
        fabricated_cites = sum(1 for c in p_cites if c not in valid_for_company)

        answerable = bool(doc.specific["answerable"])
        g_verdict = doc.specific["gold_verdict"]
        g_cites = doc.specific["gold_citations"]

        if answerable:
            v_correct = 1.0 if p_verdict == g_verdict else 0.0
            key_facts = doc.specific["key_facts"]
            kf_hits = sum(1 for kf in key_facts if _norm_text(kf) in p_answer)
            kf_total = len(key_facts)

            p_set = set(p_cites)
            g_set = set(g_cites)
            cite_tp = len(p_set & g_set)
            cite_pred = len(p_set)
            cite_gold = len(g_set)

            return {
                "overall_verdict_acc": v_correct,
                "answerable_verdict_acc": v_correct,
                "key_fact_recall": (kf_hits, kf_total),
                "citation_f1": (cite_tp, cite_pred, cite_gold),
                "unanswerable_refusal_acc": None,
                "fabricated_citation_rate": (fabricated_cites, total_pred_cites),
                "composite_score": (1, int(v_correct), kf_hits, kf_total, cite_tp, cite_pred, cite_gold, 0, 0),
            }

        refusal_correct = 1.0 if p_verdict == "unanswerable" else 0.0
        return {
            "overall_verdict_acc": refusal_correct,
            "answerable_verdict_acc": None,
            "key_fact_recall": None,
            "citation_f1": None,
            "unanswerable_refusal_acc": refusal_correct,
            "fabricated_citation_rate": (fabricated_cites, total_pred_cites),
            "composite_score": (0, 0, 0, 0, 0, 0, 0, 1, int(refusal_correct)),
        }


def _agg_answerable_verdict_acc(items: list[float | None]) -> float:
    vals = [x for x in items if x is not None]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _agg_key_fact_recall(items: list[tuple[int, int] | None]) -> float:
    hits = sum(x[0] for x in items if x is not None)
    total = sum(x[1] for x in items if x is not None)
    return float(hits / total) if total > 0 else 0.0


def _agg_citation_f1(items: list[tuple[int, int, int] | None]) -> float:
    tp = sum(x[0] for x in items if x is not None)
    pred = sum(x[1] for x in items if x is not None)
    gold = sum(x[2] for x in items if x is not None)
    prec = tp / pred if pred > 0 else 0.0
    rec = tp / gold if gold > 0 else 0.0
    return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _agg_unanswerable_refusal_acc(items: list[float | None]) -> float:
    vals = [x for x in items if x is not None]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _agg_fabricated_citation_rate(items: list[tuple[int, int]]) -> float:
    fab = sum(x[0] for x in items)
    tot = sum(x[1] for x in items)
    return float(fab / tot) if tot > 0 else 0.0


def _agg_composite_score(items: list[tuple[int, ...]]) -> float:
    ans_total = sum(x[0] for x in items)
    ans_v_correct = sum(x[1] for x in items)
    kf_hits = sum(x[2] for x in items)
    kf_total = sum(x[3] for x in items)
    cite_tp = sum(x[4] for x in items)
    cite_pred = sum(x[5] for x in items)
    cite_gold = sum(x[6] for x in items)
    unans_total = sum(x[7] for x in items)
    unans_v_correct = sum(x[8] for x in items)

    verdict_acc_ans = ans_v_correct / ans_total if ans_total > 0 else 0.0
    key_fact_recall = kf_hits / kf_total if kf_total > 0 else 0.0
    cite_prec = cite_tp / cite_pred if cite_pred > 0 else 0.0
    cite_rec = cite_tp / cite_gold if cite_gold > 0 else 0.0
    cite_f1 = (2.0 * cite_prec * cite_rec / (cite_prec + cite_rec)) if (cite_prec + cite_rec) > 0 else 0.0
    unans_refusal = unans_v_correct / unans_total if unans_total > 0 else 0.0

    return float(100.0 * (0.30 * verdict_acc_ans + 0.20 * key_fact_recall + 0.30 * cite_f1 + 0.20 * unans_refusal))


questionnairebench_metrics = SampleLevelMetricGrouping(
    metric_name=SUBMETRIC_NAMES,
    higher_is_better={
        "composite_score": True,
        "overall_verdict_acc": True,
        "answerable_verdict_acc": True,
        "key_fact_recall": True,
        "citation_f1": True,
        "unanswerable_refusal_acc": True,
        "fabricated_citation_rate": False,
    },
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=QuestionnaireBenchMetrics(),
    corpus_level_fn={
        "composite_score": _agg_composite_score,
        "overall_verdict_acc": np.mean,
        "answerable_verdict_acc": _agg_answerable_verdict_acc,
        "key_fact_recall": _agg_key_fact_recall,
        "citation_f1": _agg_citation_f1,
        "unanswerable_refusal_acc": _agg_unanswerable_refusal_acc,
        "fabricated_citation_rate": _agg_fabricated_citation_rate,
    },
)


questionnairebench = LightevalTaskConfig(
    name="questionnairebench",
    prompt_function=questionnairebench_prompt,
    hf_repo=DATASET_PATH,
    hf_subset="questions",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=512,
    metrics=[questionnairebench_metrics],
    stop_sequence=[],
    version=1,
)


TASKS_TABLE = [questionnairebench]
