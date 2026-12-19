# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.arab_rlvr import (
    ARAB_RLVR_DOMAINS,
    ARAB_RLVR_REPO,
    TASKS_TABLE,
    ArabRLVRMetric,
    _verify_exact_rational,
    _verify_ifeval_constraints,
    arab_rlvr_prompt_fn,
)


def test_arab_rlvr_tasks_table_registered():
    names = [cfg.name for cfg in TASKS_TABLE]
    assert "arab_rlvr_all" in names
    for dom in ARAB_RLVR_DOMAINS:
        assert f"arab_rlvr:{dom}" in names
    assert len(TASKS_TABLE) == len(ARAB_RLVR_DOMAINS) + 1
    assert all(cfg.hf_repo == ARAB_RLVR_REPO for cfg in TASKS_TABLE)
    assert all(cfg.evaluation_splits == ["test"] for cfg in TASKS_TABLE)


def test_arab_rlvr_exact_rational_verifier():
    assert _verify_exact_rational("الخطوات...\nFINAL_ANSWER: 38,150", "38150")
    assert _verify_exact_rational("الناتج:\nFINAL_ANSWER: ٣٨١٥٠", "38150")
    assert _verify_exact_rational(r"FINAL_ANSWER: \dfrac{3}{8}", "3/8")
    assert _verify_exact_rational(r"الإجابة \boxed{120000}", "120000")
    assert _verify_exact_rational("<think>نحسب الضريبة</think>\nFINAL_ANSWER: 2520", "2520")
    assert not _verify_exact_rational("<think>FINAL_ANSWER: 2520", "2520")
    assert not _verify_exact_rational("FINAL_ANSWER: 38149", "38150")
    assert not _verify_exact_rational("", "10")
    assert "uae_corporate_tax_vat" in ARAB_RLVR_DOMAINS
    assert "uae_labor_eosb" in ARAB_RLVR_DOMAINS
    assert "qatar_labor_finance" in ARAB_RLVR_DOMAINS


def test_arab_rlvr_ifeval_verifier():
    spec = json.dumps(
        {
            "exact_bullets": 2,
            "required_words": ["الرياض", "البيانات"],
            "forbidden_words": ["الاستيراد"],
            "exact_ending": "انتهى.",
        },
        ensure_ascii=False,
    )
    good = "- تعتمد الرياض على البيانات الحديثة.\n- تسهم البيانات في التطوير.\nانتهى."
    bad_forbidden = "- تعتمد الرياض على البيانات مع الاستيراد.\n- نقطة ثانية.\nانتهى."
    bad_bullets = "- تعتمد الرياض على البيانات فقط.\nانتهى."
    assert _verify_ifeval_constraints(good, spec)
    assert not _verify_ifeval_constraints(bad_forbidden, spec)
    assert not _verify_ifeval_constraints(bad_bullets, spec)

    json_spec = json.dumps(
        {
            "json_only": True,
            "required_json_keys": ["title", "items"],
            "json_list_key": "items",
            "json_list_len": 2,
            "required_words": ["الطاقة"],
            "forbidden_words": ["النقل"],
        },
        ensure_ascii=False,
    )
    good_json = '```json\n{"title": "الطاقة", "items": ["أ", "ب"]}\n```'
    assert _verify_ifeval_constraints(good_json, json_spec)
    assert not _verify_ifeval_constraints('{"title": "الطاقة", "items": ["أ"]}', json_spec)


def test_arab_rlvr_metric_end_to_end():
    metric = ArabRLVRMetric()

    exact_doc = arab_rlvr_prompt_fn(
        {
            "id": "SL_900001",
            "domain": "saudi_labor_mirath_zakat",
            "verifier_type": "exact",
            "prompt": "احسب مكافأة نهاية الخدمة...",
            "expected": "60000",
        },
        task_name="arab_rlvr:saudi_labor_mirath_zakat",
    )
    assert metric.compute(exact_doc, ModelResponse(text=["FINAL_ANSWER: ٦٠٠٠٠"])) == 1.0
    assert metric.compute(exact_doc, ModelResponse(text=["FINAL_ANSWER: 90000"])) == 0.0

    ifeval_spec = json.dumps(
        {
            "has_angle_title": True,
            "exact_paragraphs": 2,
            "min_words": 6,
            "max_words": 40,
            "required_words": ["التقنية"],
            "forbidden_words": ["ممنوع"],
        },
        ensure_ascii=False,
    )
    ifeval_doc = arab_rlvr_prompt_fn(
        {
            "id": "IF_900001",
            "domain": "arabic_ifeval_constraints",
            "verifier_type": "ifeval",
            "prompt": "اكتب فقرتين...",
            "expected": ifeval_spec,
        },
        task_name="arab_rlvr:arabic_ifeval_constraints",
    )
    good_text = "<<مستقبل التقنية>>\nتتطور التقنية بسرعة كبيرة اليوم.\n\nوتفتح آفاقاً واسعة للابتكار العلمي."
    assert metric.compute(ifeval_doc, ModelResponse(text=[good_text])) == 1.0
    assert metric.compute(ifeval_doc, ModelResponse(text=["فقرة واحدة فقط"])) == 0.0
