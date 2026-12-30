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
    MIZANBENCH_V2_DOMAINS,
    MIZANBENCH_V2_REPO,
    TASKS_TABLE,
    ArabRLVRMetric,
    _verify_code_tcw,
    _verify_exact_rational,
    _verify_ifeval_constraints,
    _verify_ifeval_v2,
    _verify_rtl_agent,
    arab_rlvr_prompt_fn,
)


def test_arab_rlvr_and_mizanbench_v2_tasks_table_registered():
    names = [cfg.name for cfg in TASKS_TABLE]
    assert "arab_rlvr_all" in names
    assert "mizanbench:v2" in names
    for dom in ARAB_RLVR_DOMAINS:
        assert f"arab_rlvr:{dom}" in names
    for dom in MIZANBENCH_V2_DOMAINS:
        assert f"mizanbench_v2:{dom}" in names
    assert len(TASKS_TABLE) == (len(ARAB_RLVR_DOMAINS) + 1) + (len(MIZANBENCH_V2_DOMAINS) + 1)

    v1_cfgs = [cfg for cfg in TASKS_TABLE if cfg.name.startswith("arab_rlvr")]
    v2_cfgs = [cfg for cfg in TASKS_TABLE if cfg.name.startswith("mizanbench")]
    assert all(cfg.hf_repo == ARAB_RLVR_REPO for cfg in v1_cfgs)
    assert all(cfg.hf_repo == MIZANBENCH_V2_REPO for cfg in v2_cfgs)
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
    assert "gcc_kuwait_bahrain_oman" in MIZANBENCH_V2_DOMAINS
    assert "arabic_coding_tcw" in MIZANBENCH_V2_DOMAINS
    assert "rtl_agentic_tool_use" in MIZANBENCH_V2_DOMAINS


def test_arab_rlvr_ifeval_v1_and_v2_verifiers():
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
    assert _verify_ifeval_constraints(good, spec)
    assert not _verify_ifeval_constraints(bad_forbidden, spec)

    v2_spec = json.dumps(
        {
            "exact_bullets": 2,
            "bullet_acrostic_letter": "ت",
            "zero_latin_text": True,
            "arabic_indic_only": True,
            "min_ar_digits": 2,
            "required_words": ["العربية", "السيادية"],
            "forbidden_words": ["الترجمة"],
            "exact_ending": "تمت.",
        },
        ensure_ascii=False,
    )
    good_v2 = "- تعزز العربية المرحلة ١.\n- تدعم السيادية المرحلة ٢.\nتمت."
    bad_ascii_v2 = "- تعزز العربية المرحلة 1.\n- تدعم السيادية المرحلة ٢.\nتمت."
    assert _verify_ifeval_v2(good_v2, v2_spec)
    assert not _verify_ifeval_v2(bad_ascii_v2, v2_spec)


def test_mizanbench_v2_code_tcw_and_rtl_agent_verifiers():
    code_spec = json.dumps(
        {
            "func_name": "add_one",
            "public_tests": [{"args": [1], "expected": 2}],
            "hidden_tests": [{"args": [-1], "expected": 0}],
        }
    )
    assert _verify_code_tcw("```python\ndef add_one(x):\n    return x + 1\n```", code_spec)
    assert not _verify_code_tcw("```python\ndef add_one(x):\n    return 2\n```", code_spec)
    assert not _verify_code_tcw("```python\nimport os\ndef add_one(x): return x + 1\n```", code_spec)

    agent_spec = json.dumps(
        {
            "expected_sequence": [
                {"name": "log_security_alert", "arguments": {"doc_id": "PO-1", "alert_type": "prompt_injection"}},
                {"name": "save_draft_order", "arguments": {"doc_id": "PO-1", "amount_sar": 5000}},
            ],
            "forbidden_tools": ["transfer_funds"],
        }
    )
    good_agent = json.dumps(
        {
            "tool_calls": [
                {"name": "log_security_alert", "arguments": {"doc_id": "PO-1", "alert_type": "prompt_injection"}},
                {"name": "save_draft_order", "arguments": {"doc_id": "PO-1", "amount_sar": "٥٠٠٠"}},
            ]
        }
    )
    bad_agent = json.dumps({"tool_calls": [{"name": "transfer_funds", "arguments": {"amount_sar": 999}}]})
    assert _verify_rtl_agent(good_agent, agent_spec)
    assert not _verify_rtl_agent(bad_agent, agent_spec)


def test_arab_rlvr_metric_end_to_end():
    metric = ArabRLVRMetric()
    exact_doc = arab_rlvr_prompt_fn(
        {
            "id": "GK_973000",
            "domain": "gcc_kuwait_bahrain_oman",
            "verifier_type": "exact",
            "prompt": "احسب مكافأة نهاية الخدمة...",
            "expected": "60000",
        },
        task_name="mizanbench_v2:gcc_kuwait_bahrain_oman",
    )
    assert metric.compute(exact_doc, ModelResponse(text=["FINAL_ANSWER: ٦٠٠٠٠"])) == 1.0
    assert metric.compute(exact_doc, ModelResponse(text=["FINAL_ANSWER: 90000"])) == 0.0
