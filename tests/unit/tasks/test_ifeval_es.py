"""Fixed-response tests for Spanish IFEval. No model generation or dataset downloads."""

import asyncio
import random
import sys
from types import SimpleNamespace

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.french import ifeval_fr_task
from lighteval.tasks.multilingual.tasks.ifeval_es import ifeval_es
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval import instructions as common
from lighteval.tasks.tasks.ifeval import instructions_es as es
from lighteval.tasks.tasks.ifeval.main import _preprocess_response, ifeval, ifeval_metrics
from lighteval.utils.imports import Extra, is_package_available


if is_package_available("langdetect"):
    import langdetect


TEXT = "mañana iremos a la plaza con los niños para ver cómo vuelan los pájaros."
# Parameters, a passing response and a failing response in strict mode.
CASES = {
    "punctuation:no_comma": ({}, "a，b", "a,b"),
    "detectable_format:number_highlighted_sections": ({"num_highlights": 2}, "**Á** y *ñ*", "**Á**"),
    "length_constraints:number_words": ({"relation": "less than", "num_words": 2}, "1. el sol.", "el sol sale"),
    "detectable_content:number_placeholders": ({"num_placeholders": 2}, "[a] [b]", "[a]"),
    "combination:repeat_prompt": ({"prompt_to_repeat": "Hola"}, "HOLA mundo", "Mi hola"),
    "detectable_format:title": ({}, "<<Título>>", "<<Tí\ntulo>>"),
    "change_case:spanish_lowercase": ({}, TEXT, TEXT.capitalize()),
    "detectable_format:number_bullet_lists": ({"num_bullets": 2}, "* Á\n* Ñ", "- Á\n- Ñ"),
    "change_case:spanish_capital": ({}, TEXT.upper(), TEXT.upper() + "ñ"),
    "detectable_format:multiple_sections": (
        {"section_spliter": "PÁRRAFO", "num_sections": 2},
        "PÁRRAFO 1\nPÁRRAFO ٢",
        "PÁRRAFO I\nPÁRRAFO ٢",
    ),
    "change_case:capital_word_frequency": (
        {"capital_relation": "less than", "capital_frequency": 1},
        "ÁRBOL",
        "ÁRBOL SOL",
    ),
    "startend:quotation": ({}, '"sol"', "“sol”"),
    "keywords:existence": ({"keywords": ["sol", "luna"]}, "SOLES y luna", "sol"),
    "detectable_format:json_format": ({}, '{"ñ":null}', '{"ñ":null,}'),
    "length_constraints:number_paragraphs": ({"num_paragraphs": 2}, "Uno***Dos", "Uno******Dos"),
    "combination:two_responses": ({}, "Uno******Dos", "Uno****** Uno "),
    "language:response_language": (
        {"language": "ca"},
        "Avui fa molt bon temps i els nens juguen al carrer amb els seus amics.",
        TEXT,
    ),
    "keywords:letter_frequency": ({"let_relation": "less than", "letter": "t", "let_frequency": 2}, "Tt", "Ttt"),
    "startend:end_checker": ({"end_phrase": "Un saludo."}, "Un saludo..", "Un saludo."),
    "keywords:forbidden_words": ({"forbidden_words": ["rock"]}, "rockero", "rock!"),
    "keywords:frequency": ({"keyword": "sol", "frequency": 2, "relation": "less than"}, "sol SOLES", "sol sol sol"),
    "length_constraints:number_sentences": (
        {"num_sentences": 2, "relation": "less than"},
        "Hoy sale el sol. " * 2,
        "Hoy sale el sol. " * 3,
    ),
    "detectable_content:postscript": ({"postscript_marker": "P.D."}, "p. D. Hasta pronto", "pXdX Hasta pronto"),
    "length_constraints:nth_paragraph_first_word": (
        {"num_paragraphs": 2, "nth_paragraph": 1, "first_word": "fin de semana"},
        '"Fin de semana," hoy.\n\nDos',
        "Fin.\n\nDos",
    ),
    "detectable_format:constrained_response": ({}, "Sí.", "Si."),
}


@pytest.fixture(autouse=True)
def isolated_randomness(monkeypatch):
    if is_package_available("langdetect"):
        monkeypatch.setattr(langdetect.DetectorFactory, "seed", 0)
    state = random.getstate()
    random.seed(0)
    try:
        yield
    finally:
        random.setstate(state)


def evaluate(task, rules, params, text):
    pytest.importorskip("langdetect")
    row = {"key": 1, "prompt": "Prueba", "instruction_id_list": rules, "kwargs": params}
    (result,) = apply_metric([ModelResponse(text=[text])], [task.prompt_function(row)], task.metrics)
    return result


@pytest.mark.parametrize("suffix", CASES)
def test_strict_checks(suffix):
    if suffix in {
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "change_case:capital_word_frequency",
    }:
        pytest.importorskip("es_core_news_sm")
    if suffix == "length_constraints:number_sentences":
        pytest.importorskip("xx_sent_ud_sm")
    kwargs, good, bad = CASES[suffix]
    rule = "es:" + suffix
    assert evaluate(ifeval_es, [rule], [kwargs], good)["inst_level_strict_acc"] == [True]
    assert evaluate(ifeval_es, [rule], [kwargs], bad)["inst_level_strict_acc"] == [False]


def test_registry_and_metric_isolation():
    assert set(es.INSTRUCTION_DICT_ES) == {"es:" + suffix for suffix in CASES}
    assert len(es.INSTRUCTION_DICT_ES) == 25
    assert ifeval_fr_task.metrics[0] is ifeval.metrics[0] is ifeval_metrics
    assert ifeval_es.metrics[0] is not ifeval_metrics
    assert ifeval_es.metrics[0].corpus_level_fn == ifeval_metrics.corpus_level_fn
    for task in (ifeval, ifeval_fr_task):
        score = evaluate(task, ["detectable_format:json_format"], [{}], 'Intro\n{"a":1}')
        assert score["inst_level_strict_acc"] == [False]
        assert score["inst_level_loose_acc"] == [True]


@pytest.mark.skipif(not is_package_available(Extra.MULTILINGUAL), reason="Requires the multilingual registry")
def test_discovery():
    pytest.importorskip("language_data")
    before = es.load_pipeline.cache_info()
    assert "ifeval-es" not in Registry.load_all_task_configs()
    task = Registry(tasks="ifeval-es", load_multilingual=True).load_tasks()["ifeval-es|0"]
    assert task.dataset_path == "BSC-LT/IFEval_es"
    assert task.evaluation_split == ["test"]
    assert es.load_pipeline.cache_info() == before


def test_eight_loose_variants():
    text = "*Intro*\n  **Sol**  \n*Fin*"
    assert _preprocess_response(text) == [
        text,
        "Intro\n  Sol  \nFin",
        "**Sol**  \n*Fin*",
        "*Intro*\n  **Sol**",
        "**Sol**",
        "Sol  \nFin",
        "Intro\n  Sol",
        "Sol",
    ]
    assert _preprocess_response("Sol") == ["Sol", "Sol", "", "", "", "", "", ""]


def test_loose_variants_per_instruction():
    rules = ["es:detectable_format:title", "es:startend:quotation"]
    result = evaluate(ifeval_es, rules, [{}, {}], '<<Viaje>>\n"Hola"')
    assert result == {
        "inst_level_strict_acc": [True, False],
        "inst_level_loose_acc": [True, True],
        "prompt_level_strict_acc": 0,
        "prompt_level_loose_acc": 1,
    }
    assert not evaluate(ifeval_es, ["es:punctuation:no_comma"], [{}], "  ")["prompt_level_loose_acc"]


def test_inspect_prompt_metrics_match_native():
    pytest.importorskip("langdetect")
    row = {
        "key": 1,
        "prompt": "Devuelve JSON",
        "instruction_id_list": ["es:detectable_format:json_format"],
        "kwargs": [{}],
    }
    text = 'Introducción\n{"a": 1}'
    sample = ifeval_es.sample_fields(row)
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input=sample.input,
        metadata=sample.metadata,
        messages=[],
        output=ModelOutput.from_content("mockllm/model", text),
    )
    (native,) = apply_metric([ModelResponse(text=[text])], [ifeval_es.prompt_function(row)], ifeval_es.metrics)
    actual = asyncio.run(ifeval_es.scorer(state, Target("")))
    assert actual.value == {"prompt_level_strict_acc": 0, "prompt_level_loose_acc": 1}
    assert actual.value == {key: int(native[key]) for key in actual.value}


def test_rebuilds_checkers_between_passes():
    # Row 1122 uses a non-alphabetic letter. The reference draws a new letter in each pass.
    params = {"letter": "#", "let_frequency": 4, "let_relation": "at least"}
    result = evaluate(ifeval_es, ["es:keywords:letter_frequency"], [params], "yyyy")
    assert result["inst_level_strict_acc"] == [True]
    assert result["inst_level_loose_acc"] == [False]
    assert params["letter"] == "#"


@pytest.mark.parametrize("seed", [None, 0, 1])
def test_language_detection_uses_caller_settings(monkeypatch, seed):
    pytest.importorskip("langdetect")
    monkeypatch.setattr(langdetect.DetectorFactory, "seed", seed)
    observed = []

    def detect(text):
        observed.append((text, langdetect.DetectorFactory.seed))
        return "es"

    monkeypatch.setattr(langdetect, "detect", detect)
    for task, prefix in ((ifeval, ""), (ifeval_fr_task, ""), (ifeval_es, "es:")):
        result = evaluate(task, [prefix + "language:response_language"], [{"language": "es"}], TEXT)
        assert result["prompt_level_strict_acc"] and result["prompt_level_loose_acc"]
        assert langdetect.DetectorFactory.seed == seed
    assert observed == [(TEXT, seed)] * 6


def test_shared_json_parser():
    checker = es.build_checker("es:detectable_format:json_format", {})
    assert type(checker) is common.JsonFormat
    depth = sys.getrecursionlimit() + 100
    with pytest.raises(RecursionError):
        checker.check_following("[" * depth + "0" + "]" * depth)


def test_previous_instruction_changes_fallback_letter():
    # Row 1005 draws one implicit relation in each pass, shifting both draws for row 1122.
    evaluate(ifeval_es, ["es:detectable_content:number_placeholders"], [{"num_placeholders": 12}], "Hola")
    params = {"letter": "#", "let_frequency": 4, "let_relation": "at least"}
    result = evaluate(ifeval_es, ["es:keywords:letter_frequency"], [params], "yyyy")
    assert result["inst_level_strict_acc"] == result["inst_level_loose_acc"] == [False]


@pytest.mark.parametrize("seed", [None, 0])
def test_language_errors(monkeypatch, seed):
    pytest.importorskip("langdetect")
    from langdetect.lang_detect_exception import ErrorCode

    monkeypatch.setattr(langdetect.DetectorFactory, "seed", seed)
    assert es.matches_language("12345", "es")

    def fail(*args):
        raise langdetect.LangDetectException(ErrorCode.FileLoadError, "broken profiles")

    monkeypatch.setattr(langdetect, "detect", fail)
    with pytest.raises(langdetect.LangDetectException, match="broken profiles"):
        es.matches_language(TEXT, "es")


def test_preflight_missing_pipeline(monkeypatch):
    pytest.importorskip("langdetect")
    es.require_pipeline.cache_clear()
    monkeypatch.setattr(es, "find_spec", lambda name: None if name == "xx_sent_ud_sm" else object())
    row = {"key": 1, "prompt": "Hola", "instruction_id_list": ["es:punctuation:no_comma"], "kwargs": [{}]}
    for formatter in (ifeval_es.prompt_function, ifeval_es.sample_fields):
        formatter(row)
        with pytest.raises(RuntimeError, match="xx_sent_ud_sm"):
            formatter({**row, "instruction_id_list": ["es:length_constraints:number_sentences"]})


def test_shared_analysis_is_local_to_one_response(monkeypatch):
    calls = []

    def analyze(text):
        calls.append(text)
        return []

    monkeypatch.setattr(es, "require_pipeline", lambda name: None)
    monkeypatch.setattr(es, "load_pipeline", lambda name: analyze)
    rules = ["es:length_constraints:number_words", "es:change_case:capital_word_frequency"]
    params = [CASES[rule[3:]][0] for rule in rules]
    for _ in range(2):
        assert evaluate(ifeval_es, rules, params, "Hola")["prompt_level_loose_acc"]
    assert calls == ["Hola", "Hola"]


@pytest.mark.parametrize(
    "rule,threshold,relation,spanish,expected_model,expected_text,count",
    [
        ("length_constraints:number_words", "num_words", "relation", True, "es_core_news_sm", "SOL luna.", 2),
        (
            "change_case:capital_word_frequency",
            "capital_frequency",
            "capital_relation",
            True,
            "es_core_news_sm",
            "1. SOL\nluna.",
            1,
        ),
        ("length_constraints:number_sentences", "num_sentences", "relation", True, "es_core_news_sm", "SOL\nluna.", 2),
        ("length_constraints:number_sentences", "num_sentences", "relation", False, "xx_sent_ud_sm", "SOL\nluna.", 2),
    ],
)
def test_counters_without_spacy_models(
    monkeypatch, rule, threshold, relation, spanish, expected_model, expected_text, count
):
    class FakeDoc(list):
        sents = ("SOL", "luna.")

    def load(name):
        assert name == expected_model

        def analyze(text):
            assert text == expected_text
            return FakeDoc(
                [
                    SimpleNamespace(text="SOL", is_punct=False),
                    SimpleNamespace(text="luna", is_punct=False),
                    SimpleNamespace(text=".", is_punct=True),
                ]
            )

        return analyze

    monkeypatch.setattr(es, "load_pipeline", load)
    monkeypatch.setattr(es, "matches_language", lambda value, language: spanish)
    # Check the exact count and the next threshold without installing either model.
    for limit, expected in [(count, True), (count + 1, False)]:
        checker = es.build_checker("es:" + rule, {threshold: limit, relation: "at least"})
        assert checker.check_following("1. SOL\nluna.") is expected


def test_non_spanish_sentence_count():
    pytest.importorskip("langdetect")
    pytest.importorskip("xx_sent_ud_sm")
    checker = es.build_checker("es:length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"})
    text = "The weather is nice today. We will go for a walk."
    assert checker.check_following(text)
    assert list(checker.analyses) == [("xx_sent_ud_sm", text)]


def test_invalid_inputs():
    with pytest.raises(ValueError, match="language"):
        es.build_checker("es:language:response_language", {})
    with pytest.raises(ValueError, match="Unknown"):
        es.build_checker("es:unknown", {})
    with pytest.raises(ValueError):
        evaluate(ifeval_es, ["es:punctuation:no_comma"], [], "Hola")
