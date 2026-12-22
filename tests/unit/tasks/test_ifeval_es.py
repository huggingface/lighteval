"""Fixed-response tests for Spanish IFEval. No model generation or dataset downloads."""

import random
import sys

import pytest

from lighteval.metrics import apply_metric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.multilingual.tasks.french import ifeval_fr_task
from lighteval.tasks.multilingual.tasks.ifeval_es import ifeval_es
from lighteval.tasks.registry import Registry
from lighteval.tasks.tasks.ifeval import instructions_es as es
from lighteval.tasks.tasks.ifeval.main import ifeval, ifeval_metrics
from lighteval.utils.imports import Extra, is_package_available


langdetect = pytest.importorskip("langdetect")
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
    monkeypatch.setattr(langdetect.DetectorFactory, "seed", None)
    state = random.getstate()
    random.seed(0)
    try:
        yield
    finally:
        random.setstate(state)


def evaluate(task, rules, params, text):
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
    before = es.load_pipeline.cache_info()
    assert "ifeval-es" not in Registry.load_all_task_configs()
    task = Registry(tasks="ifeval-es", load_multilingual=True).load_tasks()["ifeval-es|0"]
    assert task.dataset_path == "BSC-LT/IFEval_es"
    assert task.evaluation_split == ["test"]
    assert es.load_pipeline.cache_info() == before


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


def test_rebuilds_checkers_between_passes():
    # Row 1122 uses a non-alphabetic letter. The reference draws a new letter in each pass.
    params = {"letter": "#", "let_frequency": 4, "let_relation": "at least"}
    result = evaluate(ifeval_es, ["es:keywords:letter_frequency"], [params], "yyyy")
    assert result["inst_level_strict_acc"] == [True]
    assert result["inst_level_loose_acc"] == [False]
    assert params["letter"] == "#"


def test_private_language_seed(monkeypatch):
    assert all(es.matches_language("la plaza", "es") for _ in range(10))
    assert langdetect.DetectorFactory.seed is None
    monkeypatch.setattr(langdetect.DetectorFactory, "seed", 1)
    assert not es.matches_language("la plaza", "es")


def test_deep_json():
    pytest.importorskip("ijson")
    limit = sys.getrecursionlimit()
    depth = limit + 100
    value = "[" * depth + "0" + "]" * depth
    checker = es.build_checker("es:detectable_format:json_format", {})
    assert checker.check_following(value)
    assert not checker.check_following(value[:-1])
    assert not checker.check_following(value + " true")
    assert sys.getrecursionlimit() == limit


def test_invalid_inputs():
    with pytest.raises(ValueError, match="language"):
        es.build_checker("es:language:response_language", {})
    with pytest.raises(ValueError, match="Unknown"):
        es.build_checker("es:unknown", {})
    with pytest.raises(ValueError):
        evaluate(ifeval_es, ["es:punctuation:no_comma"], [], "Hola")
