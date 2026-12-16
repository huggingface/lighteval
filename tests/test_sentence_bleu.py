import nltk
import pytest

from lighteval.metrics import apply_metric
from lighteval.metrics.metrics import Metrics
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.requests import Doc


@pytest.mark.parametrize("preinstalled", [True, False])
def test_sentence_bleu_only_downloads_missing_punkt(monkeypatch, tmp_path, preinstalled):
    monkeypatch.setattr(nltk.data, "path", [str(tmp_path)])
    nltk.tokenize._get_punkt_tokenizer.cache_clear()

    punkt_dir = tmp_path / "tokenizers" / "punkt_tab" / "english"
    downloads = []

    def install_punkt():
        punkt_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab"):
            (punkt_dir / filename).touch()

    def download(name):
        downloads.append(name)
        install_punkt()
        return True

    if preinstalled:
        install_punkt()
    monkeypatch.setattr(nltk, "download", download)
    metric = Metrics.bleu_4.value
    reference = "The cat sat on the mat."
    prediction = "The cat sat on the rug."
    doc = Doc(query="", choices=[reference], gold_index=0)
    response = ModelResponse(text=[prediction])
    weights = (0, 0, 0, 1)

    try:
        results = apply_metric(responses=[response, response], docs=[doc, doc], metrics=[metric])
        expected = nltk.translate.bleu_score.sentence_bleu(
            [nltk.word_tokenize(reference)], nltk.word_tokenize(prediction), weights=weights
        )
        assert [result["bleu_4"] for result in results] == pytest.approx([expected, expected])
        assert downloads == ([] if preinstalled else ["punkt_tab"])
    finally:
        nltk.tokenize._get_punkt_tokenizer.cache_clear()
