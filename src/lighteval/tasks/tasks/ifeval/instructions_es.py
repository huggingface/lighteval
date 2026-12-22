# Copyright 2024 The Google Research Authors.
# SPDX-License-Identifier: Apache-2.0
# Adapted from EleutherAI/lm-evaluation-harness at 65a25f43a712bceced763bcb2a1e31e16936253f,
# lm_eval/tasks/ifeval/multilingual/{instructions/es_instructions.py,instruction_utils/es_instructions_util.py}.
# Reuse Lighteval checkers, load spaCy lazily and isolate the default language seed.

"""Instruction checkers for BSC-LT/IFEval_es."""

import random
import re
import string
import unicodedata
from functools import lru_cache
from importlib.util import find_spec

import pycountry

from lighteval.tasks.tasks.ifeval import instructions as common
from lighteval.utils.imports import requires


def meets_frequency(count: int, relation: str, threshold: int) -> bool:
    """In the Spanish reference, 'less than' includes equality."""
    if relation == "less than":
        return count <= threshold
    if relation == "at least":
        return count >= threshold
    raise ValueError(f"Unknown relation: {relation}")


class KeywordFrequencyChecker(common.KeywordFrequencyChecker):
    def check_following(self, value: str) -> bool:
        count = len(re.findall(self._keyword, value, flags=re.IGNORECASE))
        return meets_frequency(count, self._comparison_relation, self._frequency)


class LetterFrequencyChecker(common.LetterFrequencyChecker):
    def check_following(self, value: str) -> bool:
        count = value.lower().count(self._letter)
        return meets_frequency(count, self._comparison_relation, self._frequency)


class BulletListChecker(common.BulletListChecker):
    def check_following(self, value: str) -> bool:
        bullets = re.findall(r"^\s*\*[^*].*$", value, flags=re.MULTILINE)
        return len(bullets) == self._num_bullets


class ConstrainedResponseChecker(common.ConstrainedResponseChecker):
    def build_description(self) -> str:
        self._constrained_responses = ("Sí.", "No.", "Quizás.")
        return f"Elige una de estas respuestas: {self._constrained_responses}"


class PostscriptChecker(common.PostscriptChecker):
    def build_description(self, *, postscript_marker: str | None = None) -> str:
        if postscript_marker is None:
            postscript_marker = random.choice(("P.D.", "Nota"))
        return super().build_description(postscript_marker=postscript_marker)

    def check_following(self, value: str) -> bool:
        # The periods in P.D. are literal in the Spanish benchmark.
        if self._postscript_marker == "P.D.":
            return bool(re.search(r"\s*p\.\s?d\..*$", value.lower(), flags=re.MULTILINE))
        return super().check_following(value)


class EndChecker(common.EndChecker):
    def build_description(self, *, end_phrase: str | None = None) -> str:
        if end_phrase is None:
            end_phrase = random.choice(
                (
                    "Un saludo",
                    "¿Necesitas algo más?",
                    "Quedo pendiente de la siguiente consulta",
                )
            )
        return super().build_description(end_phrase=end_phrase)

    def check_following(self, value: str) -> bool:
        # Remove one period from the response only, even if the required phrase ends in a period.
        ending = value.strip().strip('"').lower().removesuffix(".")
        return ending.endswith(self._end_phrase.lower())


@lru_cache(maxsize=1)
def _default_language_factory():
    """Keep the default seed local to IFEval-es."""
    import langdetect

    factory = langdetect.DetectorFactory()
    factory.load_profile(langdetect.PROFILES_DIRECTORY)
    factory.set_seed(0)
    return factory


@requires("langdetect")
def matches_language(text: str, language: str) -> bool:
    import langdetect
    from langdetect.lang_detect_exception import ErrorCode

    try:
        if langdetect.DetectorFactory.seed is not None:
            return langdetect.detect(text) == language
        detector = _default_language_factory().create()
        detector.append(text)
        return detector.detect() == language
    except langdetect.LangDetectException as exc:
        if exc.code != ErrorCode.CantDetectError:
            raise
        # The reference accepts undetectable text and defaults to Spanish sentence splitting.
        return True


class ResponseLanguageChecker(common.ResponseLanguageChecker):
    def build_description(self, *, language: str) -> str:
        # Some target codes (e.g. ca) are absent from the English checker.
        entry = pycountry.languages.get(alpha_2=language.lower())
        if entry is None:
            raise ValueError(f"Unknown ISO 639-1 code: {language}")
        self._language = language
        return f"Responde únicamente en {entry.name}."

    def check_following(self, value: str) -> bool:
        return matches_language(value, self._language)


class _SpanishCaseChecker(common.Instruction):
    def get_instruction_args(self):
        return None

    def get_instruction_args_keys(self):
        return []


class LowercaseLettersSpanishChecker(_SpanishCaseChecker):
    def build_description(self) -> str:
        return "Responde en español y en minúsculas."

    def check_following(self, value: str) -> bool:
        return value.islower() and matches_language(value, "es")


class CapitalLettersSpanishChecker(_SpanishCaseChecker):
    def build_description(self) -> str:
        return "Responde en español y en mayúsculas."

    def check_following(self, value: str) -> bool:
        normalized = unicodedata.normalize("NFKD", value)
        uppercase = all(c.isupper() for c in normalized if c.isalpha() and not unicodedata.combining(c))
        return uppercase and matches_language(value.lower(), "es")


_DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)


class ParagraphFirstWordCheck(common.ParagraphFirstWordCheck):
    def build_description(self, *, first_word=None, **kwargs):
        # Avoid a random English word while the parent prepares paragraph indices.
        description = super().build_description(first_word=first_word or "", **kwargs)
        if first_word is not None:
            return description
        self._first_word = random.sample(_KEYWORDS, k=1)[0]
        return self._description_pattern.format(**self.get_instruction_args())

    def check_following(self, value: str) -> bool:
        paragraphs = value.split("\n\n")
        count = sum(bool(p.strip()) for p in paragraphs)
        if count != self._num_paragraphs or self._nth_paragraph > count:
            return False
        paragraph = paragraphs[self._nth_paragraph - 1].strip()
        if not paragraph:
            return False
        expected = self._first_word.split()
        prefix = paragraph.split()[: len(expected)]
        return [word.translate(_DELETE_PUNCTUATION).lower() for word in prefix] == expected


@lru_cache(maxsize=2)
def require_pipeline(name: str) -> None:
    """Check installed packages before generation without loading a model."""
    if find_spec("spacy") is None or find_spec(name) is None:
        raise RuntimeError(
            f"IFEval-es requires spaCy and {name}. Install the extended_tasks extra and run "
            f"python -m spacy download {name}."
        )


def check_dependencies(rules: list[str]) -> None:
    if "es:length_constraints:number_sentences" in rules:
        require_pipeline("xx_sent_ud_sm")
        require_pipeline("es_core_news_sm")
    elif "es:length_constraints:number_words" in rules or "es:change_case:capital_word_frequency" in rules:
        require_pipeline("es_core_news_sm")


@lru_cache(maxsize=2)
def load_pipeline(name: str):
    """Cache each pipeline on first use. Missing models are setup errors."""
    require_pipeline(name)
    try:
        import spacy

        return spacy.load(name)
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"IFEval-es requires spaCy and {name}. Install the extended_tasks extra and run "
            f"python -m spacy download {name}."
        ) from exc


def remove_list_markers(text: str) -> str:
    return re.sub(r"^\s*(?:\d+\.|[-*])\s*", "", text, flags=re.MULTILINE)


class _SpacyChecker(common.Instruction):
    """Share analyses only across rules and variants of the current response."""

    def __init__(self, instruction_id: str, analyses: dict | None = None):
        super().__init__(instruction_id)
        self.analyses = analyses if analyses is not None else {}

    def analyze(self, model: str, text: str):
        key = (model, text)
        if key not in self.analyses:
            self.analyses[key] = load_pipeline(model)(text)
        return self.analyses[key]

    def spanish_words(self, text: str):
        return (token.text for token in self.analyze("es_core_news_sm", text) if not token.is_punct)


class NumberOfWords(_SpacyChecker, common.NumberOfWords):
    def check_following(self, value: str) -> bool:
        text = remove_list_markers(value).replace("\n", " ")
        count = sum(1 for _ in self.spanish_words(text))
        return meets_frequency(count, self._comparison_relation, self._num_words)


class CapitalWordFrequencyChecker(_SpacyChecker, common.CapitalWordFrequencyChecker):
    def check_following(self, value: str) -> bool:
        count = sum(word.isupper() for word in self.spanish_words(value))
        return meets_frequency(count, self._comparison_relation, self._frequency)


class NumberOfSentences(_SpacyChecker, common.NumberOfSentences):
    def check_following(self, value: str) -> bool:
        name = "es_core_news_sm" if matches_language(value.lower(), "es") else "xx_sent_ud_sm"
        doc = self.analyze(name, remove_list_markers(value))
        count = sum(1 for _ in doc.sents)
        return meets_frequency(count, self._comparison_relation, self._num_sentences_threshold)


_COMPARISONS = {
    "es:keywords:frequency": ("frequency", "relation", 3),
    "es:keywords:letter_frequency": ("let_frequency", "let_relation", 20),
    "es:change_case:capital_word_frequency": (
        "capital_frequency",
        "capital_relation",
        20,
    ),
    "es:length_constraints:number_sentences": ("num_sentences", "relation", 20),
    "es:length_constraints:number_words": ("num_words", "relation", 500),
}
_RELATIONS = ("at least", "less than")
_REQUIRED = {
    "es:language:response_language": "language",
    "es:combination:repeat_prompt": "prompt_to_repeat",
    "es:detectable_format:multiple_sections": "section_spliter",
}
_KEYWORD_LISTS = {
    "es:keywords:existence": "keywords",
    "es:keywords:forbidden_words": "forbidden_words",
}
_KEYWORDS = (
    "amigo",
    "comida",
    "escuela",
    "casa",
    "familia",
    "trabajo",
    "tiempo",
    "libro",
    "ciudad",
    "perro",
)


def prepare_params(rule: str, params: dict) -> dict:
    """Preserve the reference draw order and leave the source row intact."""
    if not isinstance(params, dict):
        raise TypeError(f"{rule} requires a parameter dictionary")
    kwargs = {k: v for k, v in params.items() if v}
    required = _REQUIRED.get(rule)
    if required and required not in kwargs:
        raise ValueError(f"{rule} requires parameter {required}")
    keyword_list = _KEYWORD_LISTS.get(rule)
    if keyword_list and keyword_list not in kwargs:
        kwargs[keyword_list] = random.sample(_KEYWORDS, k=2)
    if rule not in _COMPARISONS:
        return kwargs
    relation = _COMPARISONS[rule][1]
    if relation in kwargs and kwargs[relation] not in _RELATIONS:
        raise ValueError(f"{rule}: {relation} is invalid ({kwargs[relation]!r})")
    return _prepare_count(rule, kwargs)


def _prepare_count(rule: str, kwargs: dict) -> dict:
    threshold, relation, maximum = _COMPARISONS[rule]
    if rule == "es:keywords:frequency" and "keyword" not in kwargs:
        kwargs["keyword"] = random.sample(_KEYWORDS, k=1)[0]
    if rule == "es:keywords:letter_frequency":
        # For # and ! draw a replacement letter before the threshold and relation.
        letter = kwargs.get("letter", "")
        if len(letter) != 1 or letter.lower() not in string.ascii_lowercase:
            kwargs["letter"] = random.choice(string.ascii_letters)
    if threshold not in kwargs or (threshold != "capital_frequency" and kwargs[threshold] < 0):
        kwargs[threshold] = random.randint(1, maximum)
    if relation not in kwargs:
        kwargs[relation] = random.choice(_RELATIONS)
    return kwargs


# Explicit IDs prevent falling back to an English rule with different semantics.
INSTRUCTION_DICT_ES = {
    "es:keywords:existence": common.KeywordChecker,
    "es:keywords:forbidden_words": common.ForbiddenWords,
    "es:length_constraints:number_paragraphs": common.ParagraphChecker,
    "es:detectable_content:number_placeholders": common.PlaceholderChecker,
    "es:detectable_format:number_highlighted_sections": common.HighlightSectionChecker,
    "es:detectable_format:multiple_sections": common.SectionChecker,
    "es:detectable_format:json_format": common.JsonFormat,
    "es:detectable_format:title": common.TitleChecker,
    "es:combination:two_responses": common.TwoResponsesChecker,
    "es:combination:repeat_prompt": common.RepeatPromptThenAnswer,
    "es:punctuation:no_comma": common.CommaChecker,
    "es:startend:quotation": common.QuotationChecker,
    "es:keywords:frequency": KeywordFrequencyChecker,
    "es:keywords:letter_frequency": LetterFrequencyChecker,
    "es:language:response_language": ResponseLanguageChecker,
    "es:detectable_format:number_bullet_lists": BulletListChecker,
    "es:detectable_format:constrained_response": ConstrainedResponseChecker,
    "es:detectable_content:postscript": PostscriptChecker,
    "es:startend:end_checker": EndChecker,
    "es:length_constraints:number_words": NumberOfWords,
    "es:change_case:capital_word_frequency": CapitalWordFrequencyChecker,
    "es:length_constraints:number_sentences": NumberOfSentences,
    "es:change_case:spanish_lowercase": LowercaseLettersSpanishChecker,
    "es:change_case:spanish_capital": CapitalLettersSpanishChecker,
    "es:length_constraints:nth_paragraph_first_word": ParagraphFirstWordCheck,
}

# The reference draws a relation even though these three checkers always use >=.
_IMPLICIT_RELATION = {
    "es:detectable_content:number_placeholders",
    "es:detectable_format:number_highlighted_sections",
    "es:detectable_format:multiple_sections",
}


def build_checker(rule: str, params: dict, analyses: dict | None = None) -> common.Instruction:
    if rule not in INSTRUCTION_DICT_ES:
        raise ValueError(f"Unknown Spanish IFEval instruction: {rule}")
    cls = INSTRUCTION_DICT_ES[rule]
    if issubclass(cls, _SpacyChecker):
        checker = cls(rule, analyses)
    else:
        checker = cls(rule)
    kwargs = prepare_params(rule, params)
    if rule in _IMPLICIT_RELATION:
        relation = kwargs.pop("relation", None)
        checker.build_description(**kwargs)
        if relation is None:
            # Dropping this draw changes later scores for rows 1122 and 1129.
            random.choice(_RELATIONS)
    else:
        checker.build_description(**kwargs)
    return checker
