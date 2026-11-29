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

from lighteval.utils.language import Language, LanguageTag, manage_duplicate_language_codes


def test_language_tag_from_plain_code():
    tag = LanguageTag.from_code("zho")
    assert tag.language is Language.CHINESE
    assert tag.script is None
    assert tag.value == "zho"
    assert tag.tag == "zho"


def test_language_tag_from_flores_code():
    hans = LanguageTag.from_code("zho_Hans")
    hant = LanguageTag.from_code("zho-Hant")
    assert hans.language is Language.CHINESE
    assert hant.language is Language.CHINESE
    assert hans.script == "Hans"
    assert hant.script == "Hant"
    assert hans.value == "zho"
    assert hans.tag == "zho_Hans"
    assert hant.tag == "zho_Hant"
    assert hans != hant


def test_language_tag_applies_duplicate_code_mapping():
    tag = LanguageTag.from_code("npi_Deva")
    assert manage_duplicate_language_codes("npi") == "nep"
    assert tag.language is Language.NEPALI
    assert tag.script == "Deva"
    assert tag.value == "nep"


def test_language_value_is_unchanged():
    # Existing Language lookups must keep returning the ISO-639-3 code only.
    assert Language.CHINESE.value == "zho"
    assert Language("zho") is Language.CHINESE


def test_flores_script_variants_parse():
    """Script variants previously dropped from FLORES-200 should parse uniquely."""
    hans = LanguageTag.from_code("zho_Hans")
    hant = LanguageTag.from_code("zho_Hant")
    assert hans.language is hant.language is Language.CHINESE
    assert hans.script == "Hans"
    assert hant.script == "Hant"
    assert hans.tag != hant.tag

    for code in (
        "ace_Arab",
        "ace_Latn",
        "arb_Arab",
        "arb_Latn",
        "bjn_Arab",
        "bjn_Latn",
        "kas_Arab",
        "kas_Deva",
        "knc_Arab",
        "knc_Latn",
        "min_Arab",
        "min_Latn",
    ):
        tag = LanguageTag.from_code(code)
        assert tag.script == code.split("_")[1]
        assert tag.language is Language(tag.value)
