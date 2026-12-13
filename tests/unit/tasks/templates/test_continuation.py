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

from lighteval.tasks.templates.continuation import get_continuation_prompt_function
from lighteval.tasks.templates.utils.formulation import CFFormulation, MCFFormulation
from lighteval.utils.language import Language


def test_continuation_prompt_mcf():
    """Test multiple-choice format continuation prompt generation."""
    test_input = {
        "context": "The quick brown fox",
        "continuations": ["jumps over the lazy dog", "Runs through the forest", "Chases a rabbit"],
        "gold_idx": 0,
    }

    prompt_fn = get_continuation_prompt_function(
        Language.ENGLISH,
        {"context": "context", "continuations": "continuations", "gold_idx": "gold_idx"},
        MCFFormulation(),
    )

    doc = prompt_fn(test_input, "test_continuation_task")

    # We expect the contuation to be decapitalized as it's continuation of non-ended sentence
    assert (
        doc.query
        == """\
The quick brown fox
 A. jumps over the lazy dog
 B. runs through the forest
 C. chases a rabbit
Answer:\
"""
    )

    assert doc.unconditioned_query == "Answer:"
    assert doc.choices == [" A", " B", " C"]
    assert doc.gold_index == [0]


def test_continuation_prompt_cf():
    """Test cloze format continuation prompt generation."""
    test_input = {
        "context": "The sun is",
        "continuations": ["shining brightly", "setting in the west", "hidden behind clouds"],
        "gold_idx": 1,
    }

    prompt_fn = get_continuation_prompt_function(
        Language.ENGLISH,
        {"context": "context", "continuations": "continuations", "gold_idx": "gold_idx"},
        CFFormulation(),
    )

    doc = prompt_fn(test_input, "test_continuation_task")

    assert doc.query == "The sun is"

    assert doc.unconditioned_query == ""
    assert doc.choices == [" shining brightly", " setting in the west", " hidden behind clouds"]
    assert doc.gold_index == [1]


def test_continuation_prompt_sequence_end():
    """Test continuation prompt generation when the context ends with a period."""
    test_input = {
        "context": "the sun is.",
        "continuations": ["shining brightly", "setting in the west", "hidden behind clouds"],
        "gold_idx": 1,
    }

    prompt_fn = get_continuation_prompt_function(
        Language.ENGLISH,
        {"context": "context", "continuations": "continuations", "gold_idx": "gold_idx"},
        CFFormulation(),
    )

    doc = prompt_fn(test_input, "test_continuation_task")

    assert doc.query == "The sun is."

    # Here we expect the continuation to be capitalized as it's a standalone sentence
    assert doc.unconditioned_query == ""
    assert doc.choices == [" Shining brightly", " Setting in the west", " Hidden behind clouds"]
    assert doc.gold_index == [1]


def test_continuation_optional_keys():
    """Test continuation prompt generation with optional instruction key."""
    test_input = {
        "context": "In the morning, I like to",
        "continuations": ["drink coffee", "go for a run", "read the news"],
        "gold_idx": 0,
        "instruction": "Choose the most likely continuation:",
    }

    prompt_fn = get_continuation_prompt_function(
        Language.ENGLISH,
        {
            "context": "context",
            "continuations": "continuations",
            "gold_idx": "gold_idx",
            "instruction": "instruction",
        },
        MCFFormulation(),
    )

    doc = prompt_fn(test_input, "test_continuation_task")

    assert (
        doc.query
        == """\
Choose the most likely continuation:
In the morning, I like to
 A. drink coffee
 B. go for a run
 C. read the news
Answer:\
"""
    )

    assert doc.unconditioned_query == "Answer:"
    assert doc.choices == [" A", " B", " C"]
    assert doc.gold_index == [0]


def test_template_instruction_forwarding_and_none_default():
    """Templates preserve None when uninstructed and forward instruction cleanly to Doc and PromptManager."""
    from lighteval.tasks.prompt_manager import PromptManager
    from lighteval.tasks.templates.boolq import get_boolq_prompt_function
    from lighteval.tasks.templates.copa import get_copa_prompt_function
    from lighteval.tasks.templates.hellaswag import get_hellaswag_prompt_function
    from lighteval.tasks.templates.nli import get_nli_prompt_function
    from lighteval.tasks.templates.translation import get_translation_prompt_function

    pm = PromptManager()

    uninstructed_cont = get_continuation_prompt_function(
        Language.ENGLISH,
        {"context": "context", "continuations": "continuations", "gold_idx": "gold_idx"},
        CFFormulation(),
    )({"context": "The sun is", "continuations": ["bright", "cold"], "gold_idx": 0}, "cont")
    assert uninstructed_cont.instruction is None
    assert pm.prepare_prompt(uninstructed_cont) == "The sun is"

    instructed_cont = get_continuation_prompt_function(
        Language.ENGLISH,
        {
            "context": "context",
            "continuations": "continuations",
            "gold_idx": "gold_idx",
            "instruction": "instruction",
        },
        CFFormulation(),
    )(
        {
            "context": "The sun is",
            "continuations": ["bright", "cold"],
            "gold_idx": 0,
            "instruction": "Complete the sentence:",
        },
        "cont",
    )
    assert instructed_cont.instruction == "Complete the sentence:"
    assert pm.prepare_prompt(instructed_cont) == "Complete the sentence:\n\nThe sun is"

    uninstructed_boolq = get_boolq_prompt_function(
        Language.ENGLISH,
        {"question": "question", "answer": "answer"},
    )({"question": "Is the earth round?", "answer": True}, "boolq")
    assert uninstructed_boolq.instruction is None
    assert not pm.prepare_prompt(uninstructed_boolq).startswith("\n\n")

    copa_doc = get_copa_prompt_function(
        Language.ENGLISH,
        {
            "context": "context",
            "continuations": "continuations",
            "cause_effect": "cause_effect",
            "gold_idx": "gold_idx",
            "instruction": "instruction",
        },
    )(
        {
            "context": "The boy tripped.",
            "continuations": ["He scraped his knee.", "He tied his shoes."],
            "cause_effect": "effect",
            "gold_idx": 0,
            "instruction": "Select the plausible effect:",
        },
        "copa",
    )
    assert copa_doc.instruction == "Select the plausible effect:"
    assert copa_doc.query.startswith("Select the plausible effect:\n")

    hellaswag_doc = get_hellaswag_prompt_function(
        Language.ENGLISH,
        {
            "ctx_a": "ctx_a",
            "continuations": "continuations",
            "gold_idx": "gold_idx",
            "instruction": "instruction",
        },
    )(
        {
            "ctx_a": "A person opens a book.",
            "continuations": ["They begin reading.", "They swim away."],
            "gold_idx": 0,
            "instruction": "Choose the best ending:",
        },
        "hellaswag",
    )
    assert hellaswag_doc.instruction == "Choose the best ending:"
    assert hellaswag_doc.query.startswith("Choose the best ending:\n")

    for formulation in (MCFFormulation(), CFFormulation()):
        nli_doc = get_nli_prompt_function(
            Language.ENGLISH,
            {
                "premise": "premise",
                "hypothesis": "hypothesis",
                "gold_idx": "gold_idx",
                "instruction": "instruction",
            },
            ["entailment", "contradiction"],
            formulation=formulation,
        )(
            {
                "premise": "The dog barked loudly.",
                "hypothesis": "An animal made noise.",
                "gold_idx": 0,
                "instruction": "Determine entailment:",
            },
            "nli",
        )
        assert nli_doc.instruction == "Determine entailment:"
        assert nli_doc.query.startswith("Determine entailment:\n")

    tr_doc = get_translation_prompt_function(
        Language.ENGLISH,
        Language.FRENCH,
        {
            "source_text": "source_text",
            "target_text": "target_text",
            "instruction": "instruction",
        },
        CFFormulation(),
    )(
        {
            "source_text": "Good morning",
            "target_text": ["Bonjour"],
            "instruction": "Translate English to French:",
        },
        "translation",
    )
    assert tr_doc.instruction == "Translate English to French:"
    assert tr_doc.query.startswith("Translate English to French:\n")
