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


from lighteval.tasks.templates.qa import get_qa_prompt_function
from lighteval.utils.language import Language


def test_qa_prompt_keeps_answer_order_and_drops_duplicates():
    """Duplicate answers are removed while keeping the dataset order, so the first gold is stable across runs."""
    answers = ["Paris", "paris city", "City of Paris", "Paris, France", "PARIS", "Lutetia", "Paname", "Ville Lumiere"]
    test_input = {
        "question": "What is the capital of France?",
        "answers": answers + ["Paris", "Lutetia"],
    }

    prompt_fn = get_qa_prompt_function(Language.ENGLISH, {"question": "question", "choices": "answers"})

    doc = prompt_fn(test_input, "test_task")

    assert doc.choices == [
        " Paris",
        " Paris city",
        " City of Paris",
        " Paris, France",
        " PARIS",
        " Lutetia",
        " Paname",
        " Ville Lumiere",
    ]
    assert doc.gold_index == list(range(8))
    assert doc.get_golds()[0] == " Paris"
