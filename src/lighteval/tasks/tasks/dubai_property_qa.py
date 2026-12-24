"""
name:
Dubai Property QA

dataset:
taza-ae/dubai-property-qa

abstract:
Dubai Property QA tests whether a model knows the rules of buying, mortgaging and
renting a home in Dubai: Dubai Land Department fees, the Central Bank of the UAE
mortgage caps, the rent-increase bands of Decree 43/2013, tenancy notice periods,
Ejari fees and the Golden Visa property route. 116 questions, each written in
English and in Arabic, with a short gold answer (a number, yes or no, or one of
four choices) tied to a cited rule record and its official source. The two
languages are separate tasks, so a model's English and Arabic scores can be
compared item by item.

languages:
english, arabic

tags:
knowledge, legal, multilingual, qa

paper:
https://github.com/taza-ae/dubai-property-qa
"""

import re

import numpy as np

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import SampleLevelMetric
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


HF_REPO = "taza-ae/dubai-property-qa"

INSTRUCTIONS = {
    "en": (
        "You answer questions about property rules in Dubai, United Arab Emirates. Unless the question names another "
        "date, answer for the rules in force in December 2026. You may reason briefly. End with one last line in "
        "exactly this form: Answer: <value>. For a number, give the number only, with no units and no thousands "
        "separators (for example 1250000 or 0.5). For a yes/no question, write Yes or No. For a multiple-choice "
        "question, write the letter only."
    ),
    "ar": (
        "أنت تجيب عن أسئلة حول القواعد العقارية في دبي، الإمارات العربية المتحدة. ما لم يذكر السؤال تاريخاً آخر، أجب "
        "وفق القواعد السارية في ديسمبر 2026. يمكنك التفكير بإيجاز. اختم بسطر أخير بهذا الشكل تماماً: "
        "Answer: <القيمة>. للعدد اكتب الرقم فقط بالأرقام اللاتينية، دون وحدات ودون فواصل الآلاف (مثلاً 1250000 أو "
        "0.5). لسؤال نعم/لا اكتب Yes أو No. لسؤال الاختيار من متعدد اكتب الحرف فقط."
    ),
}

ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
ANSWER_LINE = re.compile(r"(?:answer|الإجابة|الاجابة|الجواب)\s*[:：]\s*(.+)", re.IGNORECASE)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
ARABIC_LETTERS = {"أ": "A", "ب": "B", "ج": "C", "د": "D"}


def extract_answer(text: str) -> str:
    """The text after the last "Answer:" line, or the last non-empty line if there is none."""
    if not text:
        return ""
    text = text.translate(ARABIC_DIGITS)
    hits = ANSWER_LINE.findall(text)
    if hits:
        return hits[-1].strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def parse_answer(text: str, answer_type: str):
    answer = extract_answer(text).replace("**", "").replace("`", "").strip()
    if answer_type == "number":
        compact = answer.replace(",", "").replace(" ", "").replace("\u00a0", "")
        match = NUMBER.search(compact)
        if not match:
            return None
        value = float(match.group())
        rest = compact[match.end() :].lower()
        if rest.startswith(("million", "mn", "m", "مليون")) and value < 1000:
            value *= 1_000_000
        elif rest.startswith(("thousand", "k", "ألف", "الف")) and value < 1_000_000:
            value *= 1_000
        return value
    if answer_type == "yes_no":
        if re.match(r"^(yes|نعم)\b", answer.lower()):
            return "yes"
        if re.match(r"^(no|لا)\b", answer.lower()):
            return "no"
        return None
    if answer_type == "choice":
        match = re.match(r"^\(?([abcd])\b", answer.lower()) or re.match(r"^\(?([أبجد])", answer)
        if not match:
            return None
        return ARABIC_LETTERS.get(match.group(1), match.group(1).upper())
    raise ValueError(f"Unknown answer type: {answer_type}")


def is_correct(item: dict, text: str) -> bool:
    """True if the answer matches the gold answer; a number must fall within the item's tolerance."""
    parsed = parse_answer(text, item["answer_type"])
    if parsed is None:
        return False
    if item["answer_type"] != "number":
        return parsed == item["answer"]
    gold, tolerance = float(item["answer"]), float(item.get("tolerance") or 0)
    if abs(parsed - gold) <= tolerance + 1e-9:
        return True
    # a percentage written as a fraction (0.8 for 80%) is accepted
    return item.get("unit") == "percent" and abs(parsed * 100 - gold) <= tolerance + 1e-9


class DubaiPropertyQAAccuracy(SampleLevelComputation):
    def compute(self, doc: Doc, model_response: ModelResponse, **kwargs) -> float:
        texts = model_response.final_text
        return float(is_correct(doc.specific, texts[0] if texts else ""))


dubai_property_qa_accuracy = SampleLevelMetric(
    metric_name="dubai_property_qa_acc",
    higher_is_better=True,
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=DubaiPropertyQAAccuracy(),
    corpus_level_fn=np.mean,
)


def make_prompt(language: str):
    def prompt_fn(line: dict, task_name: str = None) -> Doc:
        question = line[f"question_{language}"]
        choices = line.get(f"choices_{language}")
        if choices:
            question += "\n" + "\n".join(f"{key}) {value}" for key, value in sorted(choices.items()) if value)
        return Doc(
            task_name=task_name,
            query=question + "\n",
            instruction=INSTRUCTIONS[language] + "\n\n",
            choices=[str(line["answer"])],
            gold_index=0,
            specific={
                "id": line["id"],
                "answer": str(line["answer"]),
                "answer_type": line["answer_type"],
                "tolerance": line.get("tolerance"),
                "unit": line.get("unit"),
                "topic": line.get("topic"),
            },
        )

    return prompt_fn


TASKS_TABLE = [
    LightevalTaskConfig(
        name=f"dubai_property_qa:{language}",
        prompt_function=make_prompt(language),
        hf_repo=HF_REPO,
        hf_subset="default",
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        metrics=[dubai_property_qa_accuracy],
        generation_size=1024,
        stop_sequence=[],
        version=0,
    )
    for language in ("en", "ar")
]
