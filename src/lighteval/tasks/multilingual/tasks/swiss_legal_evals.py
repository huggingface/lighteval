"""
name:
Swiss Legal Evaluations

dataset:
joelniklaus/SwissDecisionSummaryTranslations, joelniklaus/SwissLawTranslations,
joelniklaus/SwissSupremeCourtPressReleaseTranslations, ipst/slds, LEXam-Benchmark/LEXam

abstract:
Translation of Swiss laws, court decision summaries and press releases,
summarization of landmark decisions, and open-ended and multiple-choice
questions from LEXam.

languages:
english, french, german, italian, romansh

tags:
legal, multilingual, translation, summarization, multiple-choice, qa
"""

from lighteval.tasks.multilingual.tasks.swiss_legal.main import DATASETS, TASKS_TABLE


__all__ = ["DATASETS", "TASKS_TABLE"]
