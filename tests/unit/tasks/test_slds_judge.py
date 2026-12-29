from lighteval.tasks.multilingual.tasks.swiss_legal.metrics import get_swiss_landmark_decision_summarization_judge


def test_slds_judge_can_parse_its_required_score_format():
    metric = get_swiss_landmark_decision_summarization_judge(language="de").sample_level_fn
    prompt = metric.judge.template(question="", answer="Generated headnote", gold="Official headnote")[1]["content"]

    # Fill in the required score lines without including the already scored example.
    instructions = prompt.partition("<EXAMPLE>")[0]
    scores = [line for line in instructions.splitlines() if line.startswith(metric.RUBRIC_NAMES)]
    response = "\n".join(scores).replace("X", "3")

    assert metric.judge.process_judge_response(response) == 1.0
