from fewerbits.data import assign_capability, vqa_question_kind


def test_vqa_question_kind():
    assert vqa_question_kind("How many people are in the picture?") == "counting"
    assert vqa_question_kind("In this photo, how many dogs are there?") == "counting"
    assert vqa_question_kind("What number of old people are getting off the bus?") == "counting"
    # Numeric answers that are not counts.
    assert vqa_question_kind("What time is the clock showing?") == "other"
    assert vqa_question_kind("How old is the zebra?") == "other"
    assert vqa_question_kind("What number is on the bus?") == "other"
    assert vqa_question_kind("Is the toilet seat up?") == "yes_no"
    assert vqa_question_kind("Does this man have a beard?") == "yes_no"
    # A choice between two options is not yes/no.
    assert vqa_question_kind("Is the toilet seat up or down?") == "other"
    assert vqa_question_kind("What color is the bus?") == "other"


def test_assign_capability_ignores_answer_type():
    # VQAv2's answer_type comes from the annotators' answers: it must not decide the label.
    q = "What time is the clock showing?"
    assert assign_capability("vqav2", {"answer_type": "number"}, q) == "other"
    assert assign_capability("gqa", {"semantic": "obj"}, "Is there food or ice?") == "existence"
    assert assign_capability("textvqa", {}, "what brand is this?") == "text_reading"
