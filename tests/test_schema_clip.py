import json

from elsa.pipeline.schema_clip import clip_json_to_schema
from elsa.stages.comparator import CompareOutput
from elsa.stages.decider import DecideOutput


def test_over_long_pros_are_clipped_to_max_length_and_reported():
    text = json.dumps({"notes": [{"item_id": "p1", "fit": "meets", "pros": ["x" * 120], "cons": []}]})
    clipped_text, clips = clip_json_to_schema(text, CompareOutput)
    parsed = CompareOutput.model_validate_json(clipped_text)
    assert len(parsed.notes[0].pros[0]) == 80
    assert clips == [{"path": "notes[0].pros[0]", "chars": 120, "max_length": 80}]


def test_valid_output_is_returned_unchanged():
    text = json.dumps({"notes": [{"item_id": "p1", "fit": "meets", "pros": ["short"], "cons": ["also short"]}]})
    assert clip_json_to_schema(text, CompareOutput) == (text, [])


def test_non_json_text_is_untouched():
    assert clip_json_to_schema("not json", CompareOutput) == ("not json", [])


def test_extra_array_items_are_cut_to_max_items_and_reported():
    # T6: the model wrote two pros and two cons where the schema allows one (dev query 67281, A1).
    text = json.dumps({"notes": [{"item_id": "p1", "fit": "meets", "pros": ["DURABLE", "WARM"],
                                  "cons": ["a" * 90, "b"]}]})
    clipped_text, clips = clip_json_to_schema(text, CompareOutput)
    parsed = CompareOutput.model_validate_json(clipped_text)
    assert parsed.notes[0].pros == ["DURABLE"] and parsed.notes[0].cons == ["a" * 80]
    assert {"path": "notes[0].pros", "items": 2, "max_items": 1} in clips
    assert {"path": "notes[0].cons[0]", "chars": 90, "max_length": 80} in clips


def test_lower_bounds_and_other_constraints_still_fail_validation():
    text = json.dumps({"notes": []})  # minItems 1 cannot be emulated
    clipped_text, clips = clip_json_to_schema(text, CompareOutput)
    assert clips == []
    try:
        CompareOutput.model_validate_json(clipped_text)
    except Exception:
        pass
    else:
        raise AssertionError("minItems must still be enforced")


def test_top_level_string_limit_is_clipped_and_ids_are_kept():
    text = json.dumps({"chosen_item_id": "B0LONGID12345", "rationale": "r" * 200})
    clipped_text, clips = clip_json_to_schema(text, DecideOutput)
    parsed = DecideOutput.model_validate_json(clipped_text)
    assert parsed.chosen_item_id == "B0LONGID12345"
    assert len(parsed.rationale) == 160
    assert clips == [{"path": "rationale", "chars": 200, "max_length": 160}]
