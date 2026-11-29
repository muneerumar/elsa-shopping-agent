"""CGCR processed review selection and truncation tests."""

from elsa.data.reviews import select_recent_reviews


def test_select_recent_reviews_sorts_by_timestamp_and_truncates_combined_text():
    rows = [
        {"timestamp": 10, "rating": 3, "title": "old", "text": "older"},
        {"timestamp": 30, "rating": 5, "title": "new", "text": "X" * 300},
        {"timestamp": 20, "rating": 4, "title": "middle", "text": "body"},
        {"timestamp": 40, "rating": 2, "title": "latest", "text": "brief"},
    ]

    selected = select_recent_reviews(rows, limit=3, review_chars=240)

    assert [review["timestamp"] for review in selected] == [40, 30, 20]
    assert len(selected[1]["text"]) == 240
    assert selected[1]["original_chars"] > 240
    assert selected[1]["chars_cut"] == selected[1]["original_chars"] - 240
    assert selected[1]["truncated"] is True
