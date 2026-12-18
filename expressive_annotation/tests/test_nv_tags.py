"""NVV tag extraction — the one piece of ``emilia2-nv`` that runs without the model."""
import pytest

from emilia2_expressive.cli.nv import split_tags

# Unicode escapes retain CJK parsing coverage without non-English source text.

@pytest.mark.parametrize("text, clean, tags", [
    ("[Uhm]\u5c31\u662f\u5927\u5bb6", "\u5c31\u662f\u5927\u5bb6", ["Uhm"]),
    ("\u4eca\u5929\u5f88\u5f00\u5fc3[Laughter]", "\u4eca\u5929\u5f88\u5f00\u5fc3", ["Laughter"]),
    ("\u666e\u901a\u4e00\u53e5\u8bdd", "\u666e\u901a\u4e00\u53e5\u8bdd", []),
    ("", "", []),
    # order is preserved: a laugh before a sentence and one after it are not the same
    ("[Laughter]\u597d[Cough]", "\u597d", ["Laughter", "Cough"]),
    # hyphenated categories are one tag, not two
    ("\u554a[Surprise-oh]", "\u554a", ["Surprise-oh"]),
    # a category outside the documented 13/7 still comes through, rather than being
    # dropped by a hardcoded vocabulary — the checkpoint emits [Surprise-yo] in practice
    ("\u54df[Surprise-yo]", "\u54df", ["Surprise-yo"]),
    # brackets that are not tags are left alone
    ("cost [3] dollars", "cost [3] dollars", []),
])
def test_split_tags(text, clean, tags):
    assert split_tags(text) == (clean, tags)


def test_english_spacing_is_collapsed():
    """Removing an inline tag must not leave a double space behind."""
    clean, tags = split_tags("this is [Breathing] a question")
    assert clean == "this is a question"
    assert tags == ["Breathing"]


def test_nv_record_keeps_events_without_matching_reference():
    from argparse import Namespace
    from emilia2_expressive.cli.nv import _nv_record

    row = {"id": "one", "txt": "A completely different reference transcript."}
    result = _nv_record(row, "[Crying][Crying]", {}, Namespace(timestamps=False), [])
    assert result == {"id": "one", "text": "", "nv_text": "[Crying][Crying]",
                      "nv_tags": ["Crying", "Crying"], "nv_counts": {"Crying": 2}, "n_nv": 2}
