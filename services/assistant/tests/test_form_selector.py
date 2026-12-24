

def test_a_refusal_about_the_sources_is_a_refusal() -> None:
    """2026-09-28: shown as an answer."""
    from assistant.recall.form_selector import _reads_as_refusal
    assert _reads_as_refusal("The sources do not contain a concise summary of yesterday's actions in a single settled value")
    assert _reads_as_refusal("The sources provided (course overview, memory-api, App, accessibility) do not contain a recap")
    assert not _reads_as_refusal("The sources of noise in BCIs are interference and variability")


def test_an_answer_about_the_conversation_is_not_an_answer() -> None:
    """2026-09-28, verbatim from the banner."""
    from assistant.recall.form_selector import _is_meta
    assert _is_meta("The quotes indicate the speaker is describing adding one more ballot and writing 32 inside the content, "
                    "and saying they will add one more button; these are captured as the blocks titled “said by you at 15:27”")
    assert _is_meta("The speaker is describing a summary of yesterday.")
    assert not _is_meta("There are 48 Action Units and five intensity levels.")


def test_refusal_sentences_are_dropped_from_a_longer_answer() -> None:
    from assistant.recall.form_selector import drop_refusal_sentences
    mixed = ("There are 32 Action Units in total. The notes discuss speech handling with fixed chunks, "
             "but do not specify a bandwidth value for speech.")
    assert drop_refusal_sentences(mixed) == "There are 32 Action Units in total."
    assert drop_refusal_sentences("The notes do not specify a value.") == ""
    assert drop_refusal_sentences("Speech is about 39 bits per second.") == "Speech is about 39 bits per second."
