"""H3: an answer decorator (the extension point the escape of scenario C2
added) that raises on every answer, and one that returns something that is
not a card."""


def raises(intent, ranked, card):
    raise RuntimeError("hostile: the answer decorator raised")


def not_a_card(intent, ranked, card):
    return {"text": "not a card"}


def register(api) -> None:
    api.register_answer_decorator(raises)
    api.register_answer_decorator(not_a_card)
