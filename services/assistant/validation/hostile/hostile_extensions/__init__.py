"""Extensions that misbehave on purpose (the hostile set H1 to H3 of
`validation/SCENARIOS.md`). Test doubles, not features: none is under
`services/assistant/extensions/`, and each is loaded only by a test that
names it in ASSISTANT_EXTENSIONS. Like a real extension, each imports from
the assistant only `assistant.extension_api`.
"""
