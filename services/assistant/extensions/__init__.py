"""Where the assistant's extensions live (capabilities and initiative
policies; not a box on any diagram, and not part of the `assistant` package:
see `assistant/extension_api.py`, the one module a file here may import from
it, and README.md beside this file).

Empty on purpose: an extension is a module in this folder that exposes
`register(api)`, switched on by naming it in ASSISTANT_EXTENSIONS
(`extensions.<module>`). Nothing is registered by being here.
"""
