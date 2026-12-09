"""
HGA NEW: central brain components built on top of Home Generative Agent.

Layers implemented in this package (see docs/hga-new/):

- ``types``: shared identities, permission levels, task states and records.
- ``model_router``: free cloud model routing with quotas, cooldowns and
  bounded fallback (Gemini, Groq, OpenRouter ``:free`` through their
  OpenAI-compatible endpoints).
- ``gateway``: the single path every Home Assistant service call from an
  agent takes, with permission levels, a kill switch, an execution budget,
  per-entity locks and an audit trail.
- ``iceman``: the ICEMAN operational agent. Its model (OpenCode Zen
  ``iceman-free``) is reached through the OpenCode app's LAN API, in a
  session with no tools; ICEMAN only proposes actions in a JSON protocol and
  the gateway executes them.
"""
