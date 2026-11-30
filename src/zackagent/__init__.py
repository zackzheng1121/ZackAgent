"""ZackAgent: a local-first, hardware-aware, privacy-first agent.

The ``zackagent`` package is split into:

* core (``hardware``, ``llm``, ``tools``, ``agent``, ``storage``): pure Python,
  no web framework dependency.
* UI adapters (``api``): a FastAPI app that only wires core objects to HTTP.
"""

__version__ = "0.1.0"
