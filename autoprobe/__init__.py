"""AutoProbe: open-ended discovery of LLM tool-use capabilities and vulnerabilities.

Default mode is offline and free. No network call is ever issued unless a command
is explicitly run with ``--live`` *and* an explicit ``--budget-usd`` ceiling.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
