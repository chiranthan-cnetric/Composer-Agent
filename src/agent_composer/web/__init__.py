"""Local web UI for Agent Composer.

Note: do not import `app` into this package namespace — it shadows the
`agent_composer.web.app` submodule and breaks reloads / monkeypatches.
"""

from agent_composer.web.app import create_app

__all__ = ["create_app"]
