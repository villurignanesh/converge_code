"""Compatibility shim for tests expecting `import michael_ant` as a module.

Prefer importing from the `michael_ant` package.
"""

from michael_ant import *  # noqa: F401,F403
