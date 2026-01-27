# Compatibility shim expected by tests: re-export symbols from michael_ant.stack
from .stack import *

__all__ = getattr(__import__(__name__.split(".")[0] + ".stack", fromlist=["*"]), "__all__", ["Position", "Stack", "StackOverflowError", "StackUnderflowError"])  # pragma: no cover
