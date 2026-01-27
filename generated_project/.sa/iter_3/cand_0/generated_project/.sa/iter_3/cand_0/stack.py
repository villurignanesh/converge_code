# Top-level compatibility shim: re-export michael_ant.stack symbols
from michael_ant.stack import *

__all__ = ["Position", "Stack", "StackOverflowError", "StackUnderflowError"]
