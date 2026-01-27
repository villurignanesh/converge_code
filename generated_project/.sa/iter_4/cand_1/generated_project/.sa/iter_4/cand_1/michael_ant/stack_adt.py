from .stack import *

# Provide a module alias 'stack_adt' that re-exports stack primitives
__all__ = [
    "Position",
    "Stack",
    "StackOverflowError",
    "StackUnderflowError",
]
