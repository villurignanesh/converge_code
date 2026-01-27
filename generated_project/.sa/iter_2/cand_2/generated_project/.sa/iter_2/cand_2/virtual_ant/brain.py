# Compatibility shim: re-export michael_ant.brain symbols so tests importing
# virtual_ant.brain still work.
from michael_ant.brain import *  # noqa: F401,F403
