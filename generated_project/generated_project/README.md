# Michael: The Curious Ant (Python)

This project implements the ESE 124 course project in Python.

## What it does
- Loads the **first maze** from a maze file.
- Loads a **brain** file (action sequence).
- Executes actions with a hard cap of **MAX_NUMBER_OF_STEPS**.
- Writes the **performed actions** to an output file.
- Prints final stats: **books collected**, **puzzles solved**, **points**, **steps performed**.

## Maze format (supported)
The loader is intentionally permissive:
- The maze file may contain multiple mazes separated by blank lines; **only the first maze is loaded**.
- Each maze is a rectangular grid of characters.

Recognized characters:
- `#` wall
- space `' '` corridor
- `E` entry (exactly one required)
- `B` book
- digits `1`..`9` puzzle worth that many points
- `P` pheromone (optional; program also tracks pheromone separately)

## Brain/action file format
One action per line. Lines may contain comments after `#`.

Actions:
- `MARK`
- `MOVE_F`, `MOVE_B`, `MOVE_L`, `MOVE_R`
- `CWL`, `CWR`, `CWF`, `CWB`
- `BJPI`, `CJPI`
- `PUSH`, `POP`, `PEEK`, `CLEAR`
- `BACKTRACK`
- `RP n t` (repeat the next `n` actions for `t` times; supports nesting)

## Run
From `generated_project/`:

```bash
python -m michael_ant.cli "maze examples.txt" brain_example.txt -o performed_actions.txt
```

You can override constants:

```bash
python -m michael_ant.cli "maze examples.txt" brain_example.txt -o performed_actions.txt --max-size 64 --max-steps 20000
```

## Notes
- Movement into a wall is a no-op but still counts as a performed step.
- `CW*` computes `x` = number of consecutive cells in that direction that are **corridor-like** and **pheromone-free**, stopping before a wall.
- `BJPI` jumps exactly `x` cells in the last-itched direction; `CJPI` jumps 1 cell. If blocked or no itch, no movement.
- Puzzle solving: stepping onto a puzzle cell solves it **only if** you have an available book; each solved puzzle consumes exactly one book.
