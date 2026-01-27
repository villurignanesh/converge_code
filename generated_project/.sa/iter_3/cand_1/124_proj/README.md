# Michael: The Curious Ant (Python)

This project provides a minimal Python implementation of the ESE 124 course project.

## Run

From the `generated_project` directory:

```bash
python -m michael_ant.main "maze examples.txt" brain_example.txt --out actions_output.txt
```

Optional parameters:
- `--max-size N` (stack capacity)
- `--max-steps N` (execution step limit)

## Maze format

The program loads the **first** maze block in the maze file (first non-empty block; blocks separated by blank lines).

Characters:
- `#` wall
- `E` entry (optional; otherwise first open border cell is used)
- `B` book
- digits `0`-`9` puzzles worth that many points (requires one book to solve)

## Brain format

One instruction per line. Comments start with `#`.

Supported ops:
`MARK MOVE_F MOVE_B MOVE_L MOVE_R CWL CWR CWF CWB PUSH POP PEEK CLEAR BJPI CJPI BACKTRACK RP n t`
