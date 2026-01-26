# Michael: The Curious Ant (Python)

This project implements the ESE 124 course project in Python.

## Run

```bash
python main.py "maze examples.txt" brain_example.txt
# or
python -m virtual_ant "maze examples.txt" brain_example.txt
```

Optional third argument is the output log file path:

```bash
python main.py "maze examples.txt" brain_example.txt out_actions.txt
```

## Maze file format (supported)

The loader is intentionally permissive and supports common simple formats.

- The program loads **only the first maze** found in the file.
- Maze is a rectangular grid of characters.
- Walls: `#`
- Open corridor: space `' '` or `.`
- Entry: `E` (if missing, first non-wall cell is used)
- Book: `B`
- Puzzle: digits `1-9` (points = digit). Also supports `P` as a 1-point puzzle.

Multiple mazes can be separated by blank lines; only the first is used.

## Brain file format

One action per line, optionally with comments after `#`.

Actions:
- `MARK`
- `MOVE_F`, `MOVE_B`, `MOVE_L`, `MOVE_R`
- `CWL`, `CWR`, `CWF`, `CWB`
- `BJPI`, `CJPI`
- `PUSH`, `POP`, `PEEK`, `CLEAR`
- `BACKTRACK`
- `RP n t` (repeat the next `n` actions `t` times)

Nested `RP` is **rejected** with a clear error.

## Notes

- `MAX_SIZE` and `MAX_NUMBER_OF_STEPS` are in `virtual_ant/constants.py`.
- The action log is written to the output file.
- Final stats are printed to stdout: books, points, steps.
