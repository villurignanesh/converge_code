# Virtual Ant Project

## Build
```sh
make
```

## Run and Generate an Output Log
Use a maze file, an intelligence file (action list), and an output log path:
```sh
./ant "maze examples.txt" "intelligence/actions.txt" "outputs/basic_log.txt" --maze-index 0
```

## Run All Three Mazes + Average Score
This generates `outputs/all_mazes_log.txt` and appends the average points across the three mazes:
```sh
sh ./run_all_mazes.sh
```

## Optimize Actions with ConvergeCode
From the repo root, run the generator to optimize `intelligence/actions.txt` using simulated annealing:
```sh
python -m convergecode.run.generate "target_maze_project/README.md" --out "target_maze_project" --run-cmd "sh ./run_all_mazes.sh"
```
Agent behavior templates are not used in this task, so no extra flags are needed.

## View the Output Log
```sh
cat "outputs/basic_log.txt"
```

## Options
- `--maze-index N` selects which maze from `maze examples.txt` (0-based).
- `--max-steps N` overrides the max number of steps.
- `--max-size N` overrides the ant memory stack size.

## Scoring
Each puzzle is worth 10 points.

## Update the Intelligence
Edit `intelligence/actions.txt` to change the action sequence Michael runs.
