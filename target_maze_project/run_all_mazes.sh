#!/bin/sh
set -e

make

./ant "maze examples.txt" "intelligence/actions.txt" "outputs/maze0_log.txt" --maze-index 0
./ant "maze examples.txt" "intelligence/actions.txt" "outputs/maze1_log.txt" --maze-index 1
./ant "maze examples.txt" "intelligence/actions.txt" "outputs/maze2_log.txt" --maze-index 2

get_points() {
  awk '
    /^STATS:/ {
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^points=/) {
          split($i, a, "=");
          print a[2];
          exit;
        }
      }
    }
  ' "$1"
}

maze1_points=$(get_points "outputs/maze0_log.txt")
maze2_points=$(get_points "outputs/maze1_log.txt")
maze3_points=$(get_points "outputs/maze2_log.txt")

avg_points=$(
  awk -v m1="$maze1_points" -v m2="$maze2_points" -v m3="$maze3_points" '
    BEGIN {
      sum = m1 + m2 + m3;
      printf "%.2f", sum / 3;
    }
  '
)

{
  printf "AVERAGESCORE: %s\n" "$avg_points"
  printf "MAZE1: %s\n" "$maze1_points"
  printf "MAZE2: %s\n" "$maze2_points"
  printf "MAZE3: %s\n\n" "$maze3_points"
  printf "MAZE1 OUTPUT:\n"
  cat "outputs/maze0_log.txt"
  printf "\nMAZE2 OUTPUT:\n"
  cat "outputs/maze1_log.txt"
  printf "\nMAZE3 OUTPUT:\n"
  cat "outputs/maze2_log.txt"
} > "outputs/all_mazes_log.txt"
