#ifndef MAZE_H
#define MAZE_H

#include <stdio.h>

typedef enum
{
    CELL_EMPTY = 0,
    CELL_WALL,
    CELL_START,
    CELL_BOOK,
    CELL_PUZZLE
} CellType;

typedef struct
{
    CellType type;
    int puzzle_points;
} Cell;

typedef struct
{
    int rows;
    int cols;
    Cell *cells;
    int start_row;
    int start_col;
} Maze;

int maze_load(const char *path, int maze_index, Maze *out, FILE *log);
void maze_free(Maze *maze);
int maze_in_bounds(const Maze *maze, int row, int col);
int maze_is_wall(const Maze *maze, int row, int col);
Cell *maze_cell(Maze *maze, int row, int col);
const Cell *maze_cell_const(const Maze *maze, int row, int col);

#endif
