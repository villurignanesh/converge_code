#include "maze.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static int parse_dimensions(const char *token, int *rows, int *cols)
{
    if (!token || !rows || !cols)
    {
        return 0;
    }
    int r = 0;
    int c = 0;
    if (sscanf(token, "%d*%d", &r, &c) == 2 && r > 0 && c > 0)
    {
        *rows = r;
        *cols = c;
        return 1;
    }
    return 0;
}

static Cell parse_cell_token(const char *token)
{
    Cell cell;
    cell.type = CELL_EMPTY;
    cell.puzzle_points = 0;
    if (!token || token[0] == '\0')
    {
        return cell;
    }
    if (strcmp(token, "#") == 0)
    {
        cell.type = CELL_WALL;
        return cell;
    }
    if (strcmp(token, ".") == 0)
    {
        cell.type = CELL_EMPTY;
        return cell;
    }
    if (strcmp(token, "S") == 0)
    {
        cell.type = CELL_START;
        return cell;
    }
    if (strcmp(token, "B") == 0)
    {
        cell.type = CELL_BOOK;
        return cell;
    }
    if (token[0] == 'P')
    {
        cell.type = CELL_PUZZLE;
        cell.puzzle_points = 10;
        return cell;
    }
    return cell;
}

int maze_load(const char *path, int maze_index, Maze *out, FILE *log)
{
    if (!path || !out)
    {
        return 0;
    }
    FILE *file = fopen(path, "r");
    if (!file)
    {
        if (log)
        {
            fprintf(log, "ERROR: failed to open maze file '%s'\n", path);
        }
        return 0;
    }

    int current_index = -1;
    char token[64];
    int rows = 0;
    int cols = 0;
    int found = 0;

    while (fscanf(file, "%63s", token) == 1)
    {
        if (parse_dimensions(token, &rows, &cols))
        {
            current_index++;
            if (current_index == maze_index)
            {
                found = 1;
                break;
            }
            int skip = rows * cols;
            for (int i = 0; i < skip; i++)
            {
                if (fscanf(file, "%63s", token) != 1)
                {
                    break;
                }
            }
        }
    }

    if (!found)
    {
        if (log)
        {
            fprintf(log, "ERROR: maze index %d not found in '%s'\n", maze_index, path);
        }
        fclose(file);
        return 0;
    }

    out->rows = rows;
    out->cols = cols;
    out->cells = (Cell *)calloc((size_t)rows * (size_t)cols, sizeof(Cell));
    if (!out->cells)
    {
        fclose(file);
        return 0;
    }
    out->start_row = 0;
    out->start_col = 0;

    int total = rows * cols;
    for (int idx = 0; idx < total; idx++)
    {
        if (fscanf(file, "%63s", token) != 1)
        {
            if (log)
            {
                fprintf(log, "ERROR: unexpected EOF while reading maze\n");
            }
            free(out->cells);
            out->cells = NULL;
            fclose(file);
            return 0;
        }
        Cell cell = parse_cell_token(token);
        out->cells[idx] = cell;
        if (cell.type == CELL_START)
        {
            out->start_row = idx / cols;
            out->start_col = idx % cols;
        }
    }

    fclose(file);
    return 1;
}

void maze_free(Maze *maze)
{
    if (!maze)
    {
        return;
    }
    free(maze->cells);
    maze->cells = NULL;
    maze->rows = 0;
    maze->cols = 0;
}

int maze_in_bounds(const Maze *maze, int row, int col)
{
    return maze && row >= 0 && col >= 0 && row < maze->rows && col < maze->cols;
}

int maze_is_wall(const Maze *maze, int row, int col)
{
    if (!maze_in_bounds(maze, row, col))
    {
        return 1;
    }
    return maze->cells[row * maze->cols + col].type == CELL_WALL;
}

Cell *maze_cell(Maze *maze, int row, int col)
{
    if (!maze_in_bounds(maze, row, col))
    {
        return NULL;
    }
    return &maze->cells[row * maze->cols + col];
}

const Cell *maze_cell_const(const Maze *maze, int row, int col)
{
    if (!maze_in_bounds(maze, row, col))
    {
        return NULL;
    }
    return &maze->cells[row * maze->cols + col];
}
