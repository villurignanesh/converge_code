#include "va.h"

#include <stdlib.h>
#include <string.h>

enum
{
    DIR_LEFT = 0,
    DIR_RIGHT = 1,
    DIR_FORWARD = 2,
    DIR_BACKWARD = 3
};

static int dir_delta_row(int dir)
{
    switch (dir)
    {
    case DIR_FORWARD:
        return 1;
    case DIR_BACKWARD:
        return -1;
    default:
        return 0;
    }
}

static int dir_delta_col(int dir)
{
    switch (dir)
    {
    case DIR_RIGHT:
        return 1;
    case DIR_LEFT:
        return -1;
    default:
        return 0;
    }
}

static void log_position(FILE *log, const VirtualAnt *ant)
{
    if (log && ant)
    {
        fprintf(log, "POS: (%d,%d)\n", ant->row, ant->col);
    }
}

static int is_free_cell(const Maze *maze, const VirtualAnt *ant, int row, int col)
{
    if (!maze_in_bounds(maze, row, col))
    {
        return 0;
    }
    if (maze_is_wall(maze, row, col))
    {
        return 0;
    }
    if (ant->pheromone[row * ant->cols + col])
    {
        return 0;
    }
    return 1;
}

static void apply_cell_effects(VirtualAnt *ant, Maze *maze, Stats *stats, FILE *log)
{
    Cell *cell = maze_cell(maze, ant->row, ant->col);
    if (!cell || !stats)
    {
        return;
    }
    if (cell->type == CELL_BOOK)
    {
        stats->books += 1;
        cell->type = CELL_EMPTY;
        if (log)
        {
            fprintf(log, "EVENT: collected book (books=%d)\n", stats->books);
        }
    }
    else if (cell->type == CELL_PUZZLE)
    {
        if (stats->books > 0)
        {
            stats->books -= 1;
            stats->puzzles_solved += 1;
            stats->points += cell->puzzle_points;
            cell->type = CELL_EMPTY;
            if (log)
            {
                fprintf(log, "EVENT: solved puzzle (+%d points, total=%d)\n",
                        cell->puzzle_points, stats->points);
            }
        }
        else if (log)
        {
            fprintf(log, "EVENT: puzzle found but no books\n");
        }
    }
}

int va_init(VirtualAnt *ant, const Maze *maze, int max_stack, FILE *log)
{
    if (!ant || !maze)
    {
        return 0;
    }
    memset(ant, 0, sizeof(*ant));
    ant->rows = maze->rows;
    ant->cols = maze->cols;
    ant->row = maze->start_row;
    ant->col = maze->start_col;
    ant->pheromone = (unsigned char *)calloc((size_t)maze->rows * (size_t)maze->cols, 1);
    if (!ant->pheromone)
    {
        return 0;
    }
    if (!stack_init(&ant->memory, max_stack))
    {
        free(ant->pheromone);
        ant->pheromone = NULL;
        return 0;
    }
    ant->last_memory_valid = 0;
    ant->last_itch_valid = 0;
    if (log)
    {
        fprintf(log, "INIT: start at (%d,%d)\n", ant->row, ant->col);
    }
    return 1;
}

void va_free(VirtualAnt *ant)
{
    if (!ant)
    {
        return;
    }
    free(ant->pheromone);
    ant->pheromone = NULL;
    stack_free(&ant->memory);
}

void va_reset(VirtualAnt *ant, const Maze *maze)
{
    if (!ant || !maze)
    {
        return;
    }
    ant->row = maze->start_row;
    ant->col = maze->start_col;
    if (ant->pheromone)
    {
        memset(ant->pheromone, 0, (size_t)maze->rows * (size_t)maze->cols);
    }
    stack_clear(&ant->memory);
    ant->last_memory_valid = 0;
    ant->last_itch_valid = 0;
}

static int try_move(VirtualAnt *ant, Maze *maze, int drow, int dcol, Stats *stats, FILE *log)
{
    int new_row = ant->row + drow;
    int new_col = ant->col + dcol;
    if (!maze_in_bounds(maze, new_row, new_col) || maze_is_wall(maze, new_row, new_col))
    {
        if (log)
        {
            fprintf(log, "BLOCKED: wall or out of bounds\n");
        }
        return 0;
    }
    ant->row = new_row;
    ant->col = new_col;
    apply_cell_effects(ant, maze, stats, log);
    return 1;
}

static int teleport_to(VirtualAnt *ant, Maze *maze, Position pos, Stats *stats, FILE *log)
{
    if (!maze_in_bounds(maze, pos.row, pos.col) || maze_is_wall(maze, pos.row, pos.col))
    {
        if (log)
        {
            fprintf(log, "WARN: BACKTRACK target invalid; ignored\n");
        }
        return 0;
    }
    ant->row = pos.row;
    ant->col = pos.col;
    apply_cell_effects(ant, maze, stats, log);
    return 1;
}

static int do_cw(VirtualAnt *ant, const Maze *maze, int dir, FILE *log)
{
    int drow = dir_delta_row(dir);
    int dcol = dir_delta_col(dir);
    int count = 0;
    int row = ant->row + drow;
    int col = ant->col + dcol;
    while (maze_in_bounds(maze, row, col) && !maze_is_wall(maze, row, col))
    {
        if (!is_free_cell(maze, ant, row, col))
        {
            break;
        }
        count++;
        row += drow;
        col += dcol;
    }
    ant->last_itch_dir = dir;
    ant->last_itch_distance = count;
    ant->last_itch_valid = (count > 0);
    if (log)
    {
        fprintf(log, "ITCH: dir=%d distance=%d\n", dir, count);
    }
    return 1;
}

static int do_jump(VirtualAnt *ant, Maze *maze, int cautious, Stats *stats, FILE *log)
{
    if (!ant->last_itch_valid)
    {
        if (log)
        {
            fprintf(log, "WARN: no itch to act on; jump ignored\n");
        }
        return 1;
    }
    int distance = cautious ? 1 : ant->last_itch_distance;
    int drow = dir_delta_row(ant->last_itch_dir);
    int dcol = dir_delta_col(ant->last_itch_dir);
    int moved = 0;
    for (int i = 0; i < distance; i++)
    {
        if (!try_move(ant, maze, drow, dcol, stats, log))
        {
            if (i == 0 && distance > 0)
            {
                ant->last_itch_valid = 0;
                ant->last_itch_distance = 0;
                return 0;
            }
            break;
        }
        moved = 1;
    }
    ant->last_itch_valid = 0;
    ant->last_itch_distance = 0;
    return moved ? 1 : 1;
}

int va_execute_action(VirtualAnt *ant, const Maze *maze, ActionType type,
                      Stats *stats, FILE *log)
{
    if (!ant || !maze || !stats)
    {
        return 0;
    }
    if (log)
    {
        fprintf(log, "ACTION: %s\n", action_name(type));
    }
    int moved = 0;
    switch (type)
    {
    case ACTION_MARK:
        ant->pheromone[ant->row * ant->cols + ant->col] = 1;
        moved = 1;
        break;
    case ACTION_MOVE_F:
        moved = try_move(ant, (Maze *)maze, 1, 0, stats, log);
        break;
    case ACTION_MOVE_B:
        moved = try_move(ant, (Maze *)maze, -1, 0, stats, log);
        break;
    case ACTION_MOVE_L:
        moved = try_move(ant, (Maze *)maze, 0, -1, stats, log);
        break;
    case ACTION_MOVE_R:
        moved = try_move(ant, (Maze *)maze, 0, 1, stats, log);
        break;
    case ACTION_CWL:
        moved = do_cw(ant, maze, DIR_LEFT, log);
        break;
    case ACTION_CWR:
        moved = do_cw(ant, maze, DIR_RIGHT, log);
        break;
    case ACTION_CWF:
        moved = do_cw(ant, maze, DIR_FORWARD, log);
        break;
    case ACTION_CWB:
        moved = do_cw(ant, maze, DIR_BACKWARD, log);
        break;
    case ACTION_PUSH:
    {
        Position pos = {ant->row, ant->col};
        stack_push(&ant->memory, pos, log);
        moved = 1;
        break;
    }
    case ACTION_POP:
    {
        Position pos;
        if (stack_pop(&ant->memory, &pos, log))
        {
            ant->last_memory = pos;
            ant->last_memory_valid = 1;
        }
        moved = 1;
        break;
    }
    case ACTION_PEEK:
    {
        Position pos;
        if (stack_peek(&ant->memory, &pos, log))
        {
            ant->last_memory = pos;
            ant->last_memory_valid = 1;
        }
        moved = 1;
        break;
    }
    case ACTION_CLEAR:
        stack_clear(&ant->memory);
        ant->last_memory_valid = 0;
        moved = 1;
        break;
    case ACTION_BJPI:
        moved = do_jump(ant, (Maze *)maze, 0, stats, log);
        break;
    case ACTION_CJPI:
        moved = do_jump(ant, (Maze *)maze, 1, stats, log);
        break;
    case ACTION_BACKTRACK:
        if (ant->last_memory_valid)
        {
            moved = teleport_to(ant, (Maze *)maze, ant->last_memory, stats, log);
        }
        else if (log)
        {
            fprintf(log, "WARN: no memory to backtrack to\n");
        }
        break;
    case ACTION_RP:
    case ACTION_INVALID:
    default:
        if (log)
        {
            fprintf(log, "WARN: invalid action encountered\n");
        }
        return 0;
    }
    if (moved)
    {
        log_position(log, ant);
    }
    return moved;
}

static int execute_sequence(VirtualAnt *ant, const Maze *maze,
                            const Instruction *instructions, int count,
                            int start, int end,
                            int max_steps, Stats *stats, FILE *log,
                            int *global_steps)
{
    int index = start;
    while (index < end && *global_steps < max_steps)
    {
        Instruction instr = instructions[index];
        if (instr.type == ACTION_RP)
        {
            int block_start = index + 1;
            int block_end = block_start + instr.n;
            if (block_end > count)
            {
                if (log)
                {
                    fprintf(log, "WARN: RP block out of bounds; stopping\n");
                }
                return 0;
            }
            for (int rep = 0; rep < instr.t && *global_steps < max_steps; rep++)
            {
                execute_sequence(ant, maze, instructions, count,
                                 block_start, block_end, max_steps, stats, log, global_steps);
            }
            index = block_end;
            continue;
        }

        int progressed = va_execute_action(ant, maze, instr.type, stats, log);
        if (progressed)
        {
            *global_steps += 1;
            stats->steps = *global_steps;
        }
        index += 1;
    }
    return 1;
}

int va_execute_program(VirtualAnt *ant, const Maze *maze,
                       const Instruction *instructions, int count,
                       int max_steps, Stats *stats, FILE *log)
{
    if (!ant || !maze || !instructions || !stats)
    {
        return 0;
    }
    int steps = 0;
    stats->steps = 0;
    stats->points = 0;
    stats->books = 0;
    stats->puzzles_solved = 0;
    execute_sequence(ant, maze, instructions, count, 0, count, max_steps, stats, log, &steps);
    return 1;
}

const char *action_name(ActionType type)
{
    switch (type)
    {
    case ACTION_MARK:
        return "MARK";
    case ACTION_MOVE_F:
        return "MOVE_F";
    case ACTION_MOVE_B:
        return "MOVE_B";
    case ACTION_MOVE_L:
        return "MOVE_L";
    case ACTION_MOVE_R:
        return "MOVE_R";
    case ACTION_CWL:
        return "CWL";
    case ACTION_CWR:
        return "CWR";
    case ACTION_CWF:
        return "CWF";
    case ACTION_CWB:
        return "CWB";
    case ACTION_PUSH:
        return "PUSH";
    case ACTION_POP:
        return "POP";
    case ACTION_PEEK:
        return "PEEK";
    case ACTION_CLEAR:
        return "CLEAR";
    case ACTION_BJPI:
        return "BJPI";
    case ACTION_CJPI:
        return "CJPI";
    case ACTION_BACKTRACK:
        return "BACKTRACK";
    case ACTION_RP:
        return "RP";
    case ACTION_INVALID:
    default:
        return "INVALID";
    }
}
