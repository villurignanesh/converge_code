#ifndef VA_H
#define VA_H

#include <stdio.h>

#include "maze.h"
#include "stack.h"

typedef enum
{
    ACTION_MARK = 0,
    ACTION_MOVE_F,
    ACTION_MOVE_B,
    ACTION_MOVE_L,
    ACTION_MOVE_R,
    ACTION_CWL,
    ACTION_CWR,
    ACTION_CWF,
    ACTION_CWB,
    ACTION_PUSH,
    ACTION_POP,
    ACTION_PEEK,
    ACTION_CLEAR,
    ACTION_BJPI,
    ACTION_CJPI,
    ACTION_BACKTRACK,
    ACTION_RP,
    ACTION_INVALID
} ActionType;

typedef struct
{
    ActionType type;
    int n;
    int t;
} Instruction;

typedef struct
{
    int steps;
    int points;
    int books;
    int puzzles_solved;
} Stats;

typedef struct
{
    int row;
    int col;
    int rows;
    int cols;
    unsigned char *pheromone;
    Stack memory;
    Position last_memory;
    int last_memory_valid;
    int last_itch_dir;
    int last_itch_distance;
    int last_itch_valid;
} VirtualAnt;

int va_init(VirtualAnt *ant, const Maze *maze, int max_stack, FILE *log);
void va_free(VirtualAnt *ant);
void va_reset(VirtualAnt *ant, const Maze *maze);

int va_execute_action(VirtualAnt *ant, const Maze *maze, ActionType type,
                      Stats *stats, FILE *log);
int va_execute_program(VirtualAnt *ant, const Maze *maze,
                       const Instruction *instructions, int count,
                       int max_steps, Stats *stats, FILE *log);

const char *action_name(ActionType type);

#endif
