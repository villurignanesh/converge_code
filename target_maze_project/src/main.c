#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "instructions.h"
#include "maze.h"
#include "va.h"

#define MAX_SIZE 64
#define MAX_NUMBER_OF_STEPS 1000

static void print_usage(const char *prog)
{
    printf("Usage: %s <maze_file> <intelligence_file> <output_file> "
           "[--maze-index N] [--max-steps N] [--max-size N]\n",
           prog);
}

static int parse_positive_int(const char *value, int *out)
{
    if (!value || !out)
    {
        return 0;
    }
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    if (!end || *end != '\0' || parsed <= 0)
    {
        return 0;
    }
    *out = (int)parsed;
    return 1;
}

static int parse_nonneg_int(const char *value, int *out)
{
    if (!value || !out)
    {
        return 0;
    }
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    if (!end || *end != '\0' || parsed < 0)
    {
        return 0;
    }
    *out = (int)parsed;
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        print_usage(argv[0]);
        return 1;
    }

    const char *maze_path = argv[1];
    const char *intel_path = argv[2];
    const char *out_path = argv[3];
    int maze_index = 0;
    int max_steps = MAX_NUMBER_OF_STEPS;
    int max_size = MAX_SIZE;

    for (int i = 4; i < argc; i++)
    {
        if (strcmp(argv[i], "--maze-index") == 0 && i + 1 < argc)
        {
            if (!parse_nonneg_int(argv[i + 1], &maze_index))
            {
                fprintf(stderr, "Invalid maze index\n");
                return 1;
            }
            i++;
        }
        else if (strcmp(argv[i], "--max-steps") == 0 && i + 1 < argc)
        {
            if (!parse_positive_int(argv[i + 1], &max_steps))
            {
                fprintf(stderr, "Invalid max steps\n");
                return 1;
            }
            i++;
        }
        else if (strcmp(argv[i], "--max-size") == 0 && i + 1 < argc)
        {
            if (!parse_positive_int(argv[i + 1], &max_size))
            {
                fprintf(stderr, "Invalid max size\n");
                return 1;
            }
            i++;
        }
        else
        {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    FILE *log = fopen(out_path, "w");
    if (!log)
    {
        fprintf(stderr, "Failed to open output file '%s'\n", out_path);
        return 1;
    }

    Maze maze;
    if (!maze_load(maze_path, maze_index, &maze, log))
    {
        fclose(log);
        return 1;
    }

    Instruction *instructions = NULL;
    int instruction_count = 0;
    if (!read_instructions(intel_path, &instructions, &instruction_count, log))
    {
        maze_free(&maze);
        fclose(log);
        return 1;
    }

    VirtualAnt ant;
    if (!va_init(&ant, &maze, max_size, log))
    {
        free_instructions(instructions);
        maze_free(&maze);
        fclose(log);
        return 1;
    }

    Stats stats;
    fprintf(log, "BEGIN EXECUTION\n");
    fprintf(log, "CONFIG: max_steps=%d max_stack=%d\n", max_steps, max_size);
    fprintf(log, "INSTRUCTIONS: %d\n", instruction_count);
    va_execute_program(&ant, &maze, instructions, instruction_count,
                       max_steps, &stats, log);
    fprintf(log, "END EXECUTION\n");
    fprintf(log, "STATS: steps=%d puzzles=%d points=%d books=%d\n",
            stats.steps, stats.puzzles_solved, stats.points, stats.books);

    va_free(&ant);
    free_instructions(instructions);
    maze_free(&maze);
    fclose(log);
    return 0;
}
