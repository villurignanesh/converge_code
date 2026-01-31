#include "instructions.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static void trim_left(char **str)
{
    while (**str && isspace((unsigned char)**str))
    {
        (*str)++;
    }
}

static ActionType parse_action(const char *token)
{
    if (!token)
    {
        return ACTION_INVALID;
    }
    if (strcmp(token, "MARK") == 0)
        return ACTION_MARK;
    if (strcmp(token, "MOVE_F") == 0)
        return ACTION_MOVE_F;
    if (strcmp(token, "MOVE_B") == 0)
        return ACTION_MOVE_B;
    if (strcmp(token, "MOVE_L") == 0)
        return ACTION_MOVE_L;
    if (strcmp(token, "MOVE_R") == 0)
        return ACTION_MOVE_R;
    if (strcmp(token, "CWL") == 0)
        return ACTION_CWL;
    if (strcmp(token, "CWR") == 0)
        return ACTION_CWR;
    if (strcmp(token, "CWF") == 0)
        return ACTION_CWF;
    if (strcmp(token, "CWB") == 0)
        return ACTION_CWB;
    if (strcmp(token, "PUSH") == 0)
        return ACTION_PUSH;
    if (strcmp(token, "POP") == 0)
        return ACTION_POP;
    if (strcmp(token, "PEEK") == 0)
        return ACTION_PEEK;
    if (strcmp(token, "CLEAR") == 0)
        return ACTION_CLEAR;
    if (strcmp(token, "BJPI") == 0)
        return ACTION_BJPI;
    if (strcmp(token, "CJPI") == 0)
        return ACTION_CJPI;
    if (strcmp(token, "BACKTRACK") == 0)
        return ACTION_BACKTRACK;
    if (strcmp(token, "RP") == 0)
        return ACTION_RP;
    return ACTION_INVALID;
}

int read_instructions(const char *path, Instruction **out, int *count, FILE *log)
{
    if (!path || !out || !count)
    {
        return 0;
    }
    FILE *file = fopen(path, "r");
    if (!file)
    {
        if (log)
        {
            fprintf(log, "ERROR: failed to open intelligence file '%s'\n", path);
        }
        return 0;
    }

    int capacity = 64;
    int used = 0;
    Instruction *list = (Instruction *)malloc(sizeof(Instruction) * (size_t)capacity);
    if (!list)
    {
        fclose(file);
        return 0;
    }

    char line[256];
    while (fgets(line, sizeof(line), file))
    {
        char *cursor = line;
        trim_left(&cursor);
        if (*cursor == '\0' || *cursor == '\n')
        {
            continue;
        }
        if (*cursor == '#')
        {
            continue;
        }
        if (cursor[0] == '/' && cursor[1] == '/')
        {
            continue;
        }

        char token[32] = {0};
        int n = 0;
        int t = 0;
        int parts = sscanf(cursor, "%31s %d %d", token, &n, &t);
        if (parts < 1)
        {
            continue;
        }

        ActionType action = parse_action(token);
        if (action == ACTION_INVALID)
        {
            if (log)
            {
                fprintf(log, "WARN: unknown action '%s' ignored\n", token);
            }
            continue;
        }

        Instruction instr;
        instr.type = action;
        instr.n = 0;
        instr.t = 0;
        if (action == ACTION_RP)
        {
            if (parts < 3 || n <= 0 || t <= 0)
            {
                if (log)
                {
                    fprintf(log, "WARN: malformed RP ignored\n");
                }
                continue;
            }
            instr.n = n;
            instr.t = t;
        }

        if (used >= capacity)
        {
            capacity *= 2;
            Instruction *next = (Instruction *)realloc(list, sizeof(Instruction) * (size_t)capacity);
            if (!next)
            {
                free(list);
                fclose(file);
                return 0;
            }
            list = next;
        }
        list[used++] = instr;
    }

    fclose(file);
    *out = list;
    *count = used;
    return 1;
}

void free_instructions(Instruction *instructions)
{
    free(instructions);
}
