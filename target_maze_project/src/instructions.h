#ifndef INSTRUCTIONS_H
#define INSTRUCTIONS_H

#include <stdio.h>

#include "va.h"

int read_instructions(const char *path, Instruction **out, int *count, FILE *log);
void free_instructions(Instruction *instructions);

#endif
