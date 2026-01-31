#ifndef STACK_H
#define STACK_H

#include <stdio.h>

typedef struct {
    int row;
    int col;
} Position;

typedef struct {
    Position *data;
    int top;
    int capacity;
} Stack;

int stack_init(Stack *stack, int capacity);
void stack_free(Stack *stack);
int stack_is_empty(const Stack *stack);
int stack_is_full(const Stack *stack);
int stack_push(Stack *stack, Position value, FILE *log);
int stack_pop(Stack *stack, Position *out, FILE *log);
int stack_peek(const Stack *stack, Position *out, FILE *log);
void stack_clear(Stack *stack);

#endif
