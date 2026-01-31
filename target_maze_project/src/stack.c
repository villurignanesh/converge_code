#include "stack.h"

#include <stdlib.h>

int stack_init(Stack *stack, int capacity)
{
    if (!stack || capacity <= 0)
    {
        return 0;
    }
    stack->data = (Position *)malloc(sizeof(Position) * (size_t)capacity);
    if (!stack->data)
    {
        return 0;
    }
    stack->top = -1;
    stack->capacity = capacity;
    return 1;
}

void stack_free(Stack *stack)
{
    if (!stack)
    {
        return;
    }
    free(stack->data);
    stack->data = NULL;
    stack->top = -1;
    stack->capacity = 0;
}

int stack_is_empty(const Stack *stack)
{
    return !stack || stack->top < 0;
}

int stack_is_full(const Stack *stack)
{
    return stack && stack->top >= stack->capacity - 1;
}

int stack_push(Stack *stack, Position value, FILE *log)
{
    if (!stack)
    {
        return 0;
    }
    if (stack_is_full(stack))
    {
        if (log)
        {
            fprintf(log, "WARN: stack full; PUSH ignored\n");
        }
        return 0;
    }
    stack->data[++stack->top] = value;
    return 1;
}

int stack_pop(Stack *stack, Position *out, FILE *log)
{
    if (!stack || !out)
    {
        return 0;
    }
    if (stack_is_empty(stack))
    {
        if (log)
        {
            fprintf(log, "WARN: stack empty; POP ignored\n");
        }
        return 0;
    }
    *out = stack->data[stack->top--];
    return 1;
}

int stack_peek(const Stack *stack, Position *out, FILE *log)
{
    if (!stack || !out)
    {
        return 0;
    }
    if (stack_is_empty(stack))
    {
        if (log)
        {
            fprintf(log, "WARN: stack empty; PEEK ignored\n");
        }
        return 0;
    }
    *out = stack->data[stack->top];
    return 1;
}

void stack_clear(Stack *stack)
{
    if (!stack)
    {
        return;
    }
    stack->top = -1;
}
