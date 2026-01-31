CC = gcc
CFLAGS = -std=c11 -Wall -Wextra -Werror -O2

SRC = src/main.c src/maze.c src/stack.c src/va.c src/instructions.c
OBJ = $(SRC:.c=.o)

ant: $(OBJ)
	$(CC) $(CFLAGS) -o ant $(OBJ)

clean:
	rm -f $(OBJ) ant
