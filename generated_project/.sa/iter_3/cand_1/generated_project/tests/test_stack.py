import pytest

from michael_ant.stack import Position, Stack, StackOverflowError, StackUnderflowError


def test_stack_push_pop_peek_clear():
    s = Stack[Position](max_size=2)
    assert s.empty() and not s.full()

    s.push(Position(1, 2))
    assert len(s) == 1
    assert s.peek() == Position(1, 2)

    s.push(Position(3, 4))
    assert s.full()

    with pytest.raises(StackOverflowError):
        s.push(Position(5, 6))

    assert s.pop() == Position(3, 4)
    assert s.pop() == Position(1, 2)

    with pytest.raises(StackUnderflowError):
        s.pop()

    s.push(Position(7, 8))
    s.clear()
    assert s.empty()
