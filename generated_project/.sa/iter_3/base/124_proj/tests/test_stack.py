import pytest

from michael_ant.stack_adt import Stack, StackEmptyError, StackFullError


def test_stack_push_pop_peek_clear():
    s = Stack[int](max_size=2)
    assert s.empty()
    s.push(1)
    s.push(2)
    assert s.full()
    assert s.peek() == 2
    assert s.pop() == 2
    assert s.pop() == 1
    assert s.empty()
    s.push(3)
    s.clear()
    assert s.empty()


def test_stack_overflow_underflow():
    s = Stack[int](max_size=1)
    s.push(1)
    with pytest.raises(StackFullError):
        s.push(2)
    s.pop()
    with pytest.raises(StackEmptyError):
        s.pop()
