import importlib
import inspect
import pytest

# Try to import the stack module implemented by the student
stack = importlib.import_module('stack')

# Helper to create a Stack instance supporting either positional or keyword constructor
def make_stack(max_size):
    StackCls = getattr(stack, 'Stack', None)
    if StackCls is None:
        pytest.skip("Module 'stack' must define a 'Stack' class")
    try:
        return StackCls(max_size)
    except TypeError:
        # try keyword style
        return StackCls(max_size=max_size)


def test_stack_api_and_basic_behavior():
    s = make_stack(2)

    # verify basic methods exist
    for name in ('push', 'pop', 'peek', 'clear', 'empty', 'full'):
        assert hasattr(s, name), f"Stack missing method: {name}"

    # initial state
    assert s.empty() is True
    assert s.full() is False

    # push two integer positions
    s.push((1, 2))
    s.push((3, 4))
    assert s.full() is True
    assert s.empty() is False

    # peek does not remove
    top = s.peek()
    assert isinstance(top, tuple) and len(top) == 2
    assert isinstance(top[0], int) and isinstance(top[1], int)

    # size should remain after peek if a size() exists; otherwise infer via empty/full through ops
    # pop returns last pushed (LIFO)
    popped = s.pop()
    assert popped == (3, 4)

    popped = s.pop()
    assert popped == (1, 2)
    assert s.empty() is True

    # popping empty stack raises
    with pytest.raises(Exception):
        s.pop()

    # clear should leave it empty
    s.push((7, 8))
    s.clear()
    assert s.empty() is True


def test_stack_capacity_violations_and_type_checks():
    s = make_stack(1)
    s.push((0, 0))
    # pushing beyond capacity must raise
    with pytest.raises(Exception):
        s.push((1, 1))

    # pushing non-integer coordinates should raise TypeError or ValueError
    s = make_stack(2)
    with pytest.raises((TypeError, ValueError)):
        s.push((1.5, 2))
    with pytest.raises((TypeError, ValueError)):
        s.push(("a", 2))


# If the student provided constants in the module, do a light check (optional)
def test_optional_constants():
    # If MAX_SIZE constant exists, it must be an int > 0
    if hasattr(stack, 'MAX_SIZE'):
        assert isinstance(stack.MAX_SIZE, int) and stack.MAX_SIZE > 0
