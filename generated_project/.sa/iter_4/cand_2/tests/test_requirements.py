import os
import glob
import importlib.util
import types

# Helper to load a module from filename
def load_module_from_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_file(patterns):
    for p in patterns:
        for f in glob.glob(p, recursive=True):
            return f
    return None


def test_python_adts_exist():
    # Look for stack*.py and va*.py anywhere in repo
    stack_path = find_file(['**/stack.py', '**/stack_*.py', 'stack*.py', '**/stack/*.py'])
    va_path = find_file(['**/va.py', '**/va_*.py', 'va*.py', '**/va/*.py'])
    assert stack_path is not None, "Could not find a Python stack ADT file (stack*.py)"
    assert va_path is not None, "Could not find a Python VA ADT file (va*.py)"


def test_stack_api_and_behavior():
    stack_path = find_file(['**/stack.py', '**/stack_*.py', 'stack*.py'])
    assert stack_path is not None, "stack module file not found"
    mod = load_module_from_path(stack_path, 'student_stack')

    # Find a Stack class in the module
    Stack = None
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if isinstance(obj, type) and attr.lower().startswith('stack'):
            Stack = obj
            break
    assert Stack is not None, "No Stack class found in stack module"

    # Instantiate with small size (try constructor signatures)
    try:
        s = Stack(3)
    except TypeError:
        try:
            s = Stack(max_size=3)
        except Exception as e:
            s = Stack()

    # Check required methods
    for method in ('push', 'pop', 'peek', 'clear', 'empty', 'full'):
        assert hasattr(s, method), f"Stack is missing required method: {method}"

    # Basic push/pop/peek behavior
    s.clear()
    assert s.empty() is True, "new/cleared stack should be empty"

    s.push((1, 2))
    assert s.empty() is False, "stack should not be empty after push"

    # push second element
    s.push((3, 4))
    top = s.peek()
    assert isinstance(top, tuple) and len(top) == 2, "peek should return a (x,y) tuple"
    assert all(isinstance(v, int) for v in top), "stack coordinates should be integers"

    p = s.pop()
    assert isinstance(p, tuple) and len(p) == 2, "pop should return a (x,y) tuple"

    # pop remaining
    try:
        s.pop()
    except Exception:
        # acceptable if raise on empty
        pass

    # After popping all, stack should be empty or pop raises
    if hasattr(s, 'empty'):
        assert s.empty() is True, "stack should be empty after popping all elements"

    # Test full detection by pushing until full or until full() True
    s.clear()
    # Determine max size by pushing until full() True or an exception
    pushed = 0
    max_trials = 50
    for i in range(max_trials):
        try:
            s.push((i, i))
            pushed += 1
            if s.full():
                break
        except Exception:
            break
    assert pushed > 0, "could not push any element into the stack; check push implementation"


def test_constants_present_in_va():
    va_path = find_file(['**/va.py', '**/va_*.py', 'va*.py'])
    main_path = find_file(['**/main.py', 'main*.py'])

    module_path = va_path or main_path
    assert module_path is not None, "Could not find va.py or main.py to check constants"

    mod = load_module_from_path(module_path, 'student_va')

    assert hasattr(mod, 'MAX_NUMBER_OF_STEPS'), 'MAX_NUMBER_OF_STEPS constant not found'
    assert hasattr(mod, 'MAX_SIZE'), 'MAX_SIZE constant not found'
    mns = getattr(mod, 'MAX_NUMBER_OF_STEPS')
    ms = getattr(mod, 'MAX_SIZE')
    assert isinstance(mns, int) and mns > 0, 'MAX_NUMBER_OF_STEPS must be a positive integer'
    assert isinstance(ms, int) and ms > 0, 'MAX_SIZE must be a positive integer'


def test_example_brain_and_maze_files_present():
    # Look for typical example filenames mentioned in the spec
    brain = find_file(['**/brain_example.txt', '**/brain*.txt', 'brain_example.txt'])
    maze = find_file(['**/maze examples.txt', '**/maze_examples.txt', '**/maze*.txt', 'maze examples.txt'])
    assert brain is not None, 'brain example file (brain_example.txt) not found in repository'
    assert os.path.isfile(brain), 'brain example file found but is not a regular file'
    # maze file may have space in name; accept alternatives
    assert maze is not None, 'maze example file (maze examples.txt or similar) not found in repository'


# Additional smoke test: attempting to import the student's package if present
def test_importability_of_modules():
    # Ensure Python files can at least be imported without raising SyntaxError
    py_files = glob.glob('*.py') + glob.glob('**/*.py', recursive=True)
    loaded = 0
    for p in py_files:
        try:
            load_module_from_path(p, f'mod_{loaded}')
            loaded += 1
        except SyntaxError:
            assert False, f"SyntaxError in {p}"
        except Exception:
            # ignore runtime exceptions from module-level code; just ensure modules are discoverable
            loaded += 1
    assert loaded > 0, "No Python modules discovered for basic importability check"
