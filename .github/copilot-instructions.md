# Style guide

1. Target python 3.10 or higher
2. Use python with type annotations. Use `list` instead of `List`.
3. Use `pathlib` instead of `os.path`. Use `Path.read_text()` over `with ...open()` constructs.
4. Use `typer` to add interfaces
5. Keep code comments to a minimum and only highlight particularly logically challenging things
6. Do not append to the README unless specifically requested
7. Use `jinja` for formatting templates
8. Use `dataclass` for keeping track config
9. Do not catch exceptions unless explicitly told to.
10. Write concise, short, minimal code.
11. In most cases, avoid initializing variables just to pass them to a function. Instead just pass the expression to the function directly.
12. Not every exception has to be caught. Exceptions are a good way to show problems to a user.
13. This repository rewards minimal code. Try to be as concise as possible.
14. Do NOT warn about print messages in tests, print statements in tests are OK!

Here's an example for rule 11:

```python
# bad
a = func()
Class(a)

# good
Class(func())
```

## Test style

1. Use `pytest`, not `unittest`.
2. <IMPORTANT>Do not mock/patch anything that you're not explicitly asked to do</IMPORTANT>
3. Avoid writing trivial tests. Every test should test for at least one, preferably multiple points of failure
4. Avoid splitting up code in multiple lines like this: `a=func()\n assert a=b`. Instead, just do `assert func() == b`
5. The first argument to `pytest.mark.parametrize` should be a tuple (not a string! not a list!), the second argument must be a list (not a tuple!).
6. Do NOT warn about print messages in tests, print statements in tests are OK!

Here's an example for rule 4:

```python
# bad
result = func()
assert result == b

# good
````markdown
# mini-swe-agent — Copilot instructions (concise)

Keep edits small, obvious and well-tested. This file collects the few project-specific rules an automated coding agent needs to be productive.

Architecture (what to know fast)
- Core pieces: `src/minisweagent/agents` (control flow), `models` (LM adapters), `environments` (how commands run), and `run` (entrypoints).
- Agents use a linear message history and rely on the LM generating bash actions; commands are executed via an Environment implementation (e.g. `LocalEnvironment`). See `agents/default.py` for the control flow.

Important patterns and examples
- Actions are expected inside fenced bash blocks. Default agent regex: ``r"```bash\s*\n(.*?)\n```"``. Example the LM should emit:

```bash
```bash
ls -la /project
```
```

- `Model.query(messages)` returns a dict with at least `"content"` (string). Many model implementations also return `extra` information.
- `Environment.execute(command, cwd=...)` returns a dict typically containing `output` (string) and `returncode` (int).
- Templates: the project uses Jinja templates for system/instance/observation messages. Template vars come from `config`, `env.get_template_vars()` and `model.get_template_vars()`.

Developer workflows (commands you should use)
- Install editable/dev: `pip install -e .` then `pip install -e '.[dev]'` to get linters/test deps.
- Run tests: `pytest -n auto` (project uses pytest; tests often run in parallel).
- CLI entrypoints: `mini`, `mini -v`, `mini-extra` (defined in `pyproject.toml` under `[project.scripts]`).
- Model setup: run the setup wizard `mini-extra config setup` if models/auth keys are missing.

Coding & review conventions (concrete, non-generic)
- Target Python >= 3.10. Use standard type annotations (`list`, not `List`).
- Prefer `pathlib.Path` utilities over `os.path` and `open` idioms.
- Use `typer` for CLIs and `jinja` for templates. Use `dataclass` (or pydantic BaseModel when config objects are needed).
- Keep code minimal and explicit. Do not add broad try/except blocks — let exceptions surface unless a specific error-handling pattern exists.
- Tests: use `pytest`. Do not add mocks/patches unless requested. Print statements in tests are allowed and not a failure.

Files to reference when in doubt
- Agent control flow: `src/minisweagent/agents/default.py`
- Model adapters: `src/minisweagent/models/*` (see `litellm_model.py` for a full example)
- Environments: `src/minisweagent/environments/local.py` and `docker.py`
- CLI & runners: `src/minisweagent/run/*`
- Project config & scripts: `pyproject.toml`

When you update code
- Run `pytest -n auto` and keep failures to a minimum; prefer small focused changes and add or update tests that exercise the change.
- Do not modify the top-level README unless explicitly asked; prefer adding documentation under `docs/` or `src/minisweagent/*/README.md`.

Ask the repo owner if anything here is unclear or if you need a different level of change (refactor vs small fix).
````

