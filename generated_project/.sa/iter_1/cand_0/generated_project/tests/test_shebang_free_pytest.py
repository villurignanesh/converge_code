def test_pytest_runs():
    # This test exists to ensure the suite is executed via `python -m pytest`
    # (avoids relying on a potentially broken `pytest` shebang in the environment).
    assert True
