"""Without the files of all the candidate f-graphs (README, "Data"), the tests that read them are skipped."""
import pytest


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    try:
        return (yield)
    except FileNotFoundError as e:
        if "f_graph_" in str(e):
            pytest.skip(f"no {e}: see README, Data")
        raise
