"""Without the files of all the candidate f-graphs (README, "Data"), the tests that read them are skipped."""
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = [os.environ["N4_FGRAPHS"]] if "N4_FGRAPHS" in os.environ else ["data/f_graphs", ROOT / "data" / "f_graphs"]
CANDIDATES = {os.path.abspath(Path(d) / f"f_graph_{L}.parquet") for d in DATA for L in range(1, 14)}


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    try:
        return (yield)
    except FileNotFoundError as e:
        named = [str(e.filename or ""), str(e), *re.findall(r"'([^']*)'", str(e))]       # pyarrow only names it in the message
        if any(x and os.path.abspath(x) in CANDIDATES for x in named):
            pytest.skip(f"no {e}: see README, Data")
        raise
