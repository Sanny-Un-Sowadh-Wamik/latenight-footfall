import importlib
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not Path("results/results.json").exists(), reason="run make report")


def test_readme_table_matches_results():
    render = importlib.import_module("latenight.render")
    readme = Path("README.md").read_text()
    block = readme[readme.index(render.START) + len(render.START) : readme.index(render.END)]
    assert block == render.summary_block()
