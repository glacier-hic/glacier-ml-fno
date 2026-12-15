"""The release metadata agree: glacierfno.__version__, python/pyproject.toml, CITATION.cff."""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _pyproject_version():
    text = (REPO / "python" / "pyproject.toml").read_text()
    return re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)


def test_installed_version_matches_pyproject():
    import glacierfno
    if glacierfno.__version__ == "unknown":
        pytest.skip("glacierfno is not installed (pip install -e python)")
    assert glacierfno.__version__ == _pyproject_version()


def test_citation_matches_pyproject():
    text = (REPO / "CITATION.cff").read_text()
    assert re.search(r"^version:\s*(\S+)", text, re.M).group(1) == _pyproject_version()
