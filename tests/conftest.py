"""Integration prerequisites. Missing files are optional; invalid files must fail."""

import pytest

from config import settings


@pytest.fixture(scope="session")
def local_v8():
    if not settings.AC_ICAM_V8_ARTIFACT_PATH.exists():
        pytest.skip("Integration test requires the local V8 weights")


@pytest.fixture(scope="session")
def local_adenoma():
    if not settings.ORAL_ADENOMA_ARTIFACT_PATH.exists():
        pytest.skip("Integration test requires the private adenoma package")
