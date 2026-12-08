import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.getenv("RUN_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set RUN_MODEL_TESTS=1 to run Hugging Face model tests")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)
