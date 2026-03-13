"""Shared pytest configuration for flyout tests."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "fast: fast-running deterministic tests")
    config.addinivalue_line("markers", "slow: slower integration-style tests")


def pytest_collection_modifyitems(items):
    for item in items:
        if "slow" not in item.keywords and "fast" not in item.keywords:
            item.add_marker(pytest.mark.fast)


@pytest.fixture
def korea_to_guam():
    return (37.5665, 126.9780, 0.0), (13.4443, 144.7937, 0.0)
