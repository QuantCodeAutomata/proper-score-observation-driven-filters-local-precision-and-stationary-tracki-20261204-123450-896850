"""Shared fixtures; the market_data marker covers tests that download a reduced market slice."""

import os

import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: test on a reduced slice of real market data (needs API keys)")


@pytest.fixture(scope="session")
def spx_slice(request):
    """Two years of S&P 500 OHLC loaded once through data/data_loader.py and cached between runs."""
    if not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY is not set")
    import pandas as pd

    from data.data_loader import load_market_ohlc

    path = request.config.cache.mkdir("market") / "spx_2015_2016.pkl"
    if path.exists():
        return pd.read_pickle(path)
    frame = load_market_ohlc("^GSPC", "2015-01-01", "2016-12-31")
    frame.to_pickle(path)
    return frame
