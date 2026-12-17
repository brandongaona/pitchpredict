from src.config import load_config


def test_market_odds_are_benchmark_only_by_default():
    """Odds must not become core-model features unless deliberately enabled."""
    assert load_config()["features"]["use_market_odds"] is False
