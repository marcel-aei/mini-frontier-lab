import pytest

from lab.clients.base import Usage
from lab.core.cost import PRICES, cost_per_million_requests, cost_usd, price_for


def test_cost_formula_by_hand():
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd(u, "claude-opus-5-5") == pytest.approx(4.00 + 20.00)


def test_cache_tokens_are_cheaper_than_input():
    for model, p in PRICES.items():
        if p.input > 0:
            assert p.cache_read < p.input, model
            assert p.cache_write >= p.input, model


def test_cache_read_saves_money():
    cold = Usage(input_tokens=10_000, output_tokens=100)
    warm = Usage(input_tokens=500, cache_read_tokens=9_500, output_tokens=100)
    assert cost_usd(warm, "claude-sonnet-5-5") < cost_usd(cold, "claude-sonnet-5-5")


def test_unknown_model_fails_loudly():
    with pytest.raises(KeyError, match="Kein Preis"):
        price_for("gpt-2")


def test_cost_per_million_requests():
    # 1000 rein, 100 raus bei Haiku: (1000*0.10 + 100*0.50)/1e6 pro Anfrage
    assert cost_per_million_requests("claude-haiku-5-5", 1000, 100) == pytest.approx(150.0)
