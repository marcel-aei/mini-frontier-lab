import numpy as np

from lab.clients import constrained as C
from lab.clients.structured import parse_json, response_format, validate

SCHEMA = C.SCHEMA


def test_validate_accepts_and_rejects():
    assert validate({"sentiment": "pos", "score": 7}, SCHEMA) == []
    assert validate({"sentiment": "meh", "score": 7}, SCHEMA)
    assert validate({"sentiment": "pos"}, SCHEMA)
    assert validate({"sentiment": "pos", "score": 7, "x": 1}, SCHEMA)
    assert validate({"sentiment": "pos", "score": True}, SCHEMA)  # bool is not an integer


def test_parse_json_strips_fences():
    value, errors = parse_json('```json\n{"sentiment": "neg", "score": 2}\n```', SCHEMA)
    assert errors == [] and value["score"] == 2


def test_parse_json_reports_garbage():
    value, errors = parse_json("Sure, here is the JSON:", SCHEMA)
    assert value is None and "not valid JSON" in errors[0]


def test_constrained_decoding_is_always_valid():
    lm, rng = C.ToyLM(seed=0), np.random.default_rng(0)
    samples = [C.generate(lm, rng, constrained=True, temperature=1.5) for _ in range(200)]
    assert all(C.is_valid(s) for s in samples)


def test_unconstrained_is_often_invalid():
    lm, rng = C.ToyLM(seed=0), np.random.default_rng(0)
    samples = [C.generate(lm, rng, constrained=False) for _ in range(200)]
    rate = np.mean([C.is_valid(s) for s in samples])
    assert rate < 0.5


def test_response_format_per_provider():
    assert "output_config" in response_format("anthropic", "x", SCHEMA)
    assert response_format("openai", "x", SCHEMA)["text"]["format"]["strict"] is True
    assert "responseJsonSchema" in response_format("gemini", "x", SCHEMA)["generationConfig"]
