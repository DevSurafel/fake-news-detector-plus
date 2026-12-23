import asyncio

import httpx

from fake_news.bot.telegram_bot import check_statement
from fake_news.bot.telegram_bot import format_prediction
from fake_news.bot.telegram_bot import validate_statement


def test_validate_statement():
    assert validate_statement(None) is not None
    assert validate_statement("   ") is not None
    assert validate_statement("short") is not None
    assert validate_statement("x" * 3000) is not None
    assert validate_statement("The unemployment rate fell last year.") is None


def test_format_prediction_real_and_fake():
    real = format_prediction({"label": 1, "probs": [0.1, 0.9], "verdict": "real", "confidence": 0.9})
    assert "Likely REAL" in real and "90%" in real and "high confidence" in real
    # Older API responses without verdict/confidence are still supported
    fake = format_prediction({"label": 0, "probs": [0.55, 0.45]})
    assert "Likely FAKE" in fake and "low confidence" in fake


def _run(handler, text="The unemployment rate fell last year."):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await check_statement(client, "http://api.test/", text)
    return asyncio.run(go())


def test_check_statement_success():
    def handler(request):
        assert request.url.path == "/api/predict-fakeness"
        return httpx.Response(200, json={"label": 0, "probs": [0.7, 0.3], "verdict": "fake", "confidence": 0.7})
    assert "Likely FAKE" in _run(handler)


def test_check_statement_errors():
    assert "not loaded" in _run(lambda r: httpx.Response(503))
    assert "went wrong" in _run(lambda r: httpx.Response(500))
    
    def unreachable(request):
        raise httpx.ConnectError("boom")
    assert "unreachable" in _run(unreachable)
    assert "too short" in _run(unreachable, text="hi there")
