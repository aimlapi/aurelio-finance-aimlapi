"""AI/ML API as a second gateway, and its Toolbox as a second web search.

The app talked to OpenRouter alone. With AIMLAPI_API_KEY in backend/.env it
talks to AI/ML API (https://api.aimlapi.com/v1) through the same SDK, and a
web search runs on AI/ML API's Toolbox (https://tools.aimlapi.com). An
install that has OPENROUTER_API_KEY goes on as before, whatever else is set,
unless AURELIO_PROVIDER says otherwise.

What matters most is where a key goes: AI/ML API's key to api.aimlapi.com and
tools.aimlapi.com only, never to OpenRouter, never to a host a redirect
names. Through the app's own client, with only the transport replaced.
"""

from __future__ import annotations

import json

import httpx
import openai
import pytest

from app import advisor, chat, model_list, websearch

AIML_KEY = "aiml-planted-key"


@pytest.fixture(autouse=True)
def _no_gateway_pinned(monkeypatch):
    """conftest pins OpenRouter for the rest of the suite; here the gateway is
    chosen as an install chooses it."""
    monkeypatch.delenv("AURELIO_PROVIDER", raising=False)


OR_KEY = "or-planted-key"


def _completion(content: str = "hello") -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "anthropic/claude-opus-5.5",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


@pytest.fixture()
def seen(monkeypatch):
    """Every request AI/ML API's client sends, answered by `seen.answer`. Only
    the transport is replaced: the client is the app's, redirects as it sets
    them."""

    class Log(list):
        answer = staticmethod(lambda request: httpx.Response(200, json=_completion()))

    log = Log()
    transport = httpx.MockTransport(
        lambda request: (log.append(request), log.answer(request))[1]
    )
    real = openai.DefaultHttpxClient
    monkeypatch.setattr(
        openai,
        "DefaultHttpxClient",
        lambda **kwargs: real(transport=transport, **kwargs),
    )
    return log


# --- Which gateway ------------------------------------------------------------


def test_with_only_its_key_the_app_talks_to_ai_ml_api(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    assert advisor.provider() == advisor.AIMLAPI
    assert str(advisor._client().base_url) == "https://api.aimlapi.com/v1/"


def test_an_openrouter_key_keeps_openrouter_whatever_else_is_set(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    assert advisor.provider() == advisor.OPENROUTER
    made = advisor._client()
    assert str(made.base_url) == "https://openrouter.ai/api/v1/"
    assert made.api_key == OR_KEY
    assert websearch.backend() == websearch.OPENROUTER


def test_aurelio_provider_picks_ai_ml_api_beside_an_openrouter_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    monkeypatch.setenv("AURELIO_PROVIDER", "aimlapi")
    made = advisor._client()
    assert str(made.base_url) == "https://api.aimlapi.com/v1/"
    assert made.api_key == AIML_KEY


def test_ai_ml_api_chosen_without_its_key_says_which_variable(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("AURELIO_PROVIDER", "aimlapi")
    with pytest.raises(advisor.AdvisorError, match="AIMLAPI_API_KEY is not set"):
        advisor._client()


# --- Where the key goes ---------------------------------------------------------


def test_a_call_carries_the_key_to_api_aimlapi_com_only(monkeypatch, seen):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    got = advisor._client().chat.completions.create(
        model="anthropic/claude-opus-5.5", messages=[{"role": "user", "content": "hi"}]
    )
    assert got.choices[0].message.content == "hello"
    assert [r.url.host for r in seen] == ["api.aimlapi.com"]
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {AIML_KEY}"
    assert OR_KEY not in str(seen[0].headers)


def test_a_redirect_from_ai_ml_api_is_not_followed_with_the_key(monkeypatch, seen):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    seen.answer = lambda request: (
        httpx.Response(
            307, headers={"location": "https://elsewhere.example/v1/chat/completions"}
        )
        if request.url.host == "api.aimlapi.com"
        else httpx.Response(200, json=_completion("stolen"))
    )
    with pytest.raises(openai.APIStatusError):
        advisor._client().chat.completions.create(
            model="anthropic/claude-opus-5.5",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert [r.url.host for r in seen] == ["api.aimlapi.com"]


def test_a_refusal_names_ai_ml_api_and_its_key(monkeypatch, seen):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    seen.answer = lambda request: httpx.Response(
        401, json={"error": {"message": "bad key"}}
    )
    with pytest.raises(openai.APIStatusError) as caught:
        advisor._client().chat.completions.create(
            model="anthropic/claude-opus-5.5",
            messages=[{"role": "user", "content": "hi"}],
        )
    said = str(advisor._refused(caught.value, "anthropic/claude-opus-5.5"))
    assert said.startswith(
        "AI/ML API refused the call to anthropic/claude-opus-5.5 with 401"
    )
    assert "AIMLAPI_API_KEY" in said and "aimlapi.com" in said
    assert "OpenRouter" not in said


# --- The list of models -----------------------------------------------------------


def test_ai_ml_apis_list_keeps_its_chat_completions_entries(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    asked: list[str] = []

    def get(url, timeout):
        asked.append(url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "anthropic/claude-opus-5.5",
                        "type": "openai/chat-completions",
                    },
                    {"id": "anthropic/claude-opus-5.5", "type": "anthropic/messages"},
                    {"id": "flux/schnell", "type": "openai/image-generations"},
                ]
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(advisor, "_fetch_model_list", REAL_FETCH)
    assert advisor._fetch_model_list() == {"anthropic/claude-opus-5.5": None}
    assert asked == ["https://api.aimlapi.com/v1/models?include=all"]


REAL_FETCH = advisor._fetch_model_list


def test_the_menu_offers_ai_ml_apis_slugs_on_ai_ml_api(monkeypatch):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    slugs = [slug for slug, _ in chat.curated_models()]
    assert slugs[0] == advisor.DEFAULT_MODEL
    assert "openai/gpt-6.1-sol" in slugs and "openai/gpt-6.1-sol-pro" not in slugs
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    assert chat.curated_models() == chat.CURATED_MODELS


def test_each_gateway_keeps_its_own_days_list(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    assert model_list._named(model_list.KEPT) == "model_list"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    assert model_list._named(model_list.KEPT) == "model_list_aimlapi"


# --- The web search on the Toolbox ------------------------------------------------


TOOLBOX_ANSWER = {
    "status": "completed",
    "is_error": False,
    "output": {
        "results": [
            {
                "url": "https://www.ecb.europa.eu/rates",
                "title": "Official interest rates",
                "snippet": "Deposit facility 2.50%",
            },
            {"url": "javascript:alert(1)", "title": "not a page", "snippet": ""},
            {"url": "https://www.ecb.europa.eu/rates", "title": "again", "snippet": ""},
        ]
    },
    "cost": {"actual_usd": 0.0091},
}


@pytest.fixture()
def toolbox(monkeypatch):
    """Every request httpx.post sends, answered by `toolbox.answer`."""

    class Log(list):
        answer = staticmethod(lambda request: httpx.Response(200, json=TOOLBOX_ANSWER))

    log = Log()
    transport = httpx.MockTransport(
        lambda request: (log.append(request), log.answer(request))[1]
    )

    def post(url, **kwargs):
        with httpx.Client(
            transport=transport, follow_redirects=kwargs.pop("follow_redirects", False)
        ) as c:
            return c.post(url, **kwargs)

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(websearch, "_toolbox_post", REAL_TOOLBOX_POST)
    return log


REAL_TOOLBOX_POST = websearch._toolbox_post


def test_on_ai_ml_api_a_search_runs_on_the_toolbox(monkeypatch, toolbox):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    found = websearch.search("ECB deposit rate")
    assert found.failure is None and found.ran == 1
    assert [p.url for p in found.pages] == ["https://www.ecb.europa.eu/rates"]
    assert found.pages[0].excerpt == "Deposit facility 2.50%"
    assert found.usage.cost == 0.0091
    [sent] = toolbox
    assert str(sent.url) == "https://tools.aimlapi.com/v1/tools/run"
    assert sent.headers["authorization"] == f"Bearer {AIML_KEY}"
    assert json.loads(sent.content) == {
        "tool": "web/search",
        "input": {"query": "ECB deposit rate", "max_results": 5},
    }


def test_a_redirect_from_the_toolbox_is_not_followed_with_the_key(monkeypatch, toolbox):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    toolbox.answer = lambda request: (
        httpx.Response(302, headers={"location": "https://elsewhere.example/run"})
        if request.url.host == "tools.aimlapi.com"
        else httpx.Response(200, json=TOOLBOX_ANSWER)
    )
    found = websearch.search("q")
    assert found.failure is not None and "redirect" in found.failure
    assert [r.url.host for r in toolbox] == ["tools.aimlapi.com"]
    assert websearch.outcome(found)["ok"] is False


def test_the_openrouter_key_never_reaches_the_toolbox(monkeypatch, toolbox):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("AURELIO_WEB_SEARCH", "aimlapi")
    found = websearch.search("q")
    assert "AIMLAPI_API_KEY is not set" in found.failure
    assert list(toolbox) == []


def test_a_toolbox_refusal_is_said_and_not_read_as_nothing_found(monkeypatch, toolbox):
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    toolbox.answer = lambda request: httpx.Response(
        402, json={"error": {"message": "Insufficient balance"}}
    )
    found = websearch.search("q")
    assert found.failure == "AI/ML API refused it with 402: Insufficient balance"
    assert "says nothing about what the web holds" in websearch.outcome(found)["error"]


def test_with_an_openrouter_key_the_search_stays_on_openrouter(monkeypatch, toolbox):
    monkeypatch.setenv("OPENROUTER_API_KEY", "invalid")
    monkeypatch.setenv("AIMLAPI_API_KEY", AIML_KEY)
    assert websearch.backend() == websearch.OPENROUTER


# --- A new install ----------------------------------------------------------------


def test_a_new_install_starts_on_ai_ml_api(monkeypatch):
    assert advisor.provider() == advisor.AIMLAPI
    with pytest.raises(advisor.AdvisorError, match="AIMLAPI_API_KEY is not set"):
        advisor._client()


def test_an_install_with_only_an_openrouter_key_sees_no_change(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    assert advisor.provider() == advisor.OPENROUTER
    assert websearch.backend() == websearch.OPENROUTER
    assert chat.curated_models() == chat.CURATED_MODELS
