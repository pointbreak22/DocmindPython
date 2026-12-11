import json

import httpx
import pytest

from docmind.llm.base import LLMError, complete
from docmind.llm.fake import extract_answer
from docmind.llm.openai_compat import OpenAICompatLLM

PROMPT = """<sources>
<source id="1" title="CV">
# Experience
Built REST APIs in ASP.NET Core. Databases: PostgreSQL, MS SQL and Redis caching.
</source>
<source id="2" title="CV" page="2">
Wrote integration tests against real PostgreSQL with Testcontainers. Likes hiking.
</source>
</sources>

Question: Which databases did he use besides PostgreSQL?"""


def test_extractive_answer_combines_sources():
    answer = extract_answer(PROMPT)
    assert answer.startswith("- ")
    assert "Databases: PostgreSQL, MS SQL and Redis caching. [1]" in answer
    assert "[2]" in answer
    assert "hiking" not in answer


def test_extractive_answer_cross_language_falls_back_to_best_sources():
    prompt = PROMPT.replace("Which databases did he use besides PostgreSQL?", "Какой у него опыт?")
    answer = extract_answer(prompt)
    assert "[1]" in answer and "[2]" in answer


def test_extractive_answer_without_sources():
    assert "could not find" in extract_answer("<sources>\n(no sources found)\n</sources>\n\nQuestion: x")


async def test_openrouter_streams_sse(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        events = [
            ": OPENROUTER PROCESSING",
            'data: {"choices":[{"delta":{"content":"Postgre"}}]}',
            'data: {"choices":[{"delta":{"content":"SQL [1]"}}]}',
            "data: [DONE]",
        ]
        return httpx.Response(200, text="\n\n".join(events))

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    llm = OpenAICompatLLM("openrouter/auto", "sk-or-test")
    text = await complete(llm, "sys", [{"role": "user", "content": "q"}])
    assert text == "PostgreSQL [1]"
    assert seen["auth"] == "Bearer sk-or-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert llm.name == "openrouter:openrouter/auto"


async def test_openrouter_reports_errors(monkeypatch):
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real_client(
            transport=httpx.MockTransport(lambda r: httpx.Response(401, text="bad key")), **kw
        ),
    )
    with pytest.raises(LLMError, match="401"):
        await complete(OpenAICompatLLM("m", "k"), "s", [{"role": "user", "content": "q"}])


def test_openrouter_requires_key():
    with pytest.raises(LLMError):
        OpenAICompatLLM("m", "")
