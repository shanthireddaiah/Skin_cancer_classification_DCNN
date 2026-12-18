"""Real Chroma/LangGraph workflow with stubbed external Gemini; no paid request."""
import json
from types import SimpleNamespace
import pytest
pytest.importorskip("chromadb")
pytest.importorskip("langgraph")
pytest.importorskip("langchain_text_splitters")
genai=pytest.importorskip("google.genai")
from backend.app import assistant
from backend.app.config import settings
def test_assistant_graph_without_external_api(monkeypatch,tmp_path):
    class FakeModels:
        def embed_content(self,model,contents,config=None):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.,0.,0.]) for _ in contents])
        def generate_content(self,model,contents,config=None):
            sources=json.loads(contents)["sources"]
            first=next(iter(sources))
            return SimpleNamespace(text=json.dumps({"answer":f"Technical test response [{first}]","citations":[first]}))
    monkeypatch.setattr(genai,"Client",lambda **kwargs:SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(settings,"runtime",tmp_path)
    monkeypatch.setattr(settings,"gemini_api_key","synthetic-test-key")
    response=assistant.ask_topic("comparison")
    assert "Technical test response" in response["answer"]
    assert response["sources"],response
    chat=assistant.ask_chat("Follow up on accuracy?",history=[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}])
    assert "Technical test response" in chat["answer"]
    assert chat["sources"],chat


def test_assistant_fallback_on_quota_and_timeout(monkeypatch, tmp_path):
    calls=[]
    class FakeModels:
        def embed_content(self, model, contents, config=None):
            if len(contents) == 1:
                raise TimeoutError("Read operation timed out")
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0]) for _ in contents])

        def generate_content(self, model, contents, config=None):
            calls.append(model)
            if model == settings.gemini_model:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded per day")
            sources = json.loads(contents)["sources"]
            first = next(iter(sources))
            return SimpleNamespace(text=json.dumps({"answer": f"Fallback OK [{first}]", "citations": [first]}))

    monkeypatch.setattr(genai, "Client", lambda **kwargs: SimpleNamespace(models=FakeModels()))
    monkeypatch.setattr(settings, "runtime", tmp_path)
    monkeypatch.setattr(settings, "gemini_api_key", "synthetic-test-key")
    assistant._cache["cooldown_until"].clear()
    res = assistant.ask_chat("Explain Grad-CAM architecture")
    assert "Fallback OK" in res["answer"]
    assert len(calls) >= 2 and calls[0] == settings.gemini_model and calls[1] != settings.gemini_model
