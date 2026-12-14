import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm as llm_module  # noqa: E402


class FakeResponse:
    def __init__(self, pieces):
        self.lines = [
            json.dumps({"message": {"content": p}, "done": False}, ensure_ascii=False)
            for p in pieces
        ] + [json.dumps({"done": True})]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=True):
        yield from self.lines

    def close(self):
        pass


def make_llm(monkeypatch, pieces):
    sent = {}

    def fake_post(url, json=None, **kwargs):
        sent["payload"] = json
        return FakeResponse(pieces)

    monkeypatch.setattr(llm_module.requests, "post", fake_post)
    return llm_module.OllamaLLM(), sent


def test_streams_sentences_and_saves_history(monkeypatch):
    llm, sent = make_llm(monkeypatch, ["你好", "！今天", "要做什麼", "？"])
    out = list(llm.stream_sentences("嗨", voice=True))
    assert out == ["你好！", "今天要做什麼？"]
    assert sent["payload"]["stream"] is True
    assert sent["payload"]["messages"][0]["content"] == llm.prompts[True]
    assert llm.history[-1] == {"role": "assistant", "content": "你好！今天要做什麼？"}


def test_cancel_stops_early(monkeypatch):
    llm, _ = make_llm(monkeypatch, ["第一句。", "第二句。", "第三句。"])
    cancel = threading.Event()
    out = []
    for sentence in llm.stream_sentences("嗨", cancel=cancel):
        out.append(sentence)
        cancel.set()
    assert out == ["第一句。"]


def test_connection_error_is_spoken_not_saved(monkeypatch):
    def fail(*args, **kwargs):
        raise llm_module.requests.exceptions.ConnectionError()

    monkeypatch.setattr(llm_module.requests, "post", fail)
    llm = llm_module.OllamaLLM()
    out = list(llm.stream_sentences("嗨"))
    assert "Ollama" in out[0]
    assert llm.history == []


def test_ollama_error_line(monkeypatch):
    class ErrorResponse(FakeResponse):
        def __init__(self):
            self.lines = [json.dumps({"error": "model not found"})]

    monkeypatch.setattr(llm_module.requests, "post", lambda *a, **k: ErrorResponse())
    out = list(llm_module.OllamaLLM().stream_sentences("嗨"))
    assert "model not found" in out[0]
