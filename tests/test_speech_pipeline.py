import os
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sherpa_onnx = pytest.importorskip("sherpa_onnx")
try:
    import sounddevice  # noqa: F401
except OSError:
    # 沒有 PortAudio 的環境（例如 CI）：播放會被下面的 FakeStream 取代。
    import types

    sys.modules["sounddevice"] = types.SimpleNamespace(OutputStream=None)
import tts as tts_module  # noqa: E402


class FakeTTS:
    sample_rate = 1000

    def __init__(self, delay=0.0):
        self.spoken = []
        self.delay = delay

    def synthesize(self, text):
        time.sleep(self.delay)
        self.spoken.append(text)
        return np.zeros(500, dtype=np.float32), self.delay


class FakeStream:
    instances = []

    def __init__(self, **kwargs):
        self.written = 0
        self.aborted = False
        FakeStream.instances.append(self)

    def start(self):
        pass

    def write(self, samples):
        self.written += len(samples)
        time.sleep(len(samples) / 1000 / 10)

    def stop(self):
        pass

    def abort(self):
        self.aborted = True

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_output(monkeypatch):
    FakeStream.instances.clear()
    monkeypatch.setattr(tts_module.sd, "OutputStream", FakeStream)


def test_plays_cleaned_sentences_in_order_with_one_stream():
    fake = FakeTTS()
    pipeline = tts_module.SpeechPipeline(fake)
    for s in ["**你好**。", "\n", "```\n", "code\n", "```\n", "再見。"]:
        pipeline.say(s)
    pipeline.finish()
    stats = pipeline.wait(timeout=5)
    assert fake.spoken == ["你好。", "程式碼請看畫面", "再見。"]
    assert len(FakeStream.instances) == 1
    assert FakeStream.instances[0].written == 1500
    assert stats["first_audio"] is not None


def test_stop_ends_quickly():
    fake = FakeTTS(delay=0.05)
    cancel = threading.Event()
    pipeline = tts_module.SpeechPipeline(fake, cancel=cancel)
    for i in range(20):
        pipeline.say(f"第{i}句。")
    time.sleep(0.1)
    started = time.monotonic()
    pipeline.stop()
    pipeline.wait(timeout=2)
    assert time.monotonic() - started < 1
    assert len(fake.spoken) < 20
