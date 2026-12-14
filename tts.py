"""Kokoro（sherpa-onnx int8）離線語音合成與逐句播放。

SpeechPipeline 讓「合成下一句」和「播放這一句」同時進行：
LLM 每吐出一句就丟進來，第一句合成完就開始講，不必等整段回答。
"""
import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice as sd
import soundfile as sf

import config
from text_utils import SpeechCleaner, clean_for_speech

log = logging.getLogger(__name__)

_PLAY_BLOCK_SECONDS = 0.1


class KokoroTTS:
    """使用 sherpa-onnx Kokoro int8 的離線語音合成。"""

    def __init__(
        self,
        model_dir=config.TTS_MODEL_DIR,
        sid=config.TTS_SPEAKER_ID,
        num_threads=config.TTS_NUM_THREADS,
        speed=config.TTS_SPEED,
    ):
        model_dir = Path(model_dir)
        model_path = model_dir / "model.int8.onnx"
        voices_path = model_dir / "voices.bin"
        tokens_path = model_dir / "tokens.txt"
        for path in (model_path, voices_path, tokens_path):
            if not path.exists():
                raise FileNotFoundError(f"找不到 Kokoro 檔案：{path}")

        lexicon = ",".join([
            str(model_dir / "lexicon-us-en.txt"),
            str(model_dir / "lexicon-zh.txt"),
        ])

        log.info("載入 Kokoro TTS（%d 執行緒）……", num_threads)
        kokoro_config = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(model_path),
            voices=str(voices_path),
            tokens=str(tokens_path),
            lexicon=lexicon,
            length_scale=1.0,
        )
        model_config = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=kokoro_config,
            num_threads=num_threads,
            provider="cpu",
        )
        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=model_config,
            max_num_sentences=1,
        )
        if not tts_config.validate():
            raise RuntimeError("Kokoro TTS 設定驗證失敗")

        self.tts = sherpa_onnx.OfflineTts(tts_config)
        self.sid = sid
        self.speed = speed
        self.sample_rate = self.tts.sample_rate
        log.info(
            "Kokoro 已載入：取樣率 %d Hz，聲線數量 %d",
            self.sample_rate, self.tts.num_speakers,
        )

    def synthesize(self, text, speed=None):
        """合成語音，回傳 (float32 音訊, 耗時秒數)。text 應已清理過。"""
        text = text.strip()
        if not text:
            raise ValueError("語音文字不可為空")

        start = time.perf_counter()
        audio = self.tts.generate(text, sid=self.sid, speed=speed or self.speed)
        elapsed = time.perf_counter() - start

        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.size == 0:
            raise RuntimeError("Kokoro 沒有產生音訊")
        return samples, elapsed

    def save(self, text, path, speed=None):
        """合成語音並儲存成 WAV。"""
        samples, elapsed = self.synthesize(clean_for_speech(text), speed)
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), samples, self.sample_rate)
        duration = len(samples) / self.sample_rate
        return {
            "path": str(path),
            "elapsed": elapsed,
            "duration": duration,
            "rtf": elapsed / duration if duration else 0,
        }

    def speak(self, text, cancel=None):
        """朗讀一段文字，播完（或被取消）才返回。"""
        pipeline = SpeechPipeline(self, cancel=cancel)
        pipeline.say(text)
        pipeline.finish()
        return pipeline.wait()


class SpeechPipeline:
    """文字 → 合成執行緒 → 播放執行緒。

    用法：
        pipeline = SpeechPipeline(tts, cancel)
        for sentence in llm.stream_sentences(...):
            pipeline.say(sentence)
        pipeline.finish()
        stats = pipeline.wait()
    """

    def __init__(self, tts, cancel=None, device=config.SPEAKER_DEVICE):
        self.tts = tts
        self.cancel = cancel or threading.Event()
        self.device = device
        self.cleaner = SpeechCleaner()
        self.text_queue = queue.Queue()
        self.audio_queue = queue.Queue(maxsize=3)
        self.started = time.perf_counter()
        self.first_audio_at = None
        self.synth_seconds = 0.0
        self.audio_seconds = 0.0
        self.error = None

        self._synth_thread = threading.Thread(
            target=self._synth_loop, name="tts-synth", daemon=True
        )
        self._play_thread = threading.Thread(
            target=self._play_loop, name="tts-play", daemon=True
        )
        self._synth_thread.start()
        self._play_thread.start()

    def say(self, segment):
        spoken = self.cleaner(segment)
        if spoken:
            self.text_queue.put(spoken)

    def finish(self):
        self.text_queue.put(None)

    def stop(self):
        self.cancel.set()
        self.text_queue.put(None)

    def wait(self, timeout=None):
        self._synth_thread.join(timeout)
        self._play_thread.join(timeout)
        if self.error is not None:
            raise self.error
        return {
            "first_audio": (
                self.first_audio_at - self.started
                if self.first_audio_at is not None else None
            ),
            "elapsed": self.synth_seconds,
            "duration": self.audio_seconds,
            "rtf": (
                self.synth_seconds / self.audio_seconds
                if self.audio_seconds else 0
            ),
        }

    def _put_audio(self, item):
        while not self.cancel.is_set():
            try:
                self.audio_queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _synth_loop(self):
        try:
            while not self.cancel.is_set():
                try:
                    text = self.text_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if text is None:
                    break
                samples, elapsed = self.tts.synthesize(text)
                self.synth_seconds += elapsed
                self._put_audio(samples)
        except Exception as exc:  # 交給 wait() 拋出
            log.exception("語音合成失敗")
            self.error = exc
            self.cancel.set()
        finally:
            # 播放執行緒看到 None 就結束。
            try:
                self.audio_queue.put_nowait(None)
            except queue.Full:
                pass

    def _play_loop(self):
        block = int(self.tts.sample_rate * _PLAY_BLOCK_SECONDS)
        stream = None
        try:
            while not self.cancel.is_set():
                try:
                    samples = self.audio_queue.get(timeout=0.1)
                except queue.Empty:
                    if not self._synth_thread.is_alive() and self.audio_queue.empty():
                        break
                    continue
                if samples is None:
                    break

                if stream is None:
                    # 整段回答共用一個輸出串流，句與句之間不會有爆音或空檔。
                    stream = sd.OutputStream(
                        samplerate=self.tts.sample_rate,
                        channels=1,
                        dtype="float32",
                        device=self.device,
                    )
                    stream.start()
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()

                self.audio_seconds += len(samples) / self.tts.sample_rate
                for start in range(0, len(samples), block):
                    if self.cancel.is_set():
                        break
                    stream.write(samples[start:start + block])
        except Exception as exc:
            log.exception("語音播放失敗")
            self.error = self.error or exc
            self.cancel.set()
        finally:
            if stream is not None:
                if self.cancel.is_set():
                    stream.abort()
                else:
                    stream.stop()  # 等緩衝播完
                stream.close()


if __name__ == "__main__":
    config.setup_logging()
    tts = KokoroTTS()
    result = tts.save(
        "你好，我是你的樹莓派離線語音助手。",
        config.BASE_DIR / "kokoro_test.wav",
    )
    print(f"音訊：{result['path']}")
    print(f"合成耗時：{result['elapsed']:.2f} 秒")
    print(f"音訊長度：{result['duration']:.2f} 秒")
    print(f"RTF：{result['rtf']:.2f}")
