import os
import queue
import re
import tempfile
import subprocess
import threading
import time
import sys
from pathlib import Path

import sherpa_onnx
import soundfile as sf


BASE = (
    Path(__file__).resolve().parent
    / "models/tts/kokoro-int8-multi-lang-v1_1"
)

MODEL_PATH = BASE / "model.int8.onnx"
VOICES_PATH = BASE / "voices.bin"
TOKENS_PATH = BASE / "tokens.txt"

LEXICON = ",".join([
    str(BASE / "lexicon-us-en.txt"),
    str(BASE / "lexicon-zh.txt"),
])

NUM_THREADS = int(os.getenv("TTS_NUM_THREADS", "4"))
PLAYBACK_TIMEOUT_PADDING_SECONDS = 10.0
MAX_PLAYBACK_TIMEOUT_SECONDS = 120.0
PLAYBACK_QUEUE_CAPACITY = 1
_PLAYBACK_END = object()
MIN_STREAM_SENTENCE_CHARS = 12


class KokoroTTS:
    """使用 sherpa-onnx Kokoro int8 的離線語音合成。"""

    def __init__(self, sid=0):
        for path in (MODEL_PATH, VOICES_PATH, TOKENS_PATH):
            if not path.exists():
                raise FileNotFoundError(f"找不到 Kokoro 檔案：{path}")

        print(f"載入 Kokoro TTS（{NUM_THREADS} 執行緒）……", flush=True)

        kokoro_config = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(MODEL_PATH),
            voices=str(VOICES_PATH),
            tokens=str(TOKENS_PATH),
            lexicon=LEXICON,
            length_scale=1.0,
        )

        model_config = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=kokoro_config,
            num_threads=NUM_THREADS,
            provider="cpu",
        )

        config = sherpa_onnx.OfflineTtsConfig(
            model=model_config,
            max_num_sentences=1,
        )

        if not config.validate():
            raise RuntimeError("Kokoro TTS 設定驗證失敗")

        self.tts = sherpa_onnx.OfflineTts(config)
        self.sid = sid

        print(
            f"Kokoro 已載入：取樣率 {self.tts.sample_rate} Hz，"
            f"聲線數量 {self.tts.num_speakers}",
            flush=True,
        )

    def synthesize(self, text, speed=1.0):
        """合成語音並回傳音訊物件及耗時。"""
        text = text.strip()
        text = text.replace("「", "，").replace("」", "，")
        text = text.replace("『", "，").replace("』", "，")
        if not text:
            raise ValueError("語音文字不可為空")

        start = time.perf_counter()
        audio = self.tts.generate(
            text,
            sid=self.sid,
            speed=speed,
        )
        elapsed = time.perf_counter() - start

        if len(audio.samples) == 0:
            raise RuntimeError("Kokoro 沒有產生音訊")

        return audio, elapsed

    def save(self, text, path, speed=1.0):
        """合成語音並儲存成 WAV。"""
        audio, elapsed = self.synthesize(text, speed)
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)

        sf.write(str(path), audio.samples, audio.sample_rate)

        duration = len(audio.samples) / audio.sample_rate
        return {
            "path": str(path),
            "elapsed": elapsed,
            "duration": duration,
            "rtf": elapsed / duration if duration else 0,
        }

    def speak(self, text, speed=1.0, should_cancel=None):
        """按句合成並播放，第一句就緒後即開始播放。"""
        return self.speak_stream(
            self._sentence_chunks(text),
            speed=speed,
            should_cancel=should_cancel,
        )

    @staticmethod
    def _sentence_chunks(text):
        text = str(text).strip()
        if not text:
            raise ValueError("語音文字不可為空")
        return [
            part.strip()
            for part in re.split(r"(?<=[。！？!?；;\n])", text)
            if part.strip()
        ]

    @staticmethod
    def _split_natural_sentences(text):
        """保留原文並在中文標點、段落處切句，避免小數與縮寫誤切。"""
        text = str(text).strip()
        if not text:
            return []

        protected = re.sub(
            r"\b\d+\.\d+\b",
            lambda match: match.group(0).replace(".", "\x00"),
            text,
        )
        protected = re.sub(
            r"\b(?:[A-Za-z]\.){1,3}[A-Za-z]?\b",
            lambda match: match.group(0).replace(".", "\x00"),
            protected,
        )

        chunks = []
        start = 0
        quote_depth = 0
        bracket_depth = 0
        for index, char in enumerate(protected):
            if char in "「『\"'（《[(":
                quote_depth += 1
            elif char in "」』\"'）》])":
                quote_depth = max(0, quote_depth - 1)

            if char in "（《[":
                bracket_depth += 1
            elif char in "）》]":
                bracket_depth = max(0, bracket_depth - 1)

            if quote_depth or bracket_depth:
                continue
            if char in "。！？!?；;\n":
                end = index + 1
                chunk = protected[start:end].strip().replace("\x00", ".")
                if chunk:
                    chunks.append(chunk)
                start = end

        tail = protected[start:].strip().replace("\x00", ".")
        if tail:
            chunks.append(tail)
        chunks = KokoroTTS._merge_short_chunks(chunks)
        if "".join(chunks) != text:
            return KokoroTTS._merge_short_chunks([
                part.strip()
                for part in re.split(r"(?<=[。！？!?；;\n])", text)
                if part.strip()
            ])
        return chunks

    @staticmethod
    def _merge_short_chunks(chunks):
        merged = []
        for chunk in chunks:
            if merged and len(merged[-1]) < MIN_STREAM_SENTENCE_CHARS:
                merged[-1] += chunk
            else:
                merged.append(chunk)
        return merged

    def speak_stream(self, text_chunks, speed=1.0, should_cancel=None):
        """合成後以有界佇列播放，合成下一句時可同時播放前一句。"""
        started = time.perf_counter()
        playback_queue = queue.Queue(maxsize=PLAYBACK_QUEUE_CAPACITY)
        playback_errors = []
        playback_started = threading.Event()
        playback_started_at = []
        abort_playback = threading.Event()
        metrics = {"duration": 0.0, "elapsed": 0.0}

        def playback_worker():
            while True:
                try:
                    item = playback_queue.get(timeout=0.1)
                except queue.Empty:
                    if should_cancel is not None and should_cancel():
                        return
                    if abort_playback.is_set():
                        return
                    continue

                if item is _PLAYBACK_END:
                    return

                wav_path, duration = item
                try:
                    self._play_wav(
                        wav_path,
                        duration,
                        should_cancel,
                        playback_started,
                        playback_started_at,
                    )
                except Exception as exc:
                    playback_errors.append(exc)
                    abort_playback.set()
                    return
                finally:
                    wav_path.unlink(missing_ok=True)

        player = threading.Thread(
            target=playback_worker,
            name="kokoro-playback",
        )
        player.start()

        first_segment = True
        try:
            for text in text_chunks:
                if should_cancel is not None and should_cancel():
                    raise InterruptedError("語音播放已取消")
                if abort_playback.is_set():
                    raise playback_errors[0]

                if first_segment:
                    started = time.perf_counter()
                audio, elapsed = self.synthesize(text, speed)
                if first_segment:
                    first_segment = False

                duration = len(audio.samples) / audio.sample_rate
                metrics["duration"] += duration
                metrics["elapsed"] += elapsed

                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    prefix="assistant_",
                    delete=False,
                ) as file:
                    wav_path = Path(file.name)

                try:
                    sf.write(
                        str(wav_path),
                        audio.samples,
                        audio.sample_rate,
                    )
                    while True:
                        if should_cancel is not None and should_cancel():
                            raise InterruptedError("語音播放已取消")
                        if abort_playback.is_set():
                            raise playback_errors[0]
                        try:
                            playback_queue.put(
                                (wav_path, duration),
                                timeout=0.1,
                            )
                            wav_path = None
                            break
                        except queue.Full:
                            if not player.is_alive():
                                raise RuntimeError("語音播放工作已停止")
                finally:
                    if wav_path is not None:
                        wav_path.unlink(missing_ok=True)
        finally:
            while player.is_alive():
                try:
                    playback_queue.put(_PLAYBACK_END, timeout=0.1)
                    break
                except queue.Full:
                    if should_cancel is not None and should_cancel():
                        abort_playback.set()
            player.join()
            while True:
                try:
                    item = playback_queue.get_nowait()
                except queue.Empty:
                    break
                if item is not _PLAYBACK_END:
                    item[0].unlink(missing_ok=True)

        if playback_errors:
            raise playback_errors[0]
        if first_segment:
            raise ValueError("語音文字不可為空")

        return {
            "elapsed": metrics["elapsed"],
            "duration": metrics["duration"],
            "rtf": (
                metrics["elapsed"] / metrics["duration"]
                if metrics["duration"]
                else 0
            ),
            "first_audio_elapsed": (
                playback_started_at[0] - started
                if playback_started_at
                else None
            ),
        }

    @staticmethod
    def _play_wav(
        wav_path,
        duration,
        should_cancel,
        playback_started,
        playback_started_at,
    ):
        backend = KokoroTTS.get_playback_backend()
        process = None
        if backend == "winsound":
            try:
                import winsound
            except ImportError as exc:
                raise RuntimeError(
                    "語音播放失敗（backend=winsound）："
                    "目前 Python 環境沒有 winsound Windows 音訊模組"
                ) from exc
        else:
            command = KokoroTTS.get_playback_command(backend, wav_path)
            try:
                process = subprocess.Popen(command)
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"語音播放失敗（backend={backend}，command={command}）："
                    f"找不到可執行檔；請安裝或設定 TTS_PLAYBACK_BACKEND"
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    f"語音播放失敗（backend={backend}，command={command}）：{exc}"
                ) from exc

        if not playback_started.is_set():
            playback_started_at.append(time.perf_counter())
        playback_started.set()
        timeout = min(
            duration + PLAYBACK_TIMEOUT_PADDING_SECONDS,
            MAX_PLAYBACK_TIMEOUT_SECONDS,
        )
        deadline = time.monotonic() + timeout

        try:
            if backend == "winsound":
                winsound.PlaySound(
                    str(wav_path),
                    winsound.SND_FILENAME
                    | winsound.SND_ASYNC
                    | winsound.SND_NODEFAULT,
                )
                playback_began = time.perf_counter()
                if duration <= 0:
                    winsound.PlaySound(None, winsound.SND_ASYNC)
                    return
                while True:
                    if should_cancel is not None and should_cancel():
                        winsound.PlaySound(None, winsound.SND_ASYNC)
                        raise InterruptedError("語音播放已取消")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        winsound.PlaySound(None, winsound.SND_ASYNC)
                        raise subprocess.TimeoutExpired(
                            "winsound",
                            timeout,
                        )
                    time.sleep(min(0.25, remaining))
                    # winsound exposes no completion handle; bounded by WAV duration.
                    if time.monotonic() - playback_began >= duration:
                        winsound.PlaySound(None, winsound.SND_ASYNC)
                        return

            while True:
                if should_cancel is not None and should_cancel():
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise InterruptedError("語音播放已取消")

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    process.kill()
                    process.wait()
                    raise subprocess.TimeoutExpired(command, timeout)

                try:
                    return_code = process.wait(timeout=min(0.25, remaining))
                    if return_code:
                        raise subprocess.CalledProcessError(
                            return_code,
                            command,
                        )
                    return
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

    @staticmethod
    def get_playback_backend():
        configured = os.getenv("TTS_PLAYBACK_BACKEND", "auto").strip().lower()
        if configured != "auto":
            if configured in ("aplay", "winsound", "ffplay"):
                return configured
            raise RuntimeError(
                "語音播放失敗（TTS_PLAYBACK_BACKEND）："
                "支援的 backend 為 auto、aplay、winsound、ffplay"
            )
        if sys.platform.startswith("win"):
            return "winsound"
        return "aplay"

    @staticmethod
    def get_playback_command(backend, wav_path):
        wav_path = str(wav_path)
        if backend == "aplay":
            return ["aplay", "-q", wav_path]
        if backend == "ffplay":
            return [
                "ffplay",
                "-nodisp",
                "-autoexit",
                "-loglevel",
                "error",
                wav_path,
            ]
        raise RuntimeError(
            f"語音播放失敗：backend={backend} 不支援子程序命令"
        )


class StreamingSpeechPlayer:
    """將 LLM token 串流緩衍成完整句，及時合成並送到播放器。"""

    def __init__(self, tts, speed=1.0, should_cancel=None):
        self.tts = tts
        self.speed = speed
        self.should_cancel = should_cancel
        self.text_queue = queue.Queue(maxsize=1)
        self.playback_queue = queue.Queue(maxsize=PLAYBACK_QUEUE_CAPACITY)
        self.text_buffer = ""
        self.errors = []
        self.abort = threading.Event()
        self.playback_started = threading.Event()
        self.playback_started_at = []
        self.metrics = {"duration": 0.0, "elapsed": 0.0}
        self.started = time.perf_counter()
        self.playback_thread = threading.Thread(
            target=self._playback_worker,
            name="kokoro-stream-playback",
        )
        self.synthesis_thread = threading.Thread(
            target=self._synthesis_worker,
            name="kokoro-stream-synthesis",
        )
        self.playback_thread.start()
        self.synthesis_thread.start()

    def push(self, text):
        if self.abort.is_set():
            return
        self.text_buffer += str(text)
        self._flush_complete_sentences()

    def finish(self):
        tail = self.text_buffer.strip()
        self.text_buffer = ""
        if tail:
            self._put_sentence(tail)
        self._put_sentinel(self.text_queue)

    def cancel(self):
        self.abort.set()
        self._drain_queue(self.text_queue)
        self._drain_queue(self.playback_queue)
        self._put_sentinel(self.text_queue)

    def wait(self):
        self.synthesis_thread.join()
        self.playback_thread.join()
        if self.errors:
            raise self.errors[0]
        return {
            "elapsed": self.metrics["elapsed"],
            "duration": self.metrics["duration"],
            "rtf": (
                self.metrics["elapsed"] / self.metrics["duration"]
                if self.metrics["duration"]
                else 0
            ),
            "first_audio_elapsed": (
                self.playback_started_at[0] - self.started
                if self.playback_started_at
                else None
            ),
        }

    def _flush_complete_sentences(self):
        chunks = KokoroTTS._split_natural_sentences(
            self.text_buffer
        )
        if not chunks:
            return
        if not re.search(r"[。！？!?；;\n]$", self.text_buffer):
            tail = chunks[-1]
            complete = chunks[:-1]
            self.text_buffer = tail
        else:
            complete = chunks
            self.text_buffer = ""
        for sentence in complete:
            self._put_sentence(sentence)

    def _put_sentence(self, sentence):
        if not sentence or self.abort.is_set():
            return
        while True:
            if self.should_cancel is not None and self.should_cancel():
                self.abort.set()
                return
            try:
                self.text_queue.put(sentence, timeout=0.1)
                return
            except queue.Full:
                if not self.synthesis_thread.is_alive():
                    raise RuntimeError("語音合成工作已停止")

    def _put_sentinel(self, target):
        while True:
            try:
                target.put(_PLAYBACK_END, timeout=0.1)
                return
            except queue.Full:
                if self.abort.is_set():
                    return
                continue

    @staticmethod
    def _drain_queue(target):
        while True:
            try:
                item = target.get_nowait()
            except queue.Empty:
                return
            if item is not _PLAYBACK_END and target is not None:
                if isinstance(item, tuple) and item and hasattr(item[0], "unlink"):
                    item[0].unlink(missing_ok=True)

    def _synthesis_worker(self):
        try:
            while True:
                try:
                    item = self.text_queue.get(timeout=0.1)
                except queue.Empty:
                    if self.abort.is_set():
                        return
                    if self.should_cancel is not None and self.should_cancel():
                        self.abort.set()
                        return
                    continue
                if item is _PLAYBACK_END:
                    self._put_sentinel(self.playback_queue)
                    return
                if self.abort.is_set():
                    continue
                audio, elapsed = self.tts.synthesize(item, self.speed)
                duration = len(audio.samples) / audio.sample_rate
                self.metrics["elapsed"] += elapsed
                self.metrics["duration"] += duration

                with tempfile.NamedTemporaryFile(
                    suffix=".wav",
                    prefix="assistant_stream_",
                    delete=False,
                ) as file:
                    wav_path = Path(file.name)
                try:
                    sf.write(str(wav_path), audio.samples, audio.sample_rate)
                    while True:
                        if self.abort.is_set():
                            wav_path.unlink(missing_ok=True)
                            return
                        try:
                            self.playback_queue.put(
                                (wav_path, duration),
                                timeout=0.1,
                            )
                            wav_path = None
                            break
                        except queue.Full:
                            if not self.playback_thread.is_alive():
                                raise RuntimeError("語音播放工作已停止")
                finally:
                    if wav_path is not None:
                        wav_path.unlink(missing_ok=True)
        except Exception as exc:
            self.errors.append(exc)
            self.abort.set()

    def _playback_worker(self):
        while True:
            try:
                item = self.playback_queue.get(timeout=0.1)
            except queue.Empty:
                if self.abort.is_set():
                    return
                if self.should_cancel is not None and self.should_cancel():
                    self.abort.set()
                    return
                continue
            if item is _PLAYBACK_END:
                return
            wav_path, duration = item
            try:
                self.tts._play_wav(
                    wav_path,
                    duration,
                    self.should_cancel,
                    self.playback_started,
                    self.playback_started_at,
                )
            except Exception as exc:
                self.errors.append(exc)
                self.abort.set()
                return
            finally:
                wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    tts = KokoroTTS()
    text = "你好，我是你的樹莓派離線語音助手。"

    result = tts.save(
        text,
        Path.home() / "ai_assistant/kokoro_test.wav",
    )

    print(f"音訊：{result['path']}")
    print(f"合成耗時：{result['elapsed']:.2f} 秒")
    print(f"音訊長度：{result['duration']:.2f} 秒")
    print(f"RTF：{result['rtf']:.2f}")
