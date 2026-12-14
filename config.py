"""集中設定：路徑、模型與各模組參數。

每個值都可以用同名的環境變數覆寫，例如：

    OLLAMA_MODEL=qwen2.5:1.5b TTS_NUM_THREADS=3 python ui.py
"""
import os
from pathlib import Path


def _env(name, default):
    return os.getenv(name, default)


def _env_float(name, default):
    return float(os.getenv(name, default))


def _env_int(name, default):
    return int(os.getenv(name, default))


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(_env("MODELS_DIR", BASE_DIR / "models"))


def _first_existing(*paths):
    """回傳第一個存在的路徑；都不存在時回傳第一個（讓錯誤訊息指向預設位置）。"""
    for path in paths:
        if Path(path).exists():
            return Path(path)
    return Path(paths[0])


# ── 音訊 ────────────────────────────────────────────
SAMPLE_RATE = 16000
# 80 ms，正好是 OpenWakeWord 每次需要的 1280 個取樣。
MIC_CHUNK = 1280
# 麥克風佇列上限（約 6 秒），滿了就丟最舊的。
MIC_QUEUE_CHUNKS = 75
# 留空代表系統預設裝置；可填裝置編號或名稱。
MIC_DEVICE = _env("MIC_DEVICE", "") or None
if MIC_DEVICE is not None and MIC_DEVICE.isdigit():
    MIC_DEVICE = int(MIC_DEVICE)

# ── 喚醒詞 ──────────────────────────────────────────
WAKE_MODEL = Path(_env(
    "WAKE_MODEL",
    MODELS_DIR / "wakeword" / "Hey_piper_20260907_230125.onnx",
))
WAKE_THRESHOLD = _env_float("WAKE_THRESHOLD", "0.75")
WAKE_COOLDOWN = _env_float("WAKE_COOLDOWN", "2.0")

# ── 語音辨識 ────────────────────────────────────────
_STT_NAME = "sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30"
# 新位置是 models/stt/；舊版放在專案根目錄的也能繼續用。
STT_MODEL_DIR = Path(_env(
    "STT_MODEL_DIR",
    _first_existing(MODELS_DIR / "stt" / _STT_NAME, BASE_DIR / _STT_NAME),
))
STT_NUM_THREADS = _env_int("STT_NUM_THREADS", "2")
# 已經說了話之後，停頓多久算一句結束。
STT_END_SILENCE = _env_float("STT_END_SILENCE", "0.6")
# 一個字都還沒辨識出來時，等多久算沒有人說話。
STT_NO_SPEECH_TIMEOUT = _env_float("STT_NO_SPEECH_TIMEOUT", "6.0")
STT_MAX_UTTERANCE = _env_float("STT_MAX_UTTERANCE", "15.0")

# ── 語言模型 ────────────────────────────────────────
OLLAMA_URL = _env("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", "qwen2.5:3b")
# -1 代表常駐記憶體；Pi 只跑這個助理時最省等待時間。
OLLAMA_KEEP_ALIVE = _env("OLLAMA_KEEP_ALIVE", "-1")
OLLAMA_TIMEOUT = _env_float("OLLAMA_TIMEOUT", "120")
LLM_HISTORY_TURNS = _env_int("LLM_HISTORY_TURNS", "4")
# 選用：額外的個人背景，放在這個檔案（已列入 .gitignore，不會上傳）。
EXTRA_PROMPT_FILE = Path(_env(
    "EXTRA_PROMPT_FILE", BASE_DIR / "prompt_extra.txt"
))

# ── 語音合成 ────────────────────────────────────────
TTS_MODEL_DIR = Path(_env(
    "TTS_MODEL_DIR", MODELS_DIR / "tts" / "kokoro-int8-multi-lang-v1_1"
))
# Ollama 同時在算下一句，TTS 用 2 執行緒比較不會搶 CPU。
TTS_NUM_THREADS = _env_int("TTS_NUM_THREADS", "2")
TTS_SPEAKER_ID = _env_int("TTS_SPEAKER_ID", "0")
TTS_SPEED = _env_float("TTS_SPEED", "1.0")
SPEAKER_DEVICE = _env("SPEAKER_DEVICE", "") or None
if SPEAKER_DEVICE is not None and SPEAKER_DEVICE.isdigit():
    SPEAKER_DEVICE = int(SPEAKER_DEVICE)

# ── 記錄 ────────────────────────────────────────────
LOG_LEVEL = _env("LOG_LEVEL", "INFO")


def setup_logging():
    import logging

    logging.basicConfig(
        level=LOG_LEVEL.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
