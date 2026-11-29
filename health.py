import shutil
import sys
import os
from pathlib import Path

import requests


def check_ollama(url="http://127.0.0.1:11434", timeout=3):
    try:
        response = requests.get(f"{url.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        data = response.json()
        models = [
            item.get("name", "")
            for item in data.get("models", [])
            if item.get("name")
        ]
        return {
            "name": "Ollama",
            "ok": True,
            "detail": "可連線；模型：" + (
                ", ".join(models[:8]) if models else "未列出模型"
            ),
        }
    except Exception as exc:
        return {
            "name": "Ollama",
            "ok": False,
            "detail": f"無法連線：{type(exc).__name__}",
        }


def check_playback():
    try:
        from tts import KokoroTTS
        backend = KokoroTTS.get_playback_backend()
    except Exception as exc:
        return {
            "name": "播放 backend",
            "ok": False,
            "detail": f"TTS 模組不可用：{type(exc).__name__}",
        }
    if backend == "winsound":
        available = sys.platform.startswith("win")
        detail = "winsound" if available else "目前平台不支援 winsound"
    elif backend == "aplay":
        command = shutil.which("aplay")
        available = command is not None
        detail = command or "PATH 中找不到 aplay"
    else:
        command = shutil.which("ffplay")
        available = command is not None
        detail = command or "PATH 中找不到 ffplay"
    return {
        "name": "播放 backend",
        "ok": available,
        "detail": detail,
    }


def check_microphone():
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        default = sd.query_devices(kind="input")
        name = default.get("name", "未知裝置") if isinstance(
            default,
            dict,
        ) else getattr(default, "name", "未知裝置")
        return {
            "name": "麥克風",
            "ok": True,
            "detail": f"預設輸入：{name}",
        }
    except Exception as exc:
        return {
            "name": "麥克風",
            "ok": False,
            "detail": f"無法讀取裝置：{type(exc).__name__}",
        }


def check_model_paths():
    base = Path(__file__).resolve().parent
    paths = {
        "STT": base / "models/stt",
        "TTS": base / "models/tts",
        "Wake": base / "models/wakeword",
    }
    results = []
    for name, path in paths.items():
        results.append({
            "name": name,
            "ok": path.exists(),
            "detail": str(path) if path.exists() else f"找不到：{path}",
        })
    return results


def check_wake_resources():
    try:
        from wake import check_wakeword_resources
        result = check_wakeword_resources()
        return {
            "name": "喚醒資源",
            "ok": result["ok"],
            "detail": result["message"],
        }
    except Exception as exc:
        return {
            "name": "喚醒資源",
            "ok": False,
            "detail": f"無法檢查：{type(exc).__name__}",
        }


def check_mcp(runtime):
    if runtime is None:
        return [{
            "name": "MCP",
            "ok": True,
            "detail": "未設定；文字模式仍可使用",
        }]
    results = []
    for name, server in runtime.servers.items():
        if not server.enabled:
            results.append({
                "name": f"MCP {name}",
                "ok": True,
                "detail": "已停用",
            })
        elif server.process is not None and server.process.poll() is None:
            results.append({
                "name": f"MCP {name}",
                "ok": True,
                "detail": f"已連線；允許工具 {len(server.tools)} 個",
            })
        else:
            results.append({
                "name": f"MCP {name}",
                "ok": False,
                "detail": "已啟用但未連線",
            })
    return results


def run_health_checks(runtime=None, ollama_url="http://127.0.0.1:11434"):
    return [
        check_ollama(ollama_url),
        check_playback(),
        check_microphone(),
        *check_model_paths(),
        check_wake_resources(),
        *check_mcp(runtime),
    ]
