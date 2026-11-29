import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sherpa_stub = types.ModuleType("sherpa_onnx")
soundfile_stub = types.ModuleType("soundfile")
soundfile_stub.write = lambda *args, **kwargs: None
sys.modules.setdefault("sherpa_onnx", sherpa_stub)
sys.modules.setdefault("soundfile", soundfile_stub)

from local_store import LocalStore
from mcp_runtime import MCPRuntime
from tts import KokoroTTS
import health


class LocalStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.store = LocalStore(
            Path(self.directory.name) / "assistant.db"
        )

    def tearDown(self):
        self.store.close()
        self.directory.cleanup()

    def test_conversation_memory_and_reminder_lifecycle(self):
        self.store.add_conversation("user", "你好")
        self.store.add_memory("使用者偏好台灣繁體")
        reminder_id = self.store.add_reminder(
            "喝水",
            "2026-12-01T12:00:00+08:00",
        )

        self.assertEqual(
            self.store.get_conversations()[0]["content"],
            "你好",
        )
        self.assertEqual(
            self.store.get_memories()[0]["content"],
            "使用者偏好台灣繁體",
        )
        self.store.postpone_reminder(
            reminder_id,
            "2026-12-02T12:00:00+08:00",
        )
        self.store.complete_reminder(reminder_id)
        reminder = self.store.list_reminders(
            include_completed=True
        )[0]
        self.assertEqual(reminder["status"], "completed")

        self.store.clear_conversations()
        self.store.clear_memories()
        self.assertEqual(self.store.get_conversations(), [])
        self.assertEqual(self.store.get_memories(), [])


class SentenceTests(unittest.TestCase):
    def test_chinese_sentence_boundaries_and_original_text(self):
        text = (
            "你好（請稍等）。版本是 3.14，縮寫為 Dr. Smith。"
            "他說：「現在是上午5:30。」下一段！"
        )
        chunks = KokoroTTS._split_natural_sentences(text)
        self.assertTrue(chunks)
        self.assertIn("3.14", "".join(chunks))
        self.assertIn("Dr. Smith", "".join(chunks))
        self.assertIn("上午5:30", "".join(chunks))
        self.assertEqual("".join(chunks), text)

    def test_short_chinese_chunks_are_merged(self):
        chunks = KokoroTTS._split_natural_sentences(
            "好。再見。"
        )
        self.assertEqual(chunks, ["好。再見。"])


class MCPConfigStateTests(unittest.TestCase):
    def test_status_and_disabled_state_are_visible(self):
        runtime = MCPRuntime("config/mcp.example.json")
        runtime.load()
        statuses = runtime.statuses()

        self.assertTrue(statuses)
        self.assertFalse(statuses[0]["enabled"])
        self.assertFalse(statuses[0]["connected"])
        runtime.close()


class HealthTests(unittest.TestCase):
    def test_health_runs_without_secrets_or_live_services(self):
        runtime = MCPRuntime("config/mcp.example.json")
        runtime.load()
        with patch.object(
            health,
            "check_ollama",
            return_value={
                "name": "Ollama",
                "ok": False,
                "detail": "無法連線",
            },
        ):
            checks = health.run_health_checks(
                runtime=runtime,
                ollama_url="http://127.0.0.1:11434",
            )
        names = [item["name"] for item in checks]
        self.assertIn("Ollama", names)
        self.assertIn("MCP filesystem", names)
        runtime.close()


if __name__ == "__main__":
    unittest.main()
