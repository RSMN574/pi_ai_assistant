import argparse
import contextlib
import io
import json
import os
import sys
import time
import types
import unittest
from unittest.mock import patch

import llm
import main


class StreamingResponse:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def raise_for_status(self):
        pass

    def iter_lines(self, decode_unicode=False):
        yield from self.chunks

    def close(self):
        self.closed = True


class LLMStreamingTests(unittest.TestCase):
    def test_tokens_are_delivered_before_completion_and_saved_after_done(self):
        response = StreamingResponse([
            json.dumps({
                "message": {"content": "第一句。"},
                "done": False,
            }),
            json.dumps({
                "message": {"content": "第二句。"},
                "done": False,
            }),
            json.dumps({"done": True}),
        ])
        assistant = llm.OllamaLLM()
        received = []

        with patch.object(llm.requests, "post", return_value=response) as post:
            answer = assistant.ask("測試", on_token=received.append)

        self.assertEqual(
            post.call_args.kwargs["json"]["stream"],
            True,
        )
        self.assertTrue(post.call_args.kwargs["stream"])
        self.assertEqual(
            post.call_args.kwargs["json"]["options"]["num_predict"],
            320,
        )
        self.assertEqual(received, ["第一句。", "第二句。"])
        self.assertEqual(answer, "第一句。第二句。")
        self.assertEqual(assistant.history[-1]["content"], answer)
        self.assertTrue(response.closed)

    def test_cancellation_closes_response_without_saving_history(self):
        response = StreamingResponse([
            json.dumps({"message": {"content": "部分"}, "done": False}),
            json.dumps({"message": {"content": "內容"}, "done": False}),
            json.dumps({"done": True}),
        ])
        assistant = llm.OllamaLLM()
        assistant.history.clear()
        cancelled = iter([False, False, True])

        with patch.object(llm.requests, "post", return_value=response):
            with self.assertRaises(InterruptedError):
                assistant.ask(
                    "測試",
                    on_token=lambda _: None,
                    should_cancel=lambda: next(cancelled),
                )

        self.assertEqual(assistant.history, [])
        self.assertTrue(response.closed)


class CliStreamingTests(unittest.TestCase):
    def test_partial_stream_still_displays_final_error(self):
        class FailingLLM:
            def __init__(self, *args, **kwargs):
                self.history = []
                self.system_prompt = ""

            @staticmethod
            def _convert(text):
                return text

            def ask(self, text, on_token=None):
                on_token("部分回答")
                return "AI 回應格式異常：串流中斷"

        output = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(main, "OllamaLLM", FailingLLM))
            stack.enter_context(patch.object(
                argparse.ArgumentParser,
                "parse_args",
                return_value=argparse.Namespace(
                    voice=False,
                    no_speak=True,
                    mcp_config="config/mcp.json",
                    skills_dir="skills",
                    clear_history=False,
                    clear_memory=False,
                ),
            ))
            stack.enter_context(
                patch("builtins.input", side_effect=["問題", "退出"])
            )
            stack.enter_context(contextlib.redirect_stdout(output))
            main.main()

        self.assertIn("AI 回應格式異常：串流中斷", output.getvalue())


class SentenceTTSStreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sherpa_stub = types.ModuleType("sherpa_onnx")
        soundfile_stub = types.ModuleType("soundfile")
        soundfile_stub.write = lambda *args, **kwargs: None
        with patch.dict(
            sys.modules,
            {"sherpa_onnx": sherpa_stub, "soundfile": soundfile_stub},
        ):
            import tts
        cls.tts_module = tts

    def test_first_sentence_starts_playing_before_next_is_synthesized(self):
        tts_module = self.tts_module
        first_play_started = __import__("threading").Event()
        generated = []

        class FakeModel:
            def generate(self, text, sid, speed):
                generated.append(text)
                time.sleep(0.02)
                if text == "第二句。":
                    if not first_play_started.wait(timeout=2):
                        raise AssertionError("first sentence did not start playing")
                return types.SimpleNamespace(samples=[0.0] * 8000, sample_rate=8000)

        class FakeProcess:
            def __init__(self):
                first_play_started.set()

            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        tts = tts_module.KokoroTTS.__new__(tts_module.KokoroTTS)
        tts.tts = FakeModel()
        tts.sid = 0

        with patch.object(tts_module.subprocess, "Popen", return_value=FakeProcess()):
            result = tts.speak("第一句。第二句。")

        self.assertEqual(generated, ["第一句。", "第二句。"])
        self.assertEqual(result["duration"], 2.0)
        self.assertIsNotNone(result["first_audio_elapsed"])
        self.assertGreaterEqual(result["first_audio_elapsed"], 0)

    def test_sentence_split_preserves_all_text(self):
        text = "第一句。第二句！第三句？"
        self.assertEqual(
            self.tts_module.KokoroTTS._sentence_chunks(text),
            ["第一句。", "第二句！", "第三句？"],
        )
        self.assertEqual(
            "".join(self.tts_module.KokoroTTS._sentence_chunks(text)),
            text,
        )

    def test_windows_backend_does_not_use_aplay(self):
        tts_module = self.tts_module
        fake_winsound = types.ModuleType("winsound")
        fake_winsound.SND_FILENAME = 1
        fake_winsound.SND_ASYNC = 2
        fake_winsound.SND_NODEFAULT = 4
        calls = []
        fake_winsound.PlaySound = lambda *args: calls.append(args)

        with (
            patch.object(tts_module.sys, "platform", "win32"),
            patch.dict(sys.modules, {"winsound": fake_winsound}),
            patch.object(tts_module.time, "sleep", return_value=None),
        ):
            with patch.dict(
                sys.modules,
                {"winsound": fake_winsound},
            ):
                wav_path = __import__("pathlib").Path("test.wav")
                started = __import__("threading").Event()
                started_at = []
                tts_module.KokoroTTS._play_wav(
                    wav_path,
                    duration=0,
                    should_cancel=None,
                    playback_started=started,
                    playback_started_at=started_at,
                )

        self.assertTrue(started.is_set())
        self.assertEqual(calls[0][1], 1 | 2 | 4)
        self.assertEqual(calls[-1][0], None)

    def test_linux_aplay_missing_is_diagnosed_with_command(self):
        tts_module = self.tts_module
        with patch.dict(
            os.environ,
            {"TTS_PLAYBACK_BACKEND": "aplay"},
        ):
            with patch.object(
                tts_module.subprocess,
                "Popen",
                side_effect=FileNotFoundError(),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "backend=aplay.*aplay.*找不到可執行檔",
                ):
                    tts_module.KokoroTTS._play_wav(
                        __import__("pathlib").Path("test.wav"),
                        duration=1,
                        should_cancel=None,
                        playback_started=__import__("threading").Event(),
                        playback_started_at=[],
                    )

    def test_streaming_player_failure_cleans_synthesized_wav(self):
        tts_module = self.tts_module

        class FailingTTS:
            @staticmethod
            def synthesize(text, speed):
                raise RuntimeError("mock synthesis failure")

        player = tts_module.StreamingSpeechPlayer(
            FailingTTS(),
            should_cancel=None,
        )
        player.push("測試句子。")
        player.finish()

        with self.assertRaisesRegex(RuntimeError, "mock synthesis failure"):
            player.wait()


if __name__ == "__main__":
    unittest.main()
