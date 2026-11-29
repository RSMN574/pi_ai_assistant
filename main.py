import argparse
import time
from pathlib import Path

from llm import OllamaLLM
from local_store import LocalStore


EXIT_WORDS = {"退出", "結束助理", "停止助理", "關閉助理"}


def main():
    parser = argparse.ArgumentParser(
        description="Raspberry Pi 離線中文語音助手"
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="使用麥克風進行語音對話",
    )
    parser.add_argument(
        "--no-speak",
        action="store_true",
        help="只顯示 AI 回答，不播放語音",
    )
    parser.add_argument(
        "--mcp-config",
        default="config/mcp.json",
        help="MCP stdio server 設定 JSON",
    )
    parser.add_argument(
        "--skills-dir",
        default="skills",
        help="包含 SKILL.md 的技能目錄",
    )
    parser.add_argument(
        "--clear-history",
        action="store_true",
        help="啟動前清除本機對話歷史",
    )
    parser.add_argument(
        "--clear-memory",
        action="store_true",
        help="啟動前清除明確保存的本機記憶",
    )
    args = parser.parse_args()

    print("=" * 40)
    print("Raspberry Pi 中文 AI 助手")
    print("AI：Ollama | 語音：Kokoro | 辨識：sherpa-onnx")
    print("=" * 40)

    mcp_runtime = None
    try:
        from mcp_runtime import MCPRuntime
        from skills import load_skills, build_skill_prompt

        mcp_runtime = MCPRuntime(args.mcp_config)
        mcp_runtime.load()
        skills_prompt = build_skill_prompt(
            load_skills(args.skills_dir)
        )
    except Exception as exc:
        skills_prompt = ""
        print(f"工具或技能載入失敗；文字模式仍可使用：{exc}")

    def confirm_tool(name, arguments):
        print(
            f"\nMCP 工具待確認：{name}\n"
            f"參數：{arguments}"
        )
        try:
            return input("是否執行？[y/N] ").strip().lower() in ("y", "yes")
        except EOFError:
            return False

    llm = OllamaLLM(
        mcp_runtime=mcp_runtime,
        skills_prompt=skills_prompt,
        tool_confirm=confirm_tool,
    )
    store = LocalStore()
    if getattr(args, "clear_history", False):
        store.clear_conversations()
        print("已清除本機對話歷史。")
    if getattr(args, "clear_memory", False):
        store.clear_memories()
        print("已清除明確保存的本機記憶。")
    for item in store.get_memories():
        llm.system_prompt += "\n\n【使用者明確要求記住】\n" + item["content"]
    for item in store.get_conversations(limit=20):
        llm.history.append({
            "role": item["role"],
            "content": item["content"],
        })
    tts = None
    stt = None

    try:
        if not args.no_speak:
            try:
                from tts import KokoroTTS
                tts = KokoroTTS()
            except Exception as exc:
                print(f"TTS 載入失敗，改以文字輸出：{exc}")

        if args.voice:
            try:
                from stt import SherpaSTT

                stt = SherpaSTT()
                stt.start()
                print("\n語音模式已啟動，請直接說話。")
                print("說「退出」結束程式。")
            except Exception as exc:
                if stt is not None:
                    try:
                        stt.close()
                    except Exception as cleanup_error:
                        print(f"語音資源關閉失敗：{cleanup_error}")
                    stt = None
                args.voice = False
                print(f"語音辨識載入失敗，改用文字模式：{exc}")

        if not args.voice:
            print("\n文字模式已啟動。")
            print("輸入「退出」結束程式。")

        while True:
            if args.voice:
                text = stt.get_text(timeout=0.5)
                if not text:
                    continue
            else:
                try:
                    text = input("\n你：").strip()
                except EOFError:
                    break

                if not text:
                    continue

            if text in EXIT_WORDS:
                print("助理：再見！")
                if tts:
                    tts.speak("再見，祝你有美好的一天。")
                break

            if text.startswith("記住：") or text.startswith("記住"):
                memory = text.replace("記住：", "", 1).replace(
                    "記住",
                    "",
                    1,
                ).strip()
                if memory:
                    store.add_memory(memory)
                    print("助理：已依你的明確要求保存到本機記憶。")
                    store.add_conversation("user", text)
                    store.add_conversation(
                        "assistant",
                        "已依你的明確要求保存到本機記憶。",
                    )
                    continue

            start = time.perf_counter()
            first_token_at = None
            streamed_tokens = []
            print("正在思考……", flush=True)
            speech_player = None
            if tts:
                try:
                    from tts import StreamingSpeechPlayer
                    speech_player = StreamingSpeechPlayer(
                        tts,
                        should_cancel=lambda: False,
                    )
                except Exception as exc:
                    print(f"即時語音播放初始化失敗：{exc}")

            def show_token(token):
                nonlocal first_token_at
                streamed_tokens.append(token)
                if speech_player is not None:
                    speech_player.push(token)
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    print("助理：", end="", flush=True)
                print(token, end="", flush=True)

            answer = llm.ask(text, on_token=show_token)
            if speech_player is not None:
                speech_player.finish()
            if first_token_at is None:
                print(f"助理：{answer}")
            else:
                print()
                if answer != llm._convert("".join(streamed_tokens).strip()):
                    print(f"助理：{answer}")
                print(
                    "AI 首字延遲："
                    f"{first_token_at - start:.2f} 秒"
                )
            print(f"AI 回答完成耗時：{time.perf_counter() - start:.2f} 秒")
            store.add_conversation("user", text)
            store.add_conversation("assistant", answer)

            if speech_player is not None:
                try:
                    result = speech_player.wait()
                    print(
                        "Kokoro 合成耗時："
                        f"{result['elapsed']:.2f} 秒；"
                        f"音訊長度：{result['duration']:.2f} 秒；"
                        f"RTF：{result['rtf']:.2f}；"
                        "首段音訊啟動耗時："
                        f"{result['first_audio_elapsed']:.2f} 秒"
                    )
                except Exception as exc:
                    print(f"語音播放失敗：{exc}")

    except KeyboardInterrupt:
        print("\n收到結束指令。")
    finally:
        if stt:
            stt.close()
        if mcp_runtime:
            mcp_runtime.close()
        store.close()

    print("語音助手已結束。")


if __name__ == "__main__":
    main()
