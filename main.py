"""命令列版本（不需要圖形介面）。

    python main.py              文字輸入
    python main.py --voice      麥克風輸入
    python main.py --wake       先說 Hey Piper 再提問
    python main.py --no-speak   只顯示回答，不朗讀
"""
import argparse
import logging
import threading
import time

import config
from llm import OllamaLLM

EXIT_WORDS = {"退出", "結束助理", "停止助理", "關閉助理"}

log = logging.getLogger("main")


def answer(llm, tts, text, voice, mic=None):
    from tts import SpeechPipeline

    cancel = threading.Event()
    pipeline = SpeechPipeline(tts, cancel=cancel) if tts else None
    if pipeline and mic:
        mic.pause()

    start = time.perf_counter()
    first = None
    print("助理：", end="", flush=True)
    try:
        for sentence in llm.stream_sentences(text, voice=voice, cancel=cancel):
            if first is None:
                first = time.perf_counter() - start
            print(sentence, end="", flush=True)
            if pipeline:
                pipeline.say(sentence)
        print()
        print(
            f"第一句 {first or 0:.2f} 秒，"
            f"完整回答 {time.perf_counter() - start:.2f} 秒"
        )
        if pipeline:
            pipeline.finish()
            stats = pipeline.wait()
            if stats["first_audio"] is not None:
                print(
                    f"第一聲 {stats['first_audio']:.2f} 秒；"
                    f"RTF {stats['rtf']:.2f}"
                )
    except KeyboardInterrupt:
        cancel.set()
        llm.abort()
        if pipeline:
            pipeline.stop()
        print("\n（已中斷回答）")


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi 離線中文語音助手")
    parser.add_argument("--voice", action="store_true", help="使用麥克風進行語音對話")
    parser.add_argument("--wake", action="store_true", help="每次提問前先說喚醒詞（包含 --voice）")
    parser.add_argument("--no-speak", action="store_true", help="只顯示 AI 回答，不播放語音")
    args = parser.parse_args()
    args.voice = args.voice or args.wake

    config.setup_logging()
    print("=" * 40)
    print("Raspberry Pi 中文 AI 助手")
    print("AI：Ollama | 語音：Kokoro | 辨識：sherpa-onnx")
    print("=" * 40)

    llm = OllamaLLM()
    warmup = threading.Thread(target=llm.warmup, kwargs={"voice": args.voice}, daemon=True)
    warmup.start()

    tts = mic = stt = wake = None
    try:
        if not args.no_speak:
            from tts import KokoroTTS

            tts = KokoroTTS()

        if args.voice:
            from audio import MicStream
            from stt import SherpaSTT

            mic = MicStream()
            stt = SherpaSTT(mic)
            if args.wake:
                from wake import WakeWordDetector

                wake = WakeWordDetector(mic)
            mic.start()

        print("正在預熱 AI 模型……")
        warmup.join()
        print("說「退出」結束程式。" if args.voice else "輸入「退出」結束程式。")

        while True:
            if args.voice:
                mic.resume(clear=True)
                if wake:
                    print("\n待機中：請說 Hey Piper")
                    wake.wait_for_wake()
                print("請說出問題……")
                text = stt.listen(
                    on_partial=lambda t: print(f"\r辨識中：{t}   ", end="", flush=True)
                )
                print()
                if not text:
                    continue
                print(f"你：{text}")
            else:
                try:
                    text = input("\n你：").strip()
                except EOFError:
                    break
                if not text:
                    continue

            if text.strip("。！ ") in EXIT_WORDS:
                print("助理：再見！")
                if tts:
                    tts.speak("再見，祝你有美好的一天。")
                break

            answer(llm, tts, text, voice=args.voice, mic=mic)

    except KeyboardInterrupt:
        print("\n收到結束指令。")
    finally:
        if mic:
            mic.close()

    print("語音助手已結束。")


if __name__ == "__main__":
    main()
