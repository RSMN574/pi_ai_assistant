"""sherpa-onnx 串流中文語音辨識。

斷句改用 sherpa-onnx 內建的端點偵測：依模型判斷「已經沒有在講話」，
不再用固定音量門檻，環境有背景噪音時也比較穩。
"""
import logging
import time

import sherpa_onnx

import config
from audio import int16_to_float32
from text_utils import to_traditional

log = logging.getLogger(__name__)


class SherpaSTT:
    def __init__(self, mic, model_dir=config.STT_MODEL_DIR):
        model_path = model_dir / "model.int8.onnx"
        tokens_path = model_dir / "tokens.txt"

        if not model_path.is_file():
            raise FileNotFoundError(f"找不到語音辨識模型：{model_path}")
        if not tokens_path.is_file():
            raise FileNotFoundError(f"找不到詞元表：{tokens_path}")

        log.info("正在載入 sherpa-onnx 中文模型……")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            tokens=str(tokens_path),
            model=str(model_path),
            num_threads=config.STT_NUM_THREADS,
            sample_rate=config.SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
            enable_endpoint_detection=True,
            # 規則 1：完全沒辨識出字，靜默這麼久就結束（沒人說話）。
            rule1_min_trailing_silence=config.STT_NO_SPEECH_TIMEOUT,
            # 規則 2：已經有字之後，停頓這麼久就算一句結束。
            rule2_min_trailing_silence=config.STT_END_SILENCE,
            # 規則 3：一句最長幾秒。
            rule3_min_utterance_length=config.STT_MAX_UTTERANCE,
        )
        self.mic = mic
        self.stream = self.recognizer.create_stream()
        log.info("中文模型載入成功")

    def reset(self):
        self.stream = self.recognizer.create_stream()

    def listen(self, should_stop=None, on_partial=None):
        """聽一句話並回傳繁體文字。

        沒人說話、被 should_stop 停止時回傳空字串。
        on_partial(text) 會在辨識中途收到暫時結果。
        """
        self.reset()
        last_partial = ""
        # 端點規則 1 只看模型判斷的靜默；這裡再加一道牆鐘保險。
        deadline = time.monotonic() + config.STT_NO_SPEECH_TIMEOUT + config.STT_MAX_UTTERANCE

        while True:
            if should_stop is not None and should_stop():
                return ""
            if time.monotonic() > deadline:
                text = last_partial
                break

            samples = self.mic.read(timeout=0.25)
            if samples is None:
                continue

            self.stream.accept_waveform(
                config.SAMPLE_RATE, int16_to_float32(samples)
            )
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)

            partial = self.recognizer.get_result(self.stream).strip()
            if partial and partial != last_partial:
                last_partial = partial
                if on_partial is not None:
                    on_partial(to_traditional(partial))

            if self.recognizer.is_endpoint(self.stream):
                text = partial
                break

        self.reset()
        text = to_traditional(text.strip())
        if text:
            log.info("辨識結果：%s", text)
        return text


if __name__ == "__main__":
    from audio import MicStream

    config.setup_logging()
    mic = MicStream()
    stt = SherpaSTT(mic)

    try:
        mic.start()
        print("請說一句中文，停頓一下就會輸出結果（Ctrl+C 結束）。")
        while True:
            text = stt.listen(
                on_partial=lambda t: print(f"\r辨識中：{t}   ", end="", flush=True)
            )
            print(f"\n[最終辨識] {text or '（沒有聽到）'}")
    except KeyboardInterrupt:
        print("\n測試結束。")
    finally:
        mic.close()
