"""OpenWakeWord 喚醒詞偵測模組。

模型只在建立時載入一次；音訊來自共用的 MicStream。
"""
import logging
import time
from pathlib import Path

import numpy as np
from openwakeword.model import Model

import config

log = logging.getLogger(__name__)


class WakeWordDetector:
    def __init__(
        self,
        mic,
        model_path=config.WAKE_MODEL,
        threshold=config.WAKE_THRESHOLD,
        cooldown=config.WAKE_COOLDOWN,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"找不到喚醒詞模型：{self.model_path}"
            )

        self.mic = mic
        self.threshold = float(threshold)
        self.cooldown = float(cooldown)
        self.last_trigger = 0.0

        self.model = Model(
            wakeword_models=[str(self.model_path)],
            inference_framework="onnx",
        )
        self.model_name = self.model_path.stem
        log.info("喚醒詞模型已載入：%s", self.model_name)

    def reset(self):
        """清掉模型內部的預測緩衝，避免上一輪的分數讓它連續觸發。"""
        self.model.reset()

    def wait_for_wake(self, timeout=None, should_stop=None, show_scores=False):
        """等待喚醒詞。

        timeout=None 表示一直等；should_stop 是回傳 True 就提早結束的函式。
        偵測到回傳 True，逾時或被停止回傳 False。
        """
        started = time.monotonic()

        while True:
            if should_stop is not None and should_stop():
                return False
            if timeout is not None and time.monotonic() - started >= timeout:
                return False

            audio = self.mic.read(timeout=0.25)
            if audio is None:
                continue

            prediction = self.model.predict(np.asarray(audio, dtype=np.int16))
            score = float(prediction.get(self.model_name, 0.0))

            if show_scores:
                print(f"\r喚醒分數：{score:.3f}   ", end="", flush=True)

            now = time.monotonic()
            if score >= self.threshold and now - self.last_trigger >= self.cooldown:
                self.last_trigger = now
                self.reset()
                if show_scores:
                    print()
                log.info("偵測到喚醒詞，分數 %.3f", score)
                return True


if __name__ == "__main__":
    from audio import MicStream

    config.setup_logging()
    mic = MicStream()
    detector = WakeWordDetector(mic)

    try:
        print("喚醒詞待機測試，請說：Hey Piper（Ctrl+C 結束）")
        mic.start()
        while True:
            detector.wait_for_wake(show_scores=True)
            print("喚醒成功，繼續等待。")
    except KeyboardInterrupt:
        print("\n測試結束")
    finally:
        mic.close()
