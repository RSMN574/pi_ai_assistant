"""共用的麥克風串流。

喚醒詞與語音辨識讀同一條串流，不必在兩者之間關閉、重開麥克風，
所以喊完喚醒詞馬上接著說的話也不會被吃掉。
"""
import logging
import queue
import threading

import numpy as np
import sounddevice as sd

import config

log = logging.getLogger(__name__)


class MicStream:
    def __init__(
        self,
        device=config.MIC_DEVICE,
        sample_rate=config.SAMPLE_RATE,
        chunk=config.MIC_CHUNK,
        max_chunks=config.MIC_QUEUE_CHUNKS,
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.chunk = chunk
        self.queue = queue.Queue(maxsize=max_chunks)
        self.stream = None
        self._lock = threading.Lock()
        self._paused = threading.Event()

    def _callback(self, indata, frames, time_info, status):
        if status:
            log.debug("麥克風狀態：%s", status)
        if self._paused.is_set():
            return
        samples = indata[:, 0].copy()
        try:
            self.queue.put_nowait(samples)
        except queue.Full:
            # 丟掉最舊的一塊，保留最新的聲音。
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(samples)
            except queue.Full:
                pass

    def start(self):
        with self._lock:
            if self.stream is not None:
                return
            self.stream = sd.InputStream(
                device=self.device,
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.chunk,
                callback=self._callback,
            )
            self.stream.start()
            log.info("麥克風已開啟")

    def pause(self):
        """暫停收音（例如正在朗讀時），避免把自己的聲音錄進去。"""
        self._paused.set()
        self.clear()

    def resume(self, clear=True):
        if clear:
            self.clear()
        self._paused.clear()

    def clear(self):
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

    def read(self, timeout=0.25):
        """取一塊 int16 音訊；逾時回傳 None。"""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        with self._lock:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
        self.clear()


def int16_to_float32(samples):
    return np.asarray(samples, dtype=np.float32) / 32768.0
