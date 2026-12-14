import logging
import sys
import threading
import time
import traceback

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QLineEdit, QTextEdit, QVBoxLayout, QHBoxLayout,
    QFrame, QCheckBox
)

import config
from audio import MicStream
from llm import OllamaLLM
from stt import SherpaSTT
from tts import KokoroTTS, SpeechPipeline
from wake import WakeWordDetector

log = logging.getLogger("ui")

# 關閉視窗時，每個背景工作最多等這麼久。
_SHUTDOWN_WAIT_MS = 3000


class InitWorker(QThread):
    """在背景載入所有模型；Ollama 預熱和其他模型同時進行。"""

    ready = Signal(object)
    error = Signal(str)
    warning = Signal(str)
    status = Signal(str)

    def run(self):
        mic = None
        try:
            self.status.emit("正在載入 AI……")
            llm = OllamaLLM()

            warmup_result = {}
            warmup = threading.Thread(
                target=lambda: warmup_result.update(error=llm.warmup()),
                name="ollama-warmup",
                daemon=True,
            )
            warmup.start()

            self.status.emit("正在載入語音合成……")
            tts = KokoroTTS()

            self.status.emit("正在載入中文語音辨識……")
            mic = MicStream()
            stt = SherpaSTT(mic)

            wake = None
            try:
                self.status.emit("正在載入喚醒詞……")
                wake = WakeWordDetector(mic)
            except FileNotFoundError as exc:
                self.warning.emit(f"{exc}\n喚醒功能停用，仍可按「語音輸入」。")

            self.status.emit("正在預熱 AI 模型……")
            warmup.join()
            if warmup_result.get("error"):
                self.warning.emit(warmup_result["error"])

            mic.start()
            mic.pause()
            self.ready.emit({
                "llm": llm, "tts": tts, "stt": stt,
                "wake": wake, "mic": mic,
            })
            mic = None  # 所有權交給主視窗
        except Exception:
            self.error.emit(traceback.format_exc())
        finally:
            if mic is not None:
                mic.close()


class WakeWorker(QThread):
    status = Signal(str)

    def __init__(self, detector, mic):
        super().__init__()
        self.detector = detector
        self.mic = mic
        self.triggered = False

    def run(self):
        try:
            # 模型已經載好，這裡只是開始收音。
            self.mic.resume(clear=True)
            self.detector.reset()
            self.status.emit("待機中：請說 Hey Piper")
            self.triggered = self.detector.wait_for_wake(
                should_stop=self.isInterruptionRequested
            )
        except Exception:
            self.status.emit("喚醒模組發生錯誤")
            log.exception("喚醒模組發生錯誤")


class VoiceWorker(QThread):
    recognized = Signal(str)
    partial = Signal(str)
    status = Signal(str)
    error = Signal(str)

    def __init__(self, stt, mic, from_wake):
        super().__init__()
        self.stt = stt
        self.mic = mic
        self.from_wake = from_wake

    def run(self):
        try:
            # 從喚醒詞接過來時不清空佇列，喊完喚醒詞立刻說的話才不會掉。
            self.mic.resume(clear=not self.from_wake)
            self.status.emit("請說出你的問題……")
            text = self.stt.listen(
                should_stop=self.isInterruptionRequested,
                on_partial=self.partial.emit,
            )
            if text:
                self.recognized.emit(text)
        except Exception as exc:
            log.exception("語音辨識失敗")
            self.error.emit(str(exc))
        finally:
            self.mic.pause()


class AssistantWorker(QThread):
    answer_started = Signal()
    answer_chunk = Signal(str)
    status = Signal(str)
    error = Signal(str)

    def __init__(self, llm, tts, prompt, enable_tts, voice):
        super().__init__()
        self.llm = llm
        self.tts = tts
        self.prompt = prompt
        self.enable_tts = enable_tts
        self.voice = voice
        self.cancel_event = threading.Event()
        self.pipeline = None

    def cancel(self):
        self.cancel_event.set()
        self.llm.abort()
        if self.pipeline is not None:
            self.pipeline.stop()

    def run(self):
        started = time.perf_counter()
        first_text = None
        try:
            self.status.emit("AI 正在思考……")
            if self.enable_tts:
                self.pipeline = SpeechPipeline(self.tts, cancel=self.cancel_event)

            self.answer_started.emit()
            for sentence in self.llm.stream_sentences(
                self.prompt, voice=self.voice, cancel=self.cancel_event
            ):
                if self.cancel_event.is_set():
                    break
                if first_text is None:
                    first_text = time.perf_counter() - started
                    if self.enable_tts:
                        self.status.emit("正在朗讀回答……")
                self.answer_chunk.emit(sentence)
                if self.pipeline is not None:
                    self.pipeline.say(sentence)

            log.info(
                "第一句文字 %.2f 秒，LLM 完成 %.2f 秒",
                first_text or 0, time.perf_counter() - started,
            )

            if self.pipeline is not None:
                if self.cancel_event.is_set():
                    self.pipeline.stop()
                else:
                    self.pipeline.finish()
                stats = self.pipeline.wait()
                if stats["first_audio"] is not None:
                    log.info(
                        "第一聲 %.2f 秒；合成 %.2f 秒／音訊 %.2f 秒（RTF %.2f）",
                        stats["first_audio"], stats["elapsed"],
                        stats["duration"], stats["rtf"],
                    )
        except Exception as exc:
            log.exception("回答失敗")
            self.error.emit(str(exc))
        finally:
            if self.pipeline is not None:
                self.pipeline.stop()


class AssistantWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.llm = None
        self.tts = None
        self.stt = None
        self.wake = None
        self.mic = None
        self.init_worker = None
        self.wake_worker = None
        self.voice_worker = None
        self.assistant_worker = None

        self.busy = False
        self.closing = False
        self.wake_enabled = True
        self.voice_result = ""

        self.setWindowTitle("小派 AI 助理")
        self.resize(480, 320)
        self.setMinimumSize(400, 280)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background: #10141c;
                color: #edf3ff;
                font-family: "Noto Sans CJK TC", sans-serif;
                font-size: 13px;
            }
            QFrame#header {
                background: #1a2333;
                border: 1px solid #2b394e;
                border-radius: 12px;
            }
            QLabel#title {
                color: white;
                font-size: 19px;
                font-weight: bold;
            }
            QLabel#status {
                color: #79c7ff;
                font-size: 11px;
            }
            QTextEdit {
                background: #171e29;
                border: 1px solid #2b394e;
                border-radius: 10px;
                padding: 8px;
            }
            QLineEdit {
                background: #202a39;
                border: 1px solid #35465e;
                border-radius: 10px;
                padding: 9px;
                color: white;
            }
            QPushButton {
                background: #2478d4;
                color: white;
                border: none;
                border-radius: 10px;
                padding: 9px 12px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background: #384252;
                color: #a1a9b7;
            }
            QPushButton#secondary {
                background: #26364c;
                border: 1px solid #3b5575;
            }
            QPushButton#danger {
                background: #8a2c35;
            }
            QCheckBox { color: #c6d3e5; }
        """)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(7)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)

        title_box = QVBoxLayout()
        title = QLabel("小派 AI 助理")
        title.setObjectName("title")
        subtitle = QLabel("Raspberry Pi · Local AI")
        subtitle.setStyleSheet("color:#9eafc7;font-size:10px;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)

        self.status_label = QLabel("正在啟動……")
        self.status_label.setObjectName("status")
        self.status_label.setAlignment(
            Qt.AlignmentFlag.AlignRight |
            Qt.AlignmentFlag.AlignVCenter
        )
        self.status_label.setWordWrap(True)

        header_layout.addLayout(title_box)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)
        layout.addWidget(header)

        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        self.chat.setHtml(
            "<p style='color:#79c7ff'><b>小派</b></p>"
            "<p>你好！我已準備好陪你進行本地 AI 對話。</p>"
            "<p style='color:#94a6bf'>"
            "說出 Hey Piper，即可開始語音對話。</p>"
        )
        layout.addWidget(self.chat, 1)

        options = QHBoxLayout()

        self.tts_checkbox = QCheckBox("朗讀回答")
        self.tts_checkbox.setChecked(True)

        self.wake_button = QPushButton("喚醒：開啟")
        self.wake_button.setObjectName("secondary")
        self.wake_button.clicked.connect(self.toggle_wake)

        self.voice_button = QPushButton("語音輸入")
        self.voice_button.setObjectName("secondary")
        self.voice_button.clicked.connect(self.start_manual_voice)

        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("danger")
        self.stop_button.clicked.connect(self.stop_current)

        options.addWidget(self.tts_checkbox)
        options.addStretch()
        options.addWidget(self.wake_button)
        options.addWidget(self.voice_button)
        options.addWidget(self.stop_button)
        layout.addLayout(options)

        input_row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("輸入問題……")
        self.input.returnPressed.connect(self.send_text)

        self.send_button = QPushButton("送出")
        self.send_button.clicked.connect(self.send_text)

        input_row.addWidget(self.input, 1)
        input_row.addWidget(self.send_button)
        layout.addLayout(input_row)

        self.answer_format = QTextCharFormat()
        self.answer_format.setForeground(QColor("#edf3ff"))

        self.set_controls(False)

        self.init_worker = InitWorker()
        self.init_worker.status.connect(self.set_status)
        self.init_worker.ready.connect(self.on_ready)
        self.init_worker.warning.connect(self.show_warning)
        self.init_worker.error.connect(self.on_init_error)
        self.init_worker.start()

    # ── 畫面 ───────────────────────────────────────

    def set_status(self, text):
        self.status_label.setText(text)

    def _scroll_to_bottom(self):
        bar = self.chat.verticalScrollBar()
        bar.setValue(bar.maximum())

    def append_message(self, speaker, text, color):
        safe = (
            text.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace("\n", "<br>")
        )
        self.chat.append(
            f"<p style='color:{color};margin-top:8px'>"
            f"<b>{speaker}</b></p><p>{safe}</p>"
        )
        self._scroll_to_bottom()

    def begin_answer(self):
        self.chat.append(
            "<p style='color:#a5e6ad;margin-top:8px'><b>小派</b></p>"
        )
        self.chat.append("")

    def append_answer_chunk(self, text):
        cursor = self.chat.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text, self.answer_format)
        self._scroll_to_bottom()

    def set_controls(self, enabled):
        idle = enabled and not self.busy
        self.input.setEnabled(idle)
        self.send_button.setEnabled(idle)
        self.voice_button.setEnabled(idle)
        self.tts_checkbox.setEnabled(idle)
        self.wake_button.setEnabled(enabled and self.wake is not None)
        self.stop_button.setEnabled(enabled and self.busy)

    def show_warning(self, message):
        self.append_message("提醒", message, "#ffd27a")

    def show_error(self, message):
        self.append_message("錯誤", message, "#ff8888")
        self.set_status("發生錯誤")

    # ── 啟動 ───────────────────────────────────────

    def on_ready(self, parts):
        self.llm = parts["llm"]
        self.tts = parts["tts"]
        self.stt = parts["stt"]
        self.wake = parts["wake"]
        self.mic = parts["mic"]
        if self.wake is None:
            self.wake_enabled = False
            self.wake_button.setText("喚醒：無模型")
        self.set_controls(True)
        self.restart_wake_if_needed()
        self.input.setFocus()

    def on_init_error(self, message):
        self.set_status("模型載入失敗")
        self.append_message("系統錯誤", message, "#ff8888")

    # ── 喚醒 ───────────────────────────────────────

    def start_wake(self):
        if (
            not self.wake_enabled or self.busy or self.closing
            or self.wake is None or self.wake_worker is not None
        ):
            return

        self.wake_worker = WakeWorker(self.wake, self.mic)
        self.wake_worker.status.connect(self.set_status)
        self.wake_worker.finished.connect(self.on_wake_finished)
        self.wake_worker.start()
        self.wake_button.setText("喚醒：關閉")

    def on_wake_finished(self):
        worker = self.wake_worker
        triggered = worker.triggered if worker else False
        self.wake_worker = None

        if triggered and self.wake_enabled and not self.closing:
            self.set_status("已喚醒，請說出問題")
            self.start_voice(from_wake=True)

    def stop_wake(self):
        worker = self.wake_worker
        if worker is None:
            return
        self.wake_worker = None
        worker.finished.disconnect(self.on_wake_finished)
        worker.requestInterruption()
        worker.wait()

    def toggle_wake(self):
        if self.wake is None:
            return
        self.wake_enabled = not self.wake_enabled

        if self.wake_enabled:
            self.start_wake()
        else:
            self.stop_wake()
            if self.mic is not None and not self.busy:
                self.mic.pause()
            self.wake_button.setText("喚醒：開啟")
            self.set_status("喚醒功能已關閉")

    def restart_wake_if_needed(self):
        if self.wake_enabled and not self.busy:
            self.start_wake()
        else:
            self.set_status("待命中")

    # ── 語音輸入 ───────────────────────────────────

    def start_manual_voice(self):
        if self.busy or self.stt is None:
            return
        self.stop_wake()
        self.start_voice(from_wake=False)

    def start_voice(self, from_wake=False):
        if self.busy:
            return

        self.busy = True
        self.voice_result = ""
        self.set_controls(True)
        self.set_status("正在啟動語音辨識……")

        self.voice_worker = VoiceWorker(self.stt, self.mic, from_wake)
        self.voice_worker.status.connect(self.set_status)
        self.voice_worker.partial.connect(
            lambda text: self.set_status(f"辨識中：{text}")
        )
        self.voice_worker.recognized.connect(self.on_voice_result)
        self.voice_worker.error.connect(self.show_error)
        self.voice_worker.finished.connect(self.on_voice_finished)
        self.voice_worker.start()

    def on_voice_result(self, text):
        self.voice_result = text.strip()
        if self.voice_result:
            self.append_message("你（語音）", self.voice_result, "#79c7ff")

    def on_voice_finished(self):
        self.voice_worker = None
        text = self.voice_result
        self.busy = False

        if self.closing:
            return
        if text:
            self.start_assistant(text, voice=True)
        else:
            self.set_controls(True)
            self.set_status("沒有聽到問題")
            self.restart_wake_if_needed()

    # ── 回答 ───────────────────────────────────────

    def send_text(self):
        text = self.input.text().strip()
        if not text or self.busy or self.llm is None:
            return

        self.stop_wake()
        self.input.clear()
        self.append_message("你", text, "#79c7ff")
        self.start_assistant(text, voice=False)

    def start_assistant(self, text, voice):
        if self.busy:
            return

        self.busy = True
        self.set_controls(True)

        enable_tts = self.tts_checkbox.isChecked()
        if enable_tts and self.mic is not None:
            # 朗讀時不收音，避免把自己的聲音當成問題。
            self.mic.pause()

        self.assistant_worker = AssistantWorker(
            self.llm, self.tts, text, enable_tts, voice
        )
        self.assistant_worker.status.connect(self.set_status)
        self.assistant_worker.answer_started.connect(self.begin_answer)
        self.assistant_worker.answer_chunk.connect(self.append_answer_chunk)
        self.assistant_worker.error.connect(self.show_error)
        self.assistant_worker.finished.connect(self.on_assistant_finished)
        self.assistant_worker.start()

    def on_assistant_finished(self):
        self.assistant_worker = None
        self.busy = False
        if self.closing:
            return
        self.set_controls(True)
        self.restart_wake_if_needed()
        self.input.setFocus()

    def stop_current(self):
        """停止目前的語音辨識或回答／朗讀。"""
        if self.voice_worker is not None:
            self.voice_worker.requestInterruption()
        if self.assistant_worker is not None:
            self.assistant_worker.cancel()
        self.set_status("已停止")

    # ── 關閉 ───────────────────────────────────────

    def closeEvent(self, event):
        self.closing = True
        self.wake_enabled = False

        if self.assistant_worker is not None:
            self.assistant_worker.cancel()

        workers = [
            self.init_worker,
            self.wake_worker,
            self.voice_worker,
            self.assistant_worker,
        ]
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
        for worker in workers:
            if worker is not None and worker.isRunning():
                if not worker.wait(_SHUTDOWN_WAIT_MS):
                    log.warning("%s 沒有及時結束", type(worker).__name__)

        if self.mic is not None:
            self.mic.close()
            self.mic = None

        event.accept()


def main():
    config.setup_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("小派 AI 助理")

    window = AssistantWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
