"""Ollama 本地語言模型（串流版）。"""
import json
import logging

import requests

import config
from text_utils import SentenceSplitter, to_traditional

log = logging.getLogger(__name__)


VOICE_PROMPT = """
你是「小派」，運行在 Raspberry Pi 5 上的語音助理，回答會被直接唸出來。
1. 使用自然口語的台灣繁體中文，一般回答 1 到 3 句，除非使用者要求詳細說明。
2. 不要使用 Markdown、條列符號、表格、表情符號或程式碼。
3. 數字、單位與英文縮寫要寫成好唸的形式。
4. 先講答案；不確定就直接說不確定，不要捏造。
5. 聽不清楚或問題有歧義時，用一句話反問。
""".strip()

TEXT_PROMPT = """
你是「小派」，運行在 Raspberry Pi 5 上的個人 AI 助理。
請使用自然、清楚的台灣繁體中文回答。
1. 先判斷使用者真正想解決什麼，先給直接答案，再補充原因。
2. 簡單問題簡短回答；複雜問題先整理重點，再分步說明。
3. 不確定的資訊要明確說明，不要捏造事實、數字或功能，也不要聲稱自己執行過指令或連過網路。
4. 程式問題優先提供可以實際執行的完整方案，說明要改哪個檔案、為什麼，以及如何測試。
5. 使用者指出錯誤時，重新檢查並修正。
""".strip()


def _load_extra_prompt():
    path = config.EXTRA_PROMPT_FILE
    try:
        extra = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""
    if extra:
        log.info("已載入額外背景：%s", path)
    return extra


class OllamaLLM:
    def __init__(
        self,
        model=config.OLLAMA_MODEL,
        url=config.OLLAMA_URL,
        timeout=config.OLLAMA_TIMEOUT,
        keep_alive=config.OLLAMA_KEEP_ALIVE,
    ):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.keep_alive = _parse_keep_alive(keep_alive)
        self.history = []
        self._response = None
        self.max_history = config.LLM_HISTORY_TURNS * 2

        extra = _load_extra_prompt()
        self.prompts = {
            True: _join(VOICE_PROMPT, extra),
            False: _join(TEXT_PROMPT, extra),
        }

    def reset_history(self):
        """清除對話記憶。"""
        self.history.clear()

    def _payload(self, messages, voice, stream=True, num_predict=None):
        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.4,
                "top_p": 0.85,
                "repeat_penalty": 1.1,
                "num_ctx": 4096,
                "num_predict": num_predict or (200 if voice else 512),
            },
        }

    def warmup(self, voice=True):
        """先把模型載進記憶體，並讓 Ollama 快取系統提示。

        回傳 None 表示成功，否則回傳錯誤說明。
        """
        messages = [
            {"role": "system", "content": self.prompts[voice]},
            {"role": "user", "content": "你好"},
        ]
        try:
            response = requests.post(
                f"{self.url}/api/chat",
                json=self._payload(messages, voice, stream=False, num_predict=1),
                timeout=max(self.timeout, 180),
            )
            response.raise_for_status()
            log.info("Ollama 模型已預熱：%s", self.model)
            return None
        except requests.exceptions.ConnectionError:
            return "無法連接本地 Ollama，請確認服務是否正在執行。"
        except requests.exceptions.RequestException as exc:
            return f"Ollama 預熱失敗：{exc}"

    def stream_sentences(self, text, voice=True, cancel=None):
        """串流回答，一次產出一句（已轉成台灣繁體，保留換行）。

        cancel 是 threading.Event；設定後會盡快停止。
        發生錯誤時會產出一句錯誤說明，且不寫入對話記憶。
        """
        text = to_traditional(str(text).strip())
        if not text:
            yield "請告訴我你想詢問的問題。"
            return

        messages = [{"role": "system", "content": self.prompts[voice]}]
        messages.extend(self.history[-self.max_history:])
        messages.append({"role": "user", "content": text})

        splitter = SentenceSplitter()
        parts = []

        try:
            with requests.post(
                f"{self.url}/api/chat",
                json=self._payload(messages, voice),
                timeout=(5, self.timeout),
                stream=True,
            ) as response:
                self._response = response
                response.raise_for_status()
                for chunk in iter_chat_chunks(response):
                    if cancel is not None and cancel.is_set():
                        break
                    for sentence in splitter.feed(chunk):
                        sentence = to_traditional(sentence)
                        parts.append(sentence)
                        yield sentence

            if cancel is None or not cancel.is_set():
                for sentence in splitter.flush():
                    sentence = to_traditional(sentence)
                    parts.append(sentence)
                    yield sentence

        except Exception as exc:
            if cancel is not None and cancel.is_set():
                # abort() 關掉連線造成的例外，屬於正常中斷。
                log.debug("串流已中斷：%r", exc)
                return
            yield _describe_error(exc)
            return
        finally:
            self._response = None

        answer = "".join(parts).strip()
        if not answer:
            if cancel is None or not cancel.is_set():
                yield "這次沒有取得有效回答，請換個方式問我。"
            return

        # 只有取得回答才保存；被中斷的話保存已經講出的部分。
        self.history.extend([
            {"role": "user", "content": text},
            {"role": "assistant", "content": answer},
        ])
        self.history = self.history[-self.max_history:]

    def abort(self):
        """從其他執行緒中斷正在等待的串流（例如關閉視窗時）。"""
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def ask(self, text, voice=False):
        """一次取得完整回答（不串流的介面）。"""
        return "".join(self.stream_sentences(text, voice=voice))


def iter_chat_chunks(response):
    """解析 Ollama /api/chat 串流，逐段產出文字。"""
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        data = json.loads(line)
        if "error" in data:
            raise ValueError(data["error"])
        content = data.get("message", {}).get("content", "")
        if content:
            yield content
        if data.get("done"):
            break


def _describe_error(exc):
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "目前無法連接本地 Ollama，請確認服務是否正在執行。"
    if isinstance(exc, requests.exceptions.Timeout):
        return "AI 思考時間過長，可以稍後重試，或改用較小的模型。"
    if isinstance(exc, requests.exceptions.RequestException):
        return f"AI 服務發生連線錯誤：{exc}"
    if isinstance(exc, ValueError):
        return f"AI 回應格式異常：{exc}"
    return f"AI 發生未預期的錯誤：{exc}"


def _parse_keep_alive(value):
    """Ollama 的 keep_alive 接受數字（秒）或像 "10m" 的字串。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def _join(*parts):
    return "\n\n".join(p for p in parts if p)
