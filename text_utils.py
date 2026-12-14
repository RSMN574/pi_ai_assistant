"""文字處理：簡轉繁、串流斷句、朗讀前清理。"""
import re

try:
    from opencc import OpenCC

    _converter = OpenCC("s2twp")
except Exception:  # 沒安裝 OpenCC 時直接略過轉換
    _converter = None


def to_traditional(text):
    """簡體轉台灣繁體；沒有 OpenCC 時原樣回傳。"""
    if _converter is None or not text:
        return text
    return _converter.convert(text)


# 一句話一定結束的標點。
_HARD_END = "。！？!?；;\n"
# 句子太長時可以先切的位置。
_SOFT_END = "，,、：:"


class SentenceSplitter:
    """把 LLM 串流出來的零碎文字切成適合朗讀的句子。

    第一句用比較短的長度就先切，讓第一聲盡快出來；
    之後的句子可以長一點，合成比較自然。
    """

    def __init__(self, first_soft_limit=14, soft_limit=40, hard_limit=80):
        self.buffer = ""
        self.first_soft_limit = first_soft_limit
        self.soft_limit = soft_limit
        self.hard_limit = hard_limit
        self.emitted = 0

    def _limit(self):
        return self.first_soft_limit if self.emitted == 0 else self.soft_limit

    def feed(self, chunk):
        """加入一段文字，回傳已經完整的句子清單（保留原始空白與換行）。"""
        self.buffer += chunk
        sentences = []

        while True:
            cut = self._find_cut()
            if cut is None:
                break
            # 保留原本的換行與空白，畫面顯示才不會擠成一團；
            # 朗讀前再用 clean_for_speech 清掉。
            sentence = self.buffer[:cut]
            self.buffer = self.buffer[cut:]
            sentences.append(sentence)
            if sentence.strip():
                self.emitted += 1

        return sentences

    def _find_cut(self):
        for index, char in enumerate(self.buffer):
            if char in _HARD_END:
                # 「1.5」或「3.14」這類小數點不在清單裡，不必特別處理。
                return index + 1

        if len(self.buffer) >= self._limit():
            last_soft = max(self.buffer.rfind(c) for c in _SOFT_END)
            if last_soft >= 4:
                return last_soft + 1

        if len(self.buffer) >= self.hard_limit:
            return self.hard_limit

        return None

    def flush(self):
        """串流結束時取出剩下的文字。"""
        rest = self.buffer
        self.buffer = ""
        if rest.strip():
            self.emitted += 1
            return [rest]
        return []


_CODE_BLOCK = re.compile(r"```.*?(```|$)", re.S)
_INLINE_CODE = re.compile(r"`([^`]*)`")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+", re.M)
_HEADING = re.compile(r"^\s*#{1,6}\s*", re.M)
_EMPHASIS = re.compile(r"(\*\*|__|\*|_|~~)")
_SPACES = re.compile(r"[ \t]+")


def clean_for_speech(text):
    """移除 Markdown、網址等不適合唸出來的內容。"""
    if not text:
        return ""
    text = _CODE_BLOCK.sub("，程式碼請看畫面，", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _HEADING.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _EMPHASIS.sub("", text)
    for old in ("「", "」", "『", "』", "|", ">", "#"):
        text = text.replace(old, "，" if old in "「」『』" else " ")
    text = _SPACES.sub(" ", text)
    text = re.sub(r"，{2,}", "，", text)
    return text.strip(" ，,\n")


class SpeechCleaner:
    """逐句清理要朗讀的文字，並記住是否正處在 ``` 程式碼區塊裡。

    串流時一個程式碼區塊會被切成好幾句，單句清理看不到成對的 ```，
    所以用這個有狀態的版本。
    """

    def __init__(self):
        self.in_code = False

    def __call__(self, segment):
        pieces = segment.split("```")
        spoken = []
        for index, piece in enumerate(pieces):
            if index > 0:
                self.in_code = not self.in_code
                if self.in_code:
                    spoken.append("，程式碼請看畫面，")
            if not self.in_code:
                spoken.append(piece)
        return clean_for_speech("".join(spoken))
