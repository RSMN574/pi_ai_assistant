import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_utils import SentenceSplitter, SpeechCleaner, clean_for_speech  # noqa: E402


def feed_all(chunks, **kwargs):
    splitter = SentenceSplitter(**kwargs)
    out = []
    for chunk in chunks:
        out.extend(splitter.feed(chunk))
    out.extend(splitter.flush())
    return out


def test_splits_on_sentence_end_across_chunks():
    out = feed_all(["今天", "天氣很", "好。明天", "會下雨嗎？", "不會"])
    assert out == ["今天天氣很好。", "明天會下雨嗎？", "不會"]


def test_joined_output_equals_input():
    text = "第一行。\n\n1. 項目一\n2. 項目二\n結尾，沒有句號"
    chunks = [text[i:i + 3] for i in range(0, len(text), 3)]
    assert "".join(feed_all(chunks)) == text


def test_first_sentence_cut_early_at_comma():
    out = feed_all(["好的，我來幫你查一下今天台北的天氣狀況，", "請稍等。"])
    assert out[0] == "好的，我來幫你查一下今天台北的天氣狀況，"


def test_hard_limit_without_punctuation():
    out = feed_all(["字" * 100], hard_limit=80)
    assert out[0] == "字" * 80
    assert out[1] == "字" * 20


def test_decimal_point_not_split():
    assert feed_all(["圓周率約是 3.14 左右。"]) == ["圓周率約是 3.14 左右。"]


def test_clean_markdown():
    text = "## 標題\n- **重點**：看 [文件](https://example.com) 與 `pip`"
    assert clean_for_speech(text) == "標題\n重點：看 文件 與 pip"


def test_clean_quotes_and_url():
    assert clean_for_speech("他說「好」 https://a.b/c") == "他說，好"


def test_speech_cleaner_skips_code_across_segments():
    cleaner = SpeechCleaner()
    segments = ["範例如下：\n", "```python\n", "print(1)\n", "```\n", "就這樣。"]
    spoken = [cleaner(s) for s in segments]
    assert spoken[0] == "範例如下："
    assert "程式碼請看畫面" in spoken[1]
    assert spoken[2] == ""
    assert spoken[4] == "就這樣。"
