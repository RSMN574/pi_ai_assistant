# 小派 AI 助理（Pi AI Assistant）

以 Raspberry Pi 5 為核心的本地 AI 語音助理，整合語音辨識、語言模型、語音合成與自訂喚醒詞，提供語音互動及圖形化操作介面。

## 專案特色

- **語音辨識（STT）**：使用 Sherpa-ONNX，將語音轉換為文字。
- **本地 AI 對話（LLM）**：透過 Ollama 執行 Qwen 模型，處理問題與對話。
- **語音合成（TTS）**：使用 Kokoro ONNX 將文字轉換為語音。
- **自訂喚醒詞**：使用 OpenWakeWord 相關模型進行喚醒偵測。
- **圖形化介面**：使用 PySide6 建立桌面互動介面。
- **離線運算方向**：語音處理與語言模型可在本機執行；實際離線能力取決於模型、套件及環境是否已安裝完成。

## 硬體與技術

### 硬體
- Raspberry Pi 5
- 麥克風及音訊輸出設備
- 顯示器（依實際使用環境選配）

### 軟體
- Python 3.11
- PySide6
- Ollama
- Sherpa-ONNX
- Kokoro ONNX
- OpenWakeWord

## 專案結構

```text
pi_ai_assistant/
├── ui.py                  # 圖形介面（主要入口）
├── main.py                # 命令列版本，可加 --voice / --wake
├── config.py              # 所有路徑與參數，皆可用環境變數覆寫
├── audio.py               # 喚醒詞與語音辨識共用的麥克風串流
├── wake.py                # 喚醒詞
├── stt.py                 # 語音辨識
├── llm.py                 # Ollama 串流回答
├── tts.py                 # 語音合成與逐句播放
├── text_utils.py          # 斷句、簡轉繁、朗讀前清理
├── tools/                 # 硬體與模型檢查腳本
├── tests/                 # 單元測試（不需要模型與音訊裝置）
├── deploy/                # 開機自動啟動設定
├── requirements.txt
└── models/                # 本機模型，不發布至 GitHub
    ├── wakeword/Hey_piper_20260907_230125.onnx
    ├── stt/sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30/
    └── tts/kokoro-int8-multi-lang-v1_1/
```

語音辨識模型放在專案根目錄的舊位置也能繼續使用。

## 運作流程

```text
麥克風（一條常駐串流）
  ├─ 待機：OpenWakeWord 偵測 Hey Piper
  └─ 喚醒後：sherpa-onnx 串流辨識，內建端點偵測判斷說完
        ↓
Ollama 串流回答 → 逐句切開
        ↓
Kokoro 合成下一句的同時播放這一句（朗讀時暫停收音）
```

## 安裝與設定

### 1. 取得專案

```bash
git clone git@github.com:RSMN574/pi_ai_assistant.git
cd pi_ai_assistant
```

### 2. 建立 Python 虛擬環境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安裝 Python 套件

```bash
sudo apt install libportaudio2
pip install -r requirements.txt
```

### 4. 安裝及啟動 Ollama

安裝 Ollama 後，下載專案設定使用的模型，例如：

```bash
ollama pull qwen2.5:3b
```

確認 Ollama 服務正常運作，再依照程式設定啟動助理。

### 5. 準備語音模型

語音辨識、語音合成與喚醒詞模型不包含在本 Repository 中。請依照各模型來源的官方說明下載，確認授權後放置到程式預期的路徑。

### 6. 啟動圖形介面

```bash
python ui.py
```

沒有螢幕時可以用命令列版本：

```bash
python main.py --wake       # 說 Hey Piper 後提問
python main.py --voice      # 直接用麥克風提問
python main.py              # 文字輸入
```

### 7. 調整設定

所有參數都在 `config.py`，也可以用環境變數覆寫，例如：

```bash
OLLAMA_MODEL=qwen2.5:1.5b TTS_NUM_THREADS=3 STT_END_SILENCE=0.8 python ui.py
```

常用的有：

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `OLLAMA_MODEL` | `qwen2.5:3b` | 使用的模型 |
| `OLLAMA_KEEP_ALIVE` | `-1` | 模型常駐記憶體；改成 `10m` 可在閒置後釋放 |
| `TTS_NUM_THREADS` | `2` | 合成執行緒，和 Ollama 共用 CPU |
| `STT_END_SILENCE` | `0.6` | 停頓幾秒算說完 |
| `STT_NO_SPEECH_TIMEOUT` | `6.0` | 喚醒後幾秒沒說話就回到待機 |
| `WAKE_THRESHOLD` | `0.75` | 喚醒靈敏度，越低越容易觸發 |
| `MIC_DEVICE`／`SPEAKER_DEVICE` | 系統預設 | 音訊裝置編號或名稱 |
| `LOG_LEVEL` | `INFO` | 設成 `DEBUG` 可看更多細節 |

想讓小派知道個人背景（例如正在開發的專案），把 `prompt_extra.example.txt` 複製成 `prompt_extra.txt` 再修改。這個檔案不會上傳到 GitHub。

### 8. 開機自動啟動

- 有桌面：`cp deploy/xiaopai.desktop ~/.config/autostart/`（先確認裡面的路徑）。
- 無螢幕：照 `deploy/xiaopai-cli.service` 開頭的說明安裝成 systemd 使用者服務。

### 9. 檢查與測試

```bash
python tools/check_sherpa.py      # 麥克風與語音辨識
python tools/check_wakeword.py    # 喚醒詞分數
python tools/check_kokoro.py      # 語音合成
pip install -r requirements-dev.txt && python -m pytest tests
```

## 安全

Ollama 預設只聽 `127.0.0.1`。除非確定需要，請不要把 `OLLAMA_HOST` 設成 `0.0.0.0`，否則同一個網路的人都能使用你的模型。

## 模型與授權

本專案不直接發布模型權重及相關模型資料。

使用者需要自行取得並安裝所需模型，並遵守各模型、聲音資料及第三方套件的授權條款。請以各模型原始發布頁面的授權資訊為準。

## 開發方向

- 改善語音辨識速度與準確度
- 提升本地語言模型的理解能力
- 語音朗讀中途用喚醒詞打斷（需要回音消除）
- 增加模型安裝與環境診斷文件

## 注意事項

本專案仍可能需要依照實際硬體、模型版本及套件環境進行設定。首次使用前，請先確認音訊設備、模型路徑與 Ollama 服務是否正常。

## License

本專案的程式碼授權請以 Repository 中的 `LICENSE` 文件為準。第三方模型及套件仍適用各自的授權條款。
