# 小派 AI 助理（Pi AI Assistant）

以 Raspberry Pi 5 為目標的本地 AI 助理，使用 Ollama 對話，並可選擇啟用 Sherpa-ONNX 語音辨識、Kokoro 語音合成及 OpenWakeWord 喚醒詞。語音模型不包含在 Repository；缺少語音模型時，桌面介面及命令列仍可使用文字模式。

## 已確認的執行環境

- 專案 README 目前指定 Python 3.11，目標硬體為 Raspberry Pi 5。
- GUI 使用 PySide6；LLM 透過 `http://127.0.0.1:11434` 呼叫本機 Ollama，預設模型為 `qwen2.5:3b`。
- Linux TTS 預設呼叫系統中的 `aplay`；Windows 預設使用標準庫 `winsound`，不再依賴 `aplay`。錄音使用 `sounddevice` 的預設輸入裝置。
- Repository 沒有鎖定套件版本或跨平台測試結果。下列 requirements 檔列出程式直接使用的套件，但未鎖版本；Pi 的作業系統、CPU 架構及 wheel 可用性仍需在目標裝置確認。

## 安裝

### 1. 取得專案並建立虛擬環境

```bash
git clone https://github.com/RSMN574/pi_ai_assistant.git
cd pi_ai_assistant
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell 可用以下指令啟用虛擬環境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. 安裝 Python 套件

文字聊天所需套件：

```bash
python -m pip install -r requirements.txt
```

啟用麥克風、語音辨識、語音合成及喚醒詞時，再安裝語音套件：

```bash
python -m pip install -r requirements-voice.txt
```

`opencc-python-reimplemented` 僅用於簡繁轉換；未安裝時程式仍可執行。requirements 未固定版本，若需要完全一致的套件版本，請先在目標作業系統與架構驗證後產生並維護對應的鎖定檔。

### 3. 安裝 Ollama 並取得 LLM

安裝並啟動 Ollama，取得程式預設使用的模型：

```bash
ollama pull qwen2.5:3b
```

程式連線至 `http://127.0.0.1:11434`。可用 `ollama list` 確認模型已安裝；若聊天顯示無法連線，先確認 Ollama 服務正在執行。

### 4. 取得並放置語音模型

模型不納入 Git。以下路徑皆相對於專案根目錄，名稱必須與程式設定相符。

**中文 STT（Sherpa-ONNX）**：程式需要 `model.int8.onnx` 及 `tokens.txt`。官方模型說明：[此 Zipformer-CTC 中文模型](https://github.com/k2-fsa/sherpa/blob/master/docs/source/onnx/pretrained_models/online-ctc/code-zipformer/sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30.txt)。

```bash
curl -L -o /tmp/sherpa-stt.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30.tar.bz2
tar -xjf /tmp/sherpa-stt.tar.bz2 -C .
```

解壓後應有：

```text
sherpa-onnx-streaming-zipformer-ctc-zh-int8-2025-06-30/
├── model.int8.onnx
└── tokens.txt
```

即時辨識的音訊佇列最多保留 10 個 100 毫秒區塊（約 1 秒）；佇列滿載時丟棄最舊音訊，避免延遲隨累積時間增加。

**Kokoro TTS**：官方模型說明：[Kokoro 多語 v1.1 模型](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html)。程式使用 int8 多語模型目錄中的 `model.int8.onnx`、`voices.bin`、`tokens.txt`、`lexicon-us-en.txt` 及 `lexicon-zh.txt`。

```bash
mkdir -p models/tts
curl -L -o /tmp/kokoro-int8-multi-lang-v1_1.tar.bz2 \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-multi-lang-v1_1.tar.bz2
tar -xjf /tmp/kokoro-int8-multi-lang-v1_1.tar.bz2 -C models/tts
```

解壓後的資料夾需位於 `models/tts/kokoro-int8-multi-lang-v1_1/`。

**Hey Piper 喚醒詞**：程式設定的模型路徑為 `models/wakeword/Hey_piper_20260907_230125.onnx`。該檔案不在 Repository，也沒有記錄可驗證的下載來源；請使用此專案相應的自訂 ONNX 模型，不要以其他模型直接替代。若需訓練或重新取得模型，請參考 [OpenWakeWord 官方訓練文件](https://github.com/dscripka/openWakeWord/wiki/Training-Models)，並確認輸出模型與目前程式的 OpenWakeWord 推論設定相容。

語音模型目錄及測試音檔已由 `.gitignore` 排除，不會隨程式碼提交。

## 啟動

啟動 GUI：

```bash
python ui.py
```

Ollama 聊天使用逐段 HTTP 串流，GUI 與 CLI 會在收到文字片段時顯示，並保留完整回答及既有模型生成參數。TTS 依句末標點分段合成，第一句合成完成就開始播放，後續句子在前一句播放期間繼續合成；當 Kokoro 的合成速度慢於播放速度時，句間仍可能有停頓。若回答沒有句末標點，則不會任意切句，首段音訊仍需等待該段合成完成。

CLI 的「AI 首字延遲」是從送出 Ollama HTTP 請求到收到第一段文字，包含本機服務/網路往返與模型首 token 時間，不是純模型推理時間。「AI 回答完成耗時」量至整個串流完成。TTS 的「Kokoro 合成耗時」為各段 `generate()` 計時總和，RTF 為此合成時間除以音訊總長；「首段音訊啟動耗時」量至播放 backend 啟動或提交首段音訊的時間，並非麥克風或喇叭的聲學量測。這些數值用來在實際 Raspberry Pi 或 Windows 裝置上比較，不代表未實測硬體的效能保證。

播放 backend 可透過環境變數明確指定：

```bash
# Linux Raspberry Pi（預設）
export TTS_PLAYBACK_BACKEND=aplay

# Windows（自動選擇 winsound，也可明確指定）
set TTS_PLAYBACK_BACKEND=winsound

# 可選的已安裝 ffplay backend（需確保 ffmpeg/ffplay 在 PATH）
export TTS_PLAYBACK_BACKEND=ffplay
```

支援的值為 `auto`、`aplay`、`winsound`、`ffplay`。當設定為不支援或找不到可執行檔的值時，錯誤會包含 `backend` 與實際命令，以便區分模型、播放器或系統 PATH 問題。

執行新增的串流與分段播放回歸測試：

```bash
python -m unittest -v test_latency.py
```

啟動命令列文字模式；若 TTS 模型未安裝，程式會明確提示並繼續以文字輸出：

```bash
python main.py
```

選擇命令列語音模式；若 STT 無法載入，程式會提示並退回文字模式：

```bash
python main.py --voice
```

不嘗試載入或播放 TTS：

```bash
python main.py --no-speak
```

GUI 在語音模型缺少或載入失敗時仍可文字聊天；相關錯誤會顯示在對話區，無法使用的語音按鈕會停用。喚醒模型獨立載入，失敗時會顯示錯誤並關閉喚醒功能。

## 診斷

- STT 錯誤：確認專案根目錄下的模型資料夾名稱、`model.int8.onnx` 與 `tokens.txt` 路徑及讀取權限。
- TTS 錯誤：確認 `models/tts/kokoro-int8-multi-lang-v1_1/` 下五個模型／詞典檔案都存在。Linux 播放確認 `aplay` 可執行；Windows 預設使用 `winsound`，若強制設定 `ffplay` 則確認 ffmpeg 的 `ffplay` 在 PATH；錯誤訊息會列出 backend 與 command。
- 喚醒錯誤：確認 `models/wakeword/Hey_piper_20260907_230125.onnx` 存在，且安裝了 `requirements-voice.txt` 中的套件。
- 找不到麥克風或錄音失敗：確認系統預設輸入裝置可用，且目前使用者有音訊裝置存取權限。
- Ollama 錯誤：確認服務位於 `127.0.0.1:11434` 並已安裝 `qwen2.5:3b`。
- Ollama HTTP timeout 設定為 120 秒；TTS 播放期限為音訊長度加 10 秒，最多 120 秒。
- 關閉時若背景模型或網路工作尚未結束，視窗會保持回應並等待可安全結束；不會強制銷毀仍在執行的 QThread。

## 授權

程式碼授權以 Repository 中的 `LICENSE` 為準。第三方套件、模型及聲音資料各自適用其原始授權條款；使用前請查閱模型發布頁面的授權資訊。
