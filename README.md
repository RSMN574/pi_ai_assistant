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

### MCP tools 與 Skills（可選）

MCP 功能使用本地 stdio server，不需要額外雲端 API token；執行程式仍會依所選 server 的實際行為使用本機資源或網路。設定檔預設不啟用任何 server。複製範例後再逐項啟用：

```bash
mkdir -p config
cp config/mcp.example.json config/mcp.json
```

Windows：

```powershell
New-Item -ItemType Directory -Force config | Out-Null
Copy-Item config/mcp.example.json config/mcp.json
```

免 token、可選的本地工具清單：

| server | 安裝／啟用方式 | 預設工具 | 安全限制 |
|---|---|---|---|
| Filesystem | 已驗證 npm 套件 `@modelcontextprotocol/server-filesystem`；需 Node.js/npm。範例限定專案目錄 `.` | `read_text_file`、`list_directory` | 預設停用；只允許根目錄與讀取工具；呼叫前確認 |
| Git | 已確認 PyPI 套件 `mcp-server-git` 可解析安裝；安裝後執行 `mcp-server-git --repository .` | `git_status`、`git_diff`、`git_diff_unstaged`、`git_diff_staged`、`git_log` | 預設停用；只允許唯讀工具；呼叫前確認 |

補充建議清單（不表示已在 Pi 上執行）：

| MCP / Skill | 部署／是否聯網 | 權限與風險 | 推薦原因 |
|---|---|---|---|
| Fetch/HTTP MCP（可選） | 需網路；未提供憑證代表只有公開端點，仍可能受限流／法律風險 | 預設停用；允許任意 URL 可能洩漏內容或存取內部網路，需域名 allowlist與確認 | 一般網頁檔案/公開資料，但非離線需求首選 |
| 本機專案檔案瀏覽 skill | 不聯網；從本機 SKILL.md 讀取 | 只提供指示，不執行 shell | 讓助理穩定地只做專案讀取／檢視 |
| 本機待辦追蹤 skill | 不聯網；配合本機 SQLite | 不可自動刪除或重排資料 | 組織提醒時降低任意操作 |
| 語音輸出文字校正 skill | 不聯網；只改文字指示 | 不截短答案、不直接播放 | 提升朗讀斷句但保留原意 |

Skills 安裝位置固定為 Repository 下的 `skills/<name>/SKILL.md`；程式會遞迴載入一層目標目錄中的指示。內含範例：

- `skills/example/SKILL.md`：一般交付回報
- `skills/project-review/SKILL.md`：只讀專案檔案與 git
- `skills/task-tracking/SKILL.md`：本機待辦確認與到期格式
- `skills/voice-output-edit/SKILL.md`：中文朗讀校正，不直接合成或播放

安裝 MCP Git：

```bash
python -m pip install mcp-server-git
```

Raspberry Pi 可使用單一安裝／檢查腳本。腳本預設 dry-run，不安裝套件、不修改現有設定、不啟用 server：

```bash
bash scripts/setup_pi_mcp.sh --dry-run
```

指定 Repository（腳本預設由自身位置推導專案根目錄）：

```bash
bash scripts/setup_pi_mcp.sh --repo "$HOME/ai_assistant"
```

只在使用者明確執行時安裝可選 Git MCP 的 Python 套件：

```bash
bash scripts/setup_pi_mcp.sh --repo "$HOME/ai_assistant" --install-git
```

腳本不安裝 Node.js/npm 或系統套件，不執行 `sudo`，不放寬檔案範圍，不寫入 credential。若 filesystem 使用 npx，首次啟用時會依據 `npx -y` 自網路取得 npm 套件；需要網路時會明確列在檔案的執行檔檢查中。Git server 只限定 `--repository` 為傳入或腳本推導的 repo。

腳本會：

- 在沒有 `config/mcp.json` 時建立該程式實際載入的設定。
- filesystem 限定到專案目錄，工具只列入 read/list/directory/search 類型。
- git 限定到當前專案，工具只列入 status/diff/log 類型。
- 保持所有 server `enabled=false`、`require_confirmation=true`。
- 若已存在 `config/mcp.json`，先複製成 `config/mcp.json.bak.<UTC timestamp>`，不覆蓋。
- 另寫 `config/mcp.json.example`，可讓使用者比較或手動確認。

啟動時指定設定：

```bash
python main.py --mcp-config config/mcp.json --skills-dir skills
python ui.py
```

GUI 使用預設 `config/mcp.json`；若設定檔不存在或 server 未啟用，程式仍以文字／語音模式運作。設定中的 server 僅可啟用明確列在 `allowed_tools` 的工具；未列入者不會公開給 Ollama。工具呼叫同時受 `timeout_seconds`、`max_output_chars`、`require_confirmation` 限制。預設範例將兩個 server 都設為停用，所有允許工具都要求確認。設定檔只接受 `command`、參數、環境變數與逾時，不接受程式內硬編 credential；請勿把 token 或秘密放進 JSON，將其交給系統環保或使用者範圍的設定。

**Skills 格式**：放置 `skills/<技能名稱>/SKILL.md`。載入器只讀取並把 Markdown 指示附加到 LLM system prompt；不執行 skill 中的程式、Shell、HTTP 或 MCP 呼叫。Skills 是自然語言規則，不是工具或權限。超過 12,000 字的指示會被截斷。可用範例：`skills/example/SKILL.md`。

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

### 中文 TTS 方案比較（尚未替換目前 Kokoro）

以下是可供後續 Pi 5 實測的方案，不代表已驗證效能或自然度：

| 方案 | 部署／網路 | 中文與繁簡 | 自然度／特性 | Raspberry Pi 5 風險 |
|---|---|---|---|
| 目前 Kokoro（sherpa-onnx int8，多語 v1.1） | 完全離線，103 個聲線，已整合分句與串流播放 | 官方支援中英；繁簡內容需實測，LLM 可輸出繁體 | 已知目前 RTF 約需實機基準；ONNX CPU 串流併發可避免等待整段回答 | 正在使用；保留為基準，不要只靠口頭自然度切換 |
| MeloTTS | 模型可離線下載；首次取得資源需網路，PyTorch 推論 | 官方支援 Chinese（mixed EN），但繁簡、聲線與字詞處理需實測 | 專案描述為高品質/CPU 即時；依賴較重，可能不如 sherpa-onnx 適合 ARM | 需先確認 ONNX/ARM wheel、記憶體與首次載入；未實測 |
| Piper | 完全離線；語音檔首次下載需網路；官方已形容針對 Pi 優化 | 需選擇 zh/中文 ONNX voice；繁簡及混英需逐一驗證 | 通常比大模型更快且適合 Pi，自然度可能低於 Kokoro／雲端神經模型 | 優先可評估；需確認可取得且授權/發音相容的中文 voice |
| XTTS v2 | 模型完全離線；下載與安裝需網路；ARM 推論與記憶體負擷較高 | 官方支援 `zh-cn`、可語音克隆；繁體通常需實測相容性 | 自然度較高、功能多，但非輕量模型；權重為 Coqui Public Model License，個人／研究非商用限制需自行確認 | 原則上不宜先作為 Pi 即時預設；需 CUDA/CPU 延遲與記憶體實測 |
| Edge TTS | 需網路，無 API key；不是離線保證 | 官方有 zh-CN 多音色，繁簡、台灣口音需選／實測 | 中文自然度較高；網路與服務端限流會造成不可預測延遲 | 最適合作為可選雲端後備，不適合離線或低網路模式 |
| gTTS / Google Translate TTS | 需網路，不需自行設定 API key；第三方服務與服務條款需確認 | 支援 `zh-CN`；無離線保證，台灣繁體口音與韻律需實測 | 可用但非可控式低延遲模型，音訊服務回應受網路與限流影響 | 建議僅作低成本後備，不取代離線模型 |

證據來源：[Kokoro/sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/kokoro.html)、[MeloTTS](https://github.com/myshell-ai/MeloTTS)、[Piper 官方專案](https://github.com/rhasspy/piper)、[XTTS v2 官方語言與授權說明](https://docs.coqui.ai/en/latest/models/xtts.html)、[edge-tts](https://github.com/rany2/edge-tts)、[gTTS](https://github.com/pndurette/gTTS)。上述 URL 為技術比較來源，不代表已在此 Repository 或 Pi 5 上實測。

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

中文斷句會以段落、`。！？!?；;\n` 與引號／括號情境切分，保留句尾標點與原文拼接；小數點、常見縮寫點號不視為句末。相鄰很短句會合併以減少播放器重啟，但不截短答案、不改變模型品質；若標點位於引號或括號內則盡量等完整片段再切。未閉合引號／括號、特殊省略號或不規則純文本仍可能切得保守，必要時等待尾段 flush。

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

## 本機資料、待辦與管理介面

GUI 和 CLI 共用本機 SQLite 資料庫：

- Linux/macOS：`$HOME/.pi_ai_assistant/assistant.db`
- Windows：`%USERPROFILE%\\.pi_ai_assistant\\assistant.db`

資料庫可用一般 SQLite 備份方式複製；刪除整個檔案後，對話、明確記憶與待辦會同時清除。建議先關閉程式再備份或複製資料庫。

對話歷史會在本機保存，供最近對話與 GUI 瀏覽。只有使用者明確輸入「記住：內容」時才新增長期記憶；不會從一般對話、自動偵測內容或敏感資訊自動寫入。GUI「本機資料」可瀏覽／清除對話與記憶；CLI 可在啟動前清除：

```bash
python main.py --clear-history
python main.py --clear-memory
```

MCP 管理介面可檢視設定、enabled/連線狀態、允許工具與錯誤；只能切換既有設定，不會繞過 `allowed_tools` 或 confirmation。待辦只保存於本機 SQLite，GUI 顯示到期列表並支援完成／延後；程式未開啟時不會發送作業系統通知。提醒到期格式建議使用帶時區的 ISO 8601，例如 `2026-12-01T12:00:00+08:00`。

GUI「停止播放／生成」會中斷目前 Ollama/語音 worker；TTS 與播放也會收到取消訊號並清理子程序／暫存 WAV。QThread 不會在關閉時強制銷毀。

GUI「健康檢查」會檢查 Ollama、播放器、預設麥克風、STT/TTS/Wake 模型目標及 MCP 連線；可手動刷新。不會在健康頁面顯示設定中的 credential 或完整環境變數。

## 診斷

- STT 錯誤：確認專案根目錄下的模型資料夾名稱、`model.int8.onnx` 與 `tokens.txt` 路徑及讀取權限。
- TTS 錯誤：確認 `models/tts/kokoro-int8-multi-lang-v1_1/` 下五個模型／詞典檔案都存在。Linux 播放確認 `aplay` 可執行；Windows 預設使用 `winsound`，若強制設定 `ffplay` 則確認 ffmpeg 的 `ffplay` 在 PATH；錯誤訊息會列出 backend 與 command。
- 喚醒錯誤：確認 `models/wakeword/Hey_piper_20260907_230125.onnx` 存在，且安裝了 `requirements-voice.txt` 中的套件。
- 找不到麥克風或錄音失敗：確認系統預設輸入裝置可用，且目前使用者有音訊裝置存取權限。
- Ollama 錯誤：確認服務位於 `127.0.0.1:11434` 並已安裝 `qwen2.5:3b`。
- Ollama HTTP timeout 設定為 120 秒；TTS 播放期限為音訊長度加 10 秒，最多 120 秒。

### OpenWakeWord 資源修復

若錯誤指出 `melspectrogram.onnx` 或 `vad.onnx` 不存在，代表套件內建資源未完整或安裝受損；不要把其他 Windows 使用者目錄的絕對路徑複製成預設設定。先確認並修復目前正在啟動程式的虛擬環境：

Windows PowerShell：

```powershell
.\.venv\Scripts\python.exe -m pip install -U openwakeword
.\.venv\Scripts\python.exe -c "from openwakeword.utils import download_models; download_models()"
.\.venv\Scripts\python.exe -c "import openwakeword, pathlib; p=pathlib.Path(openwakeword.__file__).parent/'resources'/ 'models'; print(p); print([x.name for x in p.glob('*.onnx')])"
```

Raspberry Pi/Linux：

```bash
.venv/bin/python -m pip install -U openwakeword
.venv/bin/python -c "from openwakeword.utils import download_models; download_models()"
.venv/bin/python -c "import openwakeword, pathlib; p=pathlib.Path(openwakeword.__file__).parent/'resources'/ 'models'; print(p); print([x.name for x in p.glob('*.onnx')])"
```

這些命令會從官方套件／OpenWakeWord 官方資源位置取得模型，需網路；目前程式不會在啟動時隨意下載。下載完成後應存在 `resources/models/melspectrogram.onnx`，且應檢查 `embedding_model.onnx`、`vad.onnx`。喚醒失敗只會停用喚醒功能，不會阻止文字模式、Ollama、TTS 或 STT 核心流程。
- 關閉時若背景模型或網路工作尚未結束，視窗會保持回應並等待可安全結束；不會強制銷毀仍在執行的 QThread。

## 授權

程式碼授權以 Repository 中的 `LICENSE` 為準。第三方套件、模型及聲音資料各自適用其原始授權條款；使用前請查閱模型發布頁面的授權資訊。
