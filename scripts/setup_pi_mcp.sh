#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(CDPATH= cd -- "${SCRIPT_DIR}/.." && pwd)"
DRY_RUN=true
INSTALL_GIT=false

usage() {
  cat <<'EOF'
用法：
  bash scripts/setup_pi_mcp.sh --dry-run
  bash scripts/setup_pi_mcp.sh --repo /absolute/path/to/repo
  bash scripts/setup_pi_mcp.sh --repo /absolute/path/to/repo --install-git

預設只檢查環境並建立 config/mcp.json.example，不會覆蓋既有設定。
--install-git 會執行 python3 -m pip install --user mcp-server-git；
不會安裝 Node.js、npx 或系統套件，也不會啟用任何 server。
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --repo)
      [[ $# -ge 2 ]] || { echo "錯誤：--repo 缺少路徑" >&2; exit 2; }
      REPO_DIR="$(CDPATH= cd -- "$2" && pwd)"
      shift 2
      ;;
    --install-git)
      DRY_RUN=false
      INSTALL_GIT=true
      shift
      ;;
    --install)
      DRY_RUN=false
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "錯誤：未知參數 $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -d "$REPO_DIR" ]]; then
  echo "錯誤：專案目錄不存在：$REPO_DIR" >&2
  exit 2
fi

CONFIG_DIR="$REPO_DIR/config"
CONFIG_PATH="$CONFIG_DIR/mcp.json"
EXAMPLE_PATH="$CONFIG_DIR/mcp.json.example"

json_escape() {
  python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"
}

NODE_STATUS="missing"
NPX_STATUS="missing"
PYTHON_STATUS="missing"
GIT_STATUS="missing"

command -v node >/dev/null 2>&1 && NODE_STATUS="found: $(command -v node)"
command -v npx >/dev/null 2>&1 && NPX_STATUS="found: $(command -v npx)"
command -v python3 >/dev/null 2>&1 && PYTHON_STATUS="found: $(command -v python3)"
command -v mcp-server-git >/dev/null 2>&1 && GIT_STATUS="found: $(command -v mcp-server-git)"

cat <<EOF
Pi MCP 安裝／檔案檢查
專案目錄：$REPO_DIR
模式：$([[ "$DRY_RUN" == true ]] && echo dry-run || echo 準備安裝)
Node.js：$NODE_STATUS
npx：$NPX_STATUS
Python3：$PYTHON_STATUS
mcp-server-git：$GIT_STATUS
設定檔：$CONFIG_PATH

安全預設：
- filesystem 限定專案目錄
- git 限定同一專案
- 兩個 server 預設 enabled=false
- allowlist 僅唯讀工具
- require_confirmation=true
- 不寫入任何 secret 或 credential
EOF

if [[ "$PYTHON_STATUS" != "missing" ]]; then
  WAKE_CHECK="$(
    python3 -c 'import importlib.util,pathlib,sys; s=importlib.util.find_spec(\"openwakeword\"); print(\"missing\" if s is None else \"check\")' 2>/dev/null || echo missing
  )"
  if [[ "$WAKE_CHECK" == "missing" ]]; then
    echo "OpenWakeWord：未安裝（文字模式可繼續；啟用語音喚醒前請於虛擬環境安裝）"
  else
    python3 -c 'import openwakeword,pathlib; p=pathlib.Path(openwakeword.__file__).parent/"resources"/"models"; required=["melspectrogram.onnx","embedding_model.onnx","vad.onnx"]; missing=[n for n in required if not (p/n).is_file()]; print("OpenWakeWord 資源：完整" if not missing else "OpenWakeWord 資源缺失："+", ".join(missing)); print("資源目錄："+str(p));' 2>/dev/null || echo "OpenWakeWord 資源：無法檢查"
  fi
fi

if [[ "$NODE_STATUS" == "missing" || "$NPX_STATUS" == "missing" ]]; then
  echo "提示：請由使用者在 Raspberry Pi 上安裝 Node.js/npm，再執行本腳本；腳本不會以 sudo 安裝系統套件。"
fi

if [[ "$INSTALL_GIT" == true ]]; then
  if [[ "$PYTHON_STATUS" == "missing" ]]; then
    echo "錯誤：找不到 python3，未安裝 mcp-server-git。" >&2
    exit 3
  fi
  if [[ "$DRY_RUN" == false ]]; then
    python3 -m pip install --user mcp-server-git
  fi
fi

if [[ "$DRY_RUN" == true ]]; then
  echo "dry-run 完成：未安裝套件、未建立或修改設定。"
  echo "預覽設定：$EXAMPLE_PATH（dry-run 不寫入）"
  exit 0
fi

mkdir -p "$CONFIG_DIR"

cat > "$EXAMPLE_PATH" <<EOF
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", $(json_escape "$REPO_DIR")],
      "cwd": $(json_escape "$REPO_DIR"),
      "enabled": false,
      "allowed_tools": [
        "read_text_file",
        "list_directory",
        "directory_tree",
        "search_files"
      ],
      "require_confirmation": true,
      "timeout_seconds": 15,
      "max_output_chars": 12000
    },
    "git": {
      "command": "mcp-server-git",
      "args": ["--repository", $(json_escape "$REPO_DIR")],
      "cwd": $(json_escape "$REPO_DIR"),
      "enabled": false,
      "allowed_tools": [
        "git_status",
        "git_diff",
        "git_diff_unstaged",
        "git_diff_staged",
        "git_log"
      ],
      "require_confirmation": true,
      "timeout_seconds": 15,
      "max_output_chars": 12000
    }
  }
}
EOF

if [[ -e "$CONFIG_PATH" ]]; then
  TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  BACKUP="${CONFIG_PATH}.bak.${TIMESTAMP}"
  cp -p "$CONFIG_PATH" "$BACKUP"
  echo "保留既有設定：已備份到 $BACKUP"
  echo "未覆蓋 $CONFIG_PATH"
else
  cp "$EXAMPLE_PATH" "$CONFIG_PATH"
  echo "已建立 GUI/CLI 實際載入的設定：$CONFIG_PATH"
fi

echo "範例設定：$EXAMPLE_PATH"
echo "伺服器仍為 enabled=false；請在 GUI/MCP 管理確認啟用。"
