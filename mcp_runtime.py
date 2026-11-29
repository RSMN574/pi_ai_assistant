import json
import os
import shutil
import subprocess
import threading
from pathlib import Path


class MCPError(RuntimeError):
    pass


class StdioMCPServer:
    def __init__(self, name, config):
        self.name = name
        self.command = config["command"]
        self.args = list(config.get("args", []))
        self.env = dict(config.get("env", {}))
        self.cwd = config.get("cwd")
        self.timeout = float(config.get("timeout_seconds", 15))
        self.max_output = int(config.get("max_output_chars", 12000))
        self.enabled = bool(config.get("enabled", False))
        self.allowed_tools = set(config.get("allowed_tools", []))
        self.require_confirmation = bool(
            config.get("require_confirmation", True)
        )
        self.process = None
        self.lock = threading.Lock()
        self.request_id = 0
        self.tools = {}

    def start(self):
        if not self.enabled:
            return
        env = os.environ.copy()
        env.update(self.env)
        executable = shutil.which(self.command)
        if executable is None:
            raise MCPError(
                f"MCP server '{self.name}' 無法啟動 "
                f"（command={self.command}）：找不到可執行檔"
            )
        try:
            self.process = subprocess.Popen(
                [executable] + self.args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.cwd,
                env=env,
                text=True,
                bufsize=1,
            )
        except (FileNotFoundError, OSError) as exc:
            raise MCPError(
                f"MCP server '{self.name}' 無法啟動 "
                f"（command={self.command}）：{exc}"
            )

        self._request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "pi-ai-assistant",
                "version": "1.0",
            },
        })
        self._notify("notifications/initialized", {})
        response = self._request("tools/list", {})
        for tool in response.get("result", {}).get("tools", []):
            name = tool.get("name")
            if name and (
                not self.allowed_tools
                or name in self.allowed_tools
            ):
                self.tools[name] = tool

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None

    def _request(self, method, params):
        if self.process is None:
            raise MCPError(f"MCP server '{self.name}' 尚未啟動")
        with self.lock:
            self.request_id += 1
            request_id = self.request_id
            message = json.dumps({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }, ensure_ascii=False)
            self.process.stdin.write(message + "\n")
            self.process.stdin.flush()

            deadline = __import__("time").monotonic() + self.timeout
            while True:
                if __import__("time").monotonic() > deadline:
                    raise MCPError(
                        f"MCP server '{self.name}' 呼叫 {method} 逾時 "
                        f"（{self.timeout:.1f} 秒）"
                    )
                line = self.process.stdout.readline()
                if not line:
                    error = ""
                    if self.process.stderr is not None:
                        error = self.process.stderr.read()
                    raise MCPError(
                        f"MCP server '{self.name}' 已結束："
                        f"{error or '無 stderr'}"
                    )
                data = json.loads(line)
                if data.get("id") != request_id:
                    continue
                if "error" in data:
                    raise MCPError(
                        f"MCP server '{self.name}' 回傳錯誤："
                        f"{data['error']}"
                    )
                return data

    def _notify(self, method, params):
        message = json.dumps({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }, ensure_ascii=False)
        self.process.stdin.write(message + "\n")
        self.process.stdin.flush()

    def call_tool(self, name, arguments):
        if name not in self.tools:
            raise MCPError(
                f"工具 '{name}' 未在 MCP server '{self.name}' 的 "
                "allowlist 中啟用"
            )
        response = self._request("tools/call", {
            "name": name,
            "arguments": arguments,
        })
        text = json.dumps(
            response.get("result", {}),
            ensure_ascii=False,
        )
        if len(text) > self.max_output:
            text = text[:self.max_output] + "\n[輸出已截斷]"
        return text


class MCPRuntime:
    def __init__(self, config_path=None):
        self.config_path = Path(
            config_path
            or os.getenv("MCP_CONFIG", "config/mcp.json")
        )
        self.servers = {}
        self.tools = {}

    def load(self):
        if not self.config_path.exists():
            return
        try:
            config = json.loads(
                self.config_path.read_text(encoding="utf-8")
            )
        except (json.JSONDecodeError, OSError) as exc:
            raise MCPError(f"MCP 設定載入失敗：{exc}")

        for name, server_config in config.get("mcpServers", {}).items():
            server = StdioMCPServer(name, server_config)
            self.servers[name] = server
            if not server.enabled:
                continue
            server.start()
            for tool_name, tool in server.tools.items():
                qualified_name = f"{name}.{tool_name}"
                self.tools[qualified_name] = (server, tool_name, tool)

    def close(self):
        for server in self.servers.values():
            server.close()

    def statuses(self):
        statuses = []
        for name, server in self.servers.items():
            statuses.append({
                "name": name,
                "enabled": server.enabled,
                "connected": (
                    server.process is not None
                    and server.process.poll() is None
                ),
                "tools": sorted(server.tools),
                "allowlist": sorted(server.allowed_tools),
                "require_confirmation": server.require_confirmation,
            })
        return statuses

    def set_enabled(self, name, enabled):
        server = self.servers.get(name)
        if server is None:
            raise MCPError(f"未知 MCP server：{name}")
        if server.enabled == enabled:
            return
        if not enabled:
            server.close()
            server.enabled = False
            for qualified_name in list(self.tools):
                if qualified_name.startswith(name + "."):
                    del self.tools[qualified_name]
        else:
            server.enabled = True
            server.start()
            for tool_name, tool in server.tools.items():
                qualified_name = f"{name}.{tool_name}"
                self.tools[qualified_name] = (
                    server,
                    tool_name,
                    tool,
                )
        self._save_enabled_state(name, enabled)

    def _save_enabled_state(self, name, enabled):
        if not self.config_path.exists():
            raise MCPError("MCP 設定檔不存在，無法保存啟用狀態")
        config = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )
        if name not in config.get("mcpServers", {}):
            raise MCPError(f"MCP 設定中不存在：{name}")
        config["mcpServers"][name]["enabled"] = enabled
        self.config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def tool_definitions(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": qualified_name,
                    "description": tool.get("description", ""),
                    "parameters": tool.get("inputSchema", {
                        "type": "object",
                        "properties": {},
                    }),
                },
            }
            for qualified_name, (_, _, tool)
            in self.tools.items()
        ]

    def call_tool(self, qualified_name, arguments, confirm=None):
        if qualified_name not in self.tools:
            raise MCPError(f"未啟用或未知工具：{qualified_name}")
        server, tool_name, _ = self.tools[qualified_name]
        if server.require_confirmation:
            approved = False
            if confirm is not None:
                approved = confirm(
                    qualified_name,
                    arguments,
                )
            if not approved:
                return "[工具呼叫未執行：使用者未確認]"
        return server.call_tool(tool_name, arguments)
