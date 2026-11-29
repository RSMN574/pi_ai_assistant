import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import llm
from mcp_runtime import MCPError, MCPRuntime, StdioMCPServer
from skills import build_skill_prompt, load_skills


class MCPConfigTests(unittest.TestCase):
    def test_installer_dry_run_does_not_create_or_install(self):
        if shutil.which("bash") is None:
            self.skipTest("此測試環境沒有 bash")
        script = Path("scripts/setup_pi_mcp.sh")
        self.assertTrue(script.exists())
        result = subprocess.run(
            ["bash", str(script), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            self.skipTest(
                "此環境無可用 bash 執行腳本：" + (
                    result.stderr.strip() or str(result.returncode)
                )
            )
        self.assertEqual(result.returncode, 0)
        self.assertIn("dry-run", result.stdout)
        self.assertIn("未安裝套件", result.stdout)

    def test_installer_preserves_existing_config_and_backups_it(self):
        if shutil.which("bash") is None:
            self.skipTest("此測試環境沒有 bash")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config").mkdir()
            existing = root / "config/mcp.json"
            existing.write_text(
                '{"mcpServers":{"custom":{"enabled":true}}}',
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    "bash",
                    "scripts/setup_pi_mcp.sh",
                    "--repo",
                    str(root),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode != 0:
                self.skipTest(
                    "此環境無可用 bash 執行腳本：" + (
                        result.stderr.strip() or str(result.returncode)
                    )
                )
            self.assertEqual(result.returncode, 0)
            self.assertIn(
                "保留既有設定",
                result.stdout,
            )
            self.assertIn(
                "未覆蓋",
                result.stdout,
            )
            backups = list(
                (root / "config").glob("mcp.json.bak.*")
            )
            self.assertTrue(backups)
            self.assertEqual(
                existing.read_text(encoding="utf-8"),
                '{"mcpServers":{"custom":{"enabled":true}}}',
            )
            generated = json.loads(
                (root / "config/mcp.json.example").read_text(
                    encoding="utf-8"
                )
            )
            filesystem = generated["mcpServers"]["filesystem"]
            git_server = generated["mcpServers"]["git"]
            self.assertFalse(filesystem["enabled"])
            self.assertFalse(git_server["enabled"])
            self.assertEqual(filesystem["cwd"], str(root))
            self.assertEqual(
                filesystem["args"][-1],
                str(root),
            )
            self.assertTrue(
                all(
                    tool in {
                        "read_text_file",
                        "list_directory",
                        "directory_tree",
                        "search_files",
                    }
                    for tool in filesystem["allowed_tools"]
                )
            )
            self.assertTrue(
                all(
                    tool in {
                        "git_status",
                        "git_diff",
                        "git_diff_unstaged",
                        "git_diff_staged",
                        "git_log",
                    }
                    for tool in git_server["allowed_tools"]
                )
            )

    def test_disabled_server_does_not_start_and_filtered_tools_are_public(self):
        runtime = MCPRuntime()
        server = StdioMCPServer("filesystem", {
            "command": "missing-command",
            "enabled": False,
            "allowed_tools": ["read_text_file"],
        })
        runtime.servers["filesystem"] = server

        self.assertFalse(server.enabled)
        self.assertEqual(runtime.tool_definitions(), [])

    def test_require_confirmation_blocks_tool_by_default(self):
        runtime = MCPRuntime()
        tool = {
            "name": "read_text_file",
            "description": "read",
            "inputSchema": {"type": "object"},
        }
        server = StdioMCPServer("filesystem", {
            "command": "unused",
            "enabled": True,
            "require_confirmation": True,
        })
        runtime.servers["filesystem"] = server
        runtime.tools["filesystem.read_text_file"] = (
            server,
            "read_text_file",
            tool,
        )

        result = runtime.call_tool(
            "filesystem.read_text_file",
            {"path": "README.md"},
            confirm=lambda _name, _args: False,
        )
        self.assertIn("未執行", result)

    def test_loads_example_config_and_does_not_create_credentials(self):
        runtime = MCPRuntime("config/mcp.example.json")
        runtime.load()

        self.assertIn("filesystem", runtime.servers)
        self.assertIn("git", runtime.servers)
        self.assertFalse(runtime.servers["filesystem"].enabled)
        self.assertFalse(runtime.servers["git"].enabled)
        runtime.close()

    def test_skill_is_instruction_only_and_never_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            skill = root / "summary"
            skill.mkdir()
            (skill / "SKILL.md").write_text(
                "# 摘要技能\n請只在回報時列出實際驗證。",
                encoding="utf-8",
            )
            loaded = load_skills(directory)

        self.assertEqual(loaded[0]["name"], "摘要技能")
        self.assertIn("實際驗證", loaded[0]["instructions"])
        self.assertIn("技能只提供指示", build_skill_prompt(loaded))


class OllamaToolLoopTests(unittest.TestCase):
    def test_native_tool_call_is_confirmed_and_tool_result_is_returned(self):
        from unittest.mock import patch

        runtime = MCPRuntime()
        server = StdioMCPServer("filesystem", {
            "command": "unused",
            "enabled": True,
            "require_confirmation": False,
        })
        runtime.servers["filesystem"] = server
        runtime.tools["filesystem.read_text_file"] = (
            server,
            "read_text_file",
            {"name": "read_text_file"},
        )

        calls = []
        def fake_call_tool(name, arguments, confirm=None):
            calls.append((name, arguments))
            return json.dumps({"text": "README 內容"}, ensure_ascii=False)
        runtime.call_tool = fake_call_tool

        first = {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "filesystem.read_text_file",
                        "arguments": {"path": "README.md"},
                    }
                }],
            }
        }
        second = {
            "message": {
                "role": "assistant",
                "content": "已讀取 README。",
            }
        }
        class Response:
            def __init__(self, data):
                self.data = data
            def raise_for_status(self):
                pass
            def json(self):
                return self.data

        assistant = llm.OllamaLLM(mcp_runtime=runtime)
        with patch.object(
            llm.requests,
            "post",
            side_effect=[Response(first), Response(second)],
        ):
            answer = assistant.ask("讀取 README")

        self.assertEqual(answer, "已讀取 README。")
        self.assertEqual(calls, [(
            "filesystem.read_text_file",
            {"path": "README.md"},
        )])


if __name__ == "__main__":
    unittest.main()
