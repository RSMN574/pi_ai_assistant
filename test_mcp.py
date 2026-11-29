import json
import tempfile
import unittest
from pathlib import Path

import llm
from mcp_runtime import MCPError, MCPRuntime, StdioMCPServer
from skills import build_skill_prompt, load_skills


class MCPConfigTests(unittest.TestCase):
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
