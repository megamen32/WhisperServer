import json
import unittest

import rpc
import schemas


def _caller(name, arguments):
    return {"content": [{"type": "text", "text": json.dumps({"name": name, "args": arguments})}]}


class DispatchTests(unittest.TestCase):
    def _dispatch(self, message):
        return rpc.dispatch(message, _caller, schemas.TOOL_SCHEMAS)

    def test_initialize_echoes_protocol_version(self):
        reply = self._dispatch(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-06-18", "capabilities": {}}}
        )
        self.assertEqual(reply["id"], 1)
        self.assertEqual(reply["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(reply["result"]["capabilities"], {"tools": {}})
        self.assertEqual(reply["result"]["serverInfo"]["name"], "stt-mcp")

    def test_initialize_default_version_when_absent(self):
        reply = self._dispatch({"jsonrpc": "2.0", "id": "a", "method": "initialize"})
        self.assertEqual(reply["result"]["protocolVersion"], rpc.DEFAULT_PROTOCOL)

    def test_notifications_get_no_reply(self):
        self.assertIsNone(self._dispatch({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertIsNone(self._dispatch({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                          "params": {"requestId": 3}}))

    def test_ping(self):
        self.assertEqual(self._dispatch({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
                         {"jsonrpc": "2.0", "id": 7, "result": {}})

    def test_tools_list_names_both_tools(self):
        reply = self._dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [tool["name"] for tool in reply["result"]["tools"]]
        self.assertEqual(names, ["transcribe", "transcribe_result"])
        for tool in reply["result"]["tools"]:
            self.assertIn("BezHands", tool["description"])
            self.assertIn("no api key is needed", tool["description"].lower())

    def test_tools_call_passes_name_and_arguments(self):
        reply = self._dispatch(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "transcribe", "arguments": {"source": "/a.wav"}}}
        )
        payload = json.loads(reply["result"]["content"][0]["text"])
        self.assertEqual(payload, {"name": "transcribe", "args": {"source": "/a.wav"}})

    def test_tools_call_rejects_unknown_tool_and_bad_arguments(self):
        unknown = self._dispatch({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                  "params": {"name": "nope"}})
        self.assertEqual(unknown["error"]["code"], rpc.INVALID_PARAMS)
        bad = self._dispatch({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                              "params": {"name": "transcribe", "arguments": [1]}})
        self.assertEqual(bad["error"]["code"], rpc.INVALID_PARAMS)

    def test_unknown_method_and_bad_shapes(self):
        self.assertEqual(self._dispatch({"jsonrpc": "2.0", "id": 9, "method": "x/y"})["error"]["code"],
                         rpc.METHOD_NOT_FOUND)
        self.assertEqual(self._dispatch({"jsonrpc": "2.0", "id": 9, "method": 4})["error"]["code"],
                         rpc.INVALID_REQUEST)
        self.assertEqual(self._dispatch(["not", "object"])["error"]["code"], rpc.INVALID_REQUEST)
        self.assertEqual(self._dispatch({"jsonrpc": "2.0", "id": 9, "method": "ping",
                                         "params": "x"})["error"]["code"], rpc.INVALID_PARAMS)

    def test_tool_result_marks_errors(self):
        result = rpc.tool_result({"error": "x"}, is_error=True)
        self.assertTrue(result["isError"])
        self.assertNotIn("isError", rpc.tool_result({"a": 1}))
        self.assertEqual(json.loads(rpc.tool_result({"a": "ж"})["content"][0]["text"]), {"a": "ж"})
