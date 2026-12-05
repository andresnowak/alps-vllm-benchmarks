from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_proxy() -> types.ModuleType:
    # Stand-ins for the proxy's server dependencies, which the test environment lacks.
    fake = {name: mock.MagicMock() for name in ("httpx", "fastapi", "fastapi.responses")}
    with mock.patch.dict(sys.modules, fake):
        spec = importlib.util.spec_from_file_location("mooncake_connector_proxy", ROOT / "tools/vllm-proxy/mooncake_connector_proxy.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class PrefillRequestTests(unittest.TestCase):
    def test_the_prefill_copy_asks_one_token_and_drops_min_tokens(self) -> None:
        proxy = load_proxy()
        sent = {}

        class Response:
            def raise_for_status(self) -> None:
                pass

            async def aclose(self) -> None:
                pass

        class Client:
            async def post(self, endpoint: str, json: dict, headers: dict) -> Response:
                sent.update(json)
                return Response()

        request = {"prompt": "x", "max_tokens": 300, "min_tokens": 300, "stream": True, "stream_options": {}}
        asyncio.run(proxy.send_request_to_service({"client": Client()}, 0, "/v1/completions", request, "r1"))
        self.assertEqual(sent["max_tokens"], 1)
        self.assertNotIn("min_tokens", sent)  # vLLM rejects min_tokens > max_tokens with HTTP 400
        self.assertNotIn("stream_options", sent)
        self.assertEqual(request["min_tokens"], 300)  # the decode copy keeps it


if __name__ == "__main__":
    unittest.main()
