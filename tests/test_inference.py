import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

from uldir.inference import MODEL, ensure_inference


class LocalInferenceTests(unittest.TestCase):
    def probe(self, name):
        def response(req, timeout):
            if isinstance(req, str):
                return io.BytesIO(json.dumps({"data": [{"id": MODEL, "max_model_len": 16384}]}).encode())
            payload = json.loads(req.data)
            self.assertEqual(payload["tool_choice"]["function"]["name"], "ready")
            decoded = {"choices": [{"message": {"tool_calls": [{"function": {"name": name, "arguments": "{}"}}]}}]}
            return io.BytesIO(json.dumps(decoded).encode())

        with (TemporaryDirectory() as path, patch("uldir.inference.urlopen", side_effect=response),
              patch("uldir.inference.subprocess.run",
                    side_effect=[CompletedProcess([], 0, "test GPU, 24576, driver\n"), CompletedProcess([], 0)]) as run):
            receipt = ensure_inference(path)
            self.assertEqual(run.call_args_list[1].kwargs["env"]["ULDIR_MODEL_CACHE"], str(Path(path).resolve() / "model-cache"))
            return receipt

    def test_verified_model_and_capability(self):
        self.assertEqual(self.probe("ready")["vram_mib"], 24576)

    def test_healthy_endpoint_with_wrong_tool_parser(self):
        with self.assertRaisesRegex(RuntimeError, "tool-call test"):
            self.probe("different")
