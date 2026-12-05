import importlib.util
import ipaddress
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit


spec = importlib.util.spec_from_file_location(
    "verify_bot_release", Path(__file__).resolve().parents[1] / "verify-bot-release.py"
)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class OfflineSupervisorTests(unittest.TestCase):
    def test_boot_check_routes_profile_rest_to_loopback_before_launch(self):
        class LaunchIntercepted(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "nc2000-bot"
            target.touch()
            trace = verifier.TraceLog(Path(temp) / "trace.log")
            try:
                # Capture the real child environment before spawning; no bot or socket is needed.
                with patch.object(verifier, "MockDiscordGateway") as gateway, patch.object(
                    verifier.subprocess, "Popen", side_effect=LaunchIntercepted
                ) as launch:
                    gateway.return_value.url = "ws://127.0.0.1:43210"
                    with self.assertRaises(LaunchIntercepted):
                        verifier.check_supervisor_boot(target, {}, trace)
                    child_env = launch.call_args.kwargs["env"]
            finally:
                trace.close()

        api_base = child_env.get("NC2000_DISCORD_API_BASE")
        self.assertTrue(api_base, "mock READY would PATCH the default live Discord REST API")
        host = urlsplit(api_base).hostname
        self.assertTrue(
            host == "localhost" or (host is not None and ipaddress.ip_address(host).is_loopback),
            f"Discord REST endpoint is not loopback: {api_base}",
        )
