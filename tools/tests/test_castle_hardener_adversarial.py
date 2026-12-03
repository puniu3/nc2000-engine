import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("castle_hardener", Path(__file__).resolve().parents[1] / "castle-auto-hardener.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RedactionTests(unittest.TestCase):
    def test_html_form_password_is_redacted(self):
        html = '<input type="hidden" name="PASS" value="synthetic-secret">'
        self.assertNotIn("synthetic-secret", module.redact_pass(html))

    def test_json_password_is_redacted(self):
        detail = '{"PASS": "synthetic-secret"}'
        self.assertNotIn("synthetic-secret", module.redact_pass(detail))


if __name__ == "__main__":
    unittest.main()
