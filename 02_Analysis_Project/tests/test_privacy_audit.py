import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from privacy_audit import audit_repository  # noqa: E402


class PrivacyAuditTests(unittest.TestCase):
    def test_public_repository_has_no_sensitive_markers(self):
        findings = audit_repository(REPO_ROOT)
        self.assertEqual(findings, [])

    def test_audit_detects_identity_in_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = "Chan Hui" + " Man"
            (root / "public-note.md").write_text(marker, encoding="utf-8")
            findings = audit_repository(root)
            self.assertTrue(any(item["marker"] == "personal name" for item in findings))

    def test_audit_detects_identity_in_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = "23087426" + "D"
            (root / f"report-{marker}.md").write_text("Research", encoding="utf-8")
            findings = audit_repository(root)
            self.assertTrue(any(item["location"] == "filename" for item in findings))

    def test_audit_detects_assistant_handover_instructions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marker = "Suggested first" + " message"
            (root / "handover.md").write_text(marker, encoding="utf-8")
            findings = audit_repository(root)
            self.assertTrue(any("assistant" in item["marker"] for item in findings))


if __name__ == "__main__":
    unittest.main()
