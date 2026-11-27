"""Check the original M7 manifest, allowing explicitly documented release metadata edits."""
import hashlib
import json
from robustnav.webapp import ROOT, catalog, research

ALLOWED_METADATA = {".gitignore", "README.md"}


def main():
    expected = json.loads((ROOT / "reports/web/frozen_sha256.json").read_text())
    allowed_changes = []
    failures = []
    for path, original in expected.items():
        file = ROOT / path
        if not file.is_file():
            failures.append({"path": path, "reason": "missing"})
            continue
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != original:
            entry = {"path": path, "original_sha256": original, "current_sha256": actual}
            if path in ALLOWED_METADATA:
                allowed_changes.append(entry)
            else:
                failures.append(entry)
    for path in sorted(ALLOWED_METADATA):
        if not (ROOT / path).is_file() and path not in expected:
            failures.append({"path": path, "reason": "missing release metadata"})
    print(json.dumps({"checkpoint_files": len(expected), "intentional_metadata_changes": allowed_changes, "unexpected_changes": failures}, indent=2))
    if failures:
        raise SystemExit("RELEASE AUDIT FAILED: unexpected checkpoint changes")
    data = research()
    groups = ("standard", "advanced", "crossed")
    if len(catalog()) != 90 or len(data["figures"]) != 26:
        raise SystemExit("RELEASE AUDIT FAILED: map or figure count mismatch")
    if [data[k]["episodes"] for k in groups] != [1080, 3600, 2160]:
        raise SystemExit("RELEASE AUDIT FAILED: episode totals mismatch")
    if any(sum(r["n"] for r in data[k]["rows"]) != data[k]["episodes"] for k in groups):
        raise SystemExit("RELEASE AUDIT FAILED: episode rows mismatch")
    print("RELEASE AUDIT PASSED: 90 maps, 26 figures, 4,680 primary + 2,160 audit episodes")


if __name__ == "__main__":
    main()
