#!/usr/bin/env python3
"""Check the exact upstream base and the patched source file hashes."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit("usage: verify_source.py UPSTREAM_CHECKOUT")
tree = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parents[1]
record = json.loads((root / "results/source-provenance.json").read_text())
commit = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
if commit != record["base_commit"]:
    sys.exit(f"base mismatch: {commit}")
bad = []
for name, expected in record["gemma"]["files"].items():
    path = tree / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        bad.append(name)
if bad:
    sys.exit("missing or mismatched files:\n" + "\n".join(bad))
print(f"PASS: {len(record['gemma']['files'])} patched files match the recorded checkpoint.")
