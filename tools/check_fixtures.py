#!/usr/bin/env python3
"""Verify frozen fixtures against fixtures/MANIFEST.sha256 (suite tolerances are frozen per version)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SRC, sha256  # noqa: E402

bad = 0
for line in open(os.path.join(SRC, "fixtures", "MANIFEST.sha256")):
    digest, name = line.split()
    got = sha256(os.path.join(SRC, "fixtures", name))
    ok = got == digest
    bad += not ok
    print(("ok   " if ok else "FAIL ") + name)
sys.exit(1 if bad else 0)
