"""Deterministic raw-trajectory splits; no model scores used for selection."""

import hashlib

import json

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()
