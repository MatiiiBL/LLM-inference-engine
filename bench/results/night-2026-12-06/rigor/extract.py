#!/usr/bin/env python3
"""extract.py KIND LOG -> prints one number (the metric) from a trial log.
KIND: op_prefill | op_decode (us, lower better), model_prefill | model_decode (tok/s),
paged (paged.decode.bs16 tok/s), cli (tok/s after the first token)."""
import json, re, sys
kind, path = sys.argv[1], sys.argv[2]
txt = open(path, errors="replace").read()
benches = [json.loads(l.split("BENCH ", 1)[1]) for l in txt.splitlines() if "BENCH {" in l]
name = {"op_prefill": "op.prefill.attention.ops", "op_decode": "op.decode.attention.ops",
        "model_prefill": "model.prefill", "model_decode": "model.decode",
        "paged": "paged.decode.bs16"}.get(kind)
if kind == "cli":
    m = re.findall(r"([0-9.]+) tok/s after that", txt)
    print(m[-1] if m else "nan")
else:
    v = [b["value"] for b in benches if b["name"] == name]
    print(v[-1] if v else "nan")
