"""Weight sync, Path A ("checkpoint relay"): a sidecar in the vLLM pod.

The trainer uploads each new LoRA adapter to S3 under agentic/policy/vNNNN/ and
then calls POST :8001/sync {"version": N} on this sidecar. The sidecar:
  1. downloads the adapter into a volume it shares with the vLLM container
  2. asks vLLM to load it under the name policy-vNNNN (vLLM's runtime LoRA API)
  3. unloads the adapter from two versions ago, so GPU memory stays flat
and answers with how long that took. Sandboxes then request model=policy-vNNNN.
"""
import json
import os
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import boto3

BUCKET = os.environ["BUCKET"]
ADAPTERS = Path("/adapters")
VLLM = "http://127.0.0.1:8000"
s3 = boto3.client("s3")


def vllm_post(path, body):
    req = urllib.request.Request(VLLM + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def sync(version):
    t0 = time.time()
    name = f"policy-v{version:04d}"
    local = ADAPTERS / name
    local.mkdir(parents=True, exist_ok=True)
    prefix = f"agentic/policy/v{version:04d}/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for o in page.get("Contents", []):
            s3.download_file(BUCKET, o["Key"], str(local / o["Key"][len(prefix):]))
    t_download = time.time() - t0
    # load_inplace: loading the same name twice (a restarted trainer) replaces it
    msg = vllm_post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(local),
                                              "load_inplace": True})
    old = f"policy-v{version - 2:04d}"
    if version > 2:
        try:
            vllm_post("/v1/unload_lora_adapter", {"lora_name": old})
        except Exception as e:
            print("unload failed (ignored):", e, flush=True)
    out = {"model": name, "download_s": round(t_download, 2), "total_s": round(time.time() - t0, 2),
           "vllm": msg}
    print("[sync]", out, flush=True)
    return out


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            out, code = sync(int(body["version"])), 200
        except Exception as e:
            detail = e.read().decode()[:500] if hasattr(e, "read") else ""
            out, code = {"error": f"{type(e).__name__}: {e} {detail}"}, 500
            print("[sync] FAILED", out, flush=True)
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 8001), Handler).serve_forever()
