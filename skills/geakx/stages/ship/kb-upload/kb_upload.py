#!/usr/bin/env python3
"""Publish a campaign's best result to the GEAK KB store under a fixed key.

    kb_upload.py upload --bundle DIR [--apply]   # dry run unless --apply
    kb_upload.py fetch  --key KEY --out DIR      # download and unpack the champion bundle

Stdlib only. GEAK_KB_STORE_URL / GEAK_KB_STORE_TOKEN come from the environment.
See SKILL.md for the bundle layout.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import urllib.error
import urllib.parse
import urllib.request

BUNDLE = "bundle.tar.gz"


def _seg(value):
    # '_' separates key fields, so any other character outside [a-z0-9.-] becomes '-'.
    return re.sub(r"[^a-z0-9.-]+", "-", str(value).lower()).strip("-")


POINT = ("tp", "ep", "dp", "conc")


def make_key(meta):
    # One key per stock serving point: tp/ep/dp/conc plus at most the draft method and its
    # steps (e.g. "mtp": 2). Other knobs belong in kb.json and launch/, not in the key.
    cfg = meta["config"]
    if not isinstance(cfg, dict) or not set(POINT) <= set(cfg):
        raise SystemExit("kb.json config must be one object with %s; upload each point separately"
                         % "/".join(POINT))
    spec = sorted(set(cfg) - set(POINT))
    if len(spec) > 1 or (spec and not re.fullmatch(r"[a-z0-9]+", spec[0])):
        raise SystemExit("config beyond %s may only be one draft method such as mtp: %s"
                         % ("/".join(POINT), spec))
    config = "-".join(_seg(k) + _seg(cfg[k]) for k in POINT + tuple(spec))
    fields = [meta["workload"], meta["docker_image"], meta["framework"], meta["harness"]]
    return "geak_v5_" + "_".join(map(_seg, fields)) + "_" + config


def pack(bundle):
    """Deterministic tar.gz of the bundle: same bytes in, same sha256 out."""
    def norm(info):
        if info.issym():
            raise SystemExit("symlink in bundle (copy the real file): " + info.name)
        info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
        return info
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        tar.add(bundle, arcname=".", filter=norm)
    return out.getvalue()


def call(method, path, payload=None):
    req = urllib.request.Request(
        os.environ["GEAK_KB_STORE_URL"].rstrip("/") + urllib.parse.quote(path, safe="/:"),
        method=method, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + os.environ["GEAK_KB_STORE_TOKEN"],
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read() or "null")
    except urllib.error.HTTPError as e:
        if method == "GET" and e.code == 404:
            return None
        raise SystemExit("%s %s -> HTTP %s: %s" % (method, path, e.code, e.read()[:500]))


def champion(cid):
    return ((call("GET", "/v1/kb/%s/sessions" % cid) or {}).get("champion") or {})


def upload(a):
    meta = json.load(open(os.path.join(a.bundle, "kb.json")))
    if not os.path.isfile(os.path.join(a.bundle, "REPRODUCE.md")):
        raise SystemExit("bundle is missing REPRODUCE.md")
    best, key = meta["best_tok_s"], make_key(meta)
    cid = "geak:" + key
    blob = pack(a.bundle)
    sha = hashlib.sha256(blob).hexdigest()
    sid = "s-" + sha[:16]
    knowledge = dict(meta, key=key, bundle=BUNDLE, bundle_sha256=sha, bundle_bytes=len(blob),
                     speedup=round(best / meta["baseline_tok_s"], 4))
    print(json.dumps({"canonical_id": cid, "session_id": sid, "bytes": len(blob),
                      "speedup": knowledge["speedup"], "applied": a.apply}))
    if not a.apply:
        return
    base = "/v1/kb/%s/sessions/%s" % (cid, sid)
    entry = {"path": BUNDLE, "sha256": sha, "size": len(blob), "kind": "bundle", "meta": {}}
    for u in call("POST", base + "/files:grant", {"files": [entry]}).get("uploads") or []:
        if u.get("upload_url") and not u.get("skip"):
            urllib.request.urlopen(urllib.request.Request(
                u["upload_url"], data=blob, method="PUT",
                headers={"Content-Type": "application/octet-stream", "x-amz-meta-sha256": sha}),
                timeout=600).close()
    call("POST", base + "/files:commit", {"files": [entry], "verify": True})
    call("POST", "/v1/kb/" + cid, {"knowledge": knowledge, "mode": "replace", "session_id": sid})
    # Same key means same stock config, so the champion is the highest absolute throughput.
    champ = champion(cid)
    if champ.get("session_id") != sid and float(champ.get("value") or 0) < best:
        call("POST", "/v1/kb/%s/champion" % cid, {"session_id": sid, "metric": "throughput", "value": best})
        champ = {"session_id": sid}
    print(json.dumps({"uploaded": cid, "session_id": sid, "champion": champ.get("session_id") == sid}))


def fetch(a):
    cid = a.key if a.key.startswith("geak:") else "geak:" + a.key
    sid = champion(cid).get("session_id")
    if not sid:
        raise SystemExit("no champion under " + cid)
    files = call("GET", "/v1/kb/%s/sessions/%s/files" % (cid, sid))["files"]
    entry = next(f for f in files if f["path"] == BUNDLE)
    with urllib.request.urlopen(entry["download_url"], timeout=600) as r:
        blob = r.read()
    if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
        raise SystemExit("sha256 mismatch on download")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(a.out, filter="data")
    print(json.dumps({"canonical_id": cid, "session_id": sid, "out": a.out}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--bundle", required=True)
    u.add_argument("--apply", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("--key", required=True)
    f.add_argument("--out", required=True)
    a = p.parse_args()
    upload(a) if a.cmd == "upload" else fetch(a)
