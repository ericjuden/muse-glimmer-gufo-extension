#!/usr/bin/env bash
# U2 step 4: `gufo serve decision` on loopback from an SDK-route module install of the lens branch
# (MUSE_MODULES=<store dir printed by tools/dev/sdk-install.sh>), one POST /v1/systemone for the last
# position over all 51 layers (top 10) and one for 8 positions; load time, request times, peak GTT.
# kit: max_s 1500, need_GiB 62 (measured peak GTT 61.5 GB). $1 = kit output dir.
set -uo pipefail
OUT=${1:?out dir}
# The lens payloads work on the lens checkout and its build (sibling directories of the kit's parent).
W0=$(cd "$(dirname "$0")/../.." && pwd)
export MUSE_EXT=${MUSE_EXT:-$W0/muse-glimmer-gufo-extension-lens} MUSE_BUILD=${MUSE_BUILD:-$W0/muse-glimmer-gufo-extension-lens.build}
. "$(dirname "$0")/_common.inc"
M=${MUSE_MODULES:-$(ls -dt "$W"/muse-glimmer-gufo-extension-lens.modules-* 2>/dev/null | head -1)}
PY=${MUSE_PY:-$W/venv/python/bin/python3}
GUFO=${GUFO_BIN:-$SDK/gufo-0.41.0/bin/gufo}
[ -d "$M/store" ] || { echo "no module store in '$M'" | tee "$OUT/not-ready.txt"; exit 3; }
record_env "$OUT"
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
start_gtt "$OUT"
export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
t0=$(date +%s.%N)
"$GUFO" serve decision --model "$MODEL" --muse-lens "$LENS" --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; kill $SAMP 2>/dev/null' EXIT
rc=1
"$PY" -I - "$PORT" "$OUT" "$t0" "$SP" <<'PYEOF'
import json, os, sys, time, urllib.error, urllib.request
port, out, t0, sp = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
base = f"http://127.0.0.1:{port}"
ready = False
for _ in range(1800):
    try:
        os.kill(sp, 0)
    except OSError:
        break
    try:
        urllib.request.urlopen(base + "/v1/models", timeout=2).read()
        ready = True
        break
    except urllib.error.HTTPError:
        ready = True   # the server answers (any HTTP status)
        break
    except Exception:
        time.sleep(1)
rec = {"ready": ready, "load_s": round(time.time() - t0, 1)}
def post(body):
    req = urllib.request.Request(base + "/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        data = urllib.request.urlopen(req, timeout=900).read()
        return 200, json.loads(data), round(time.time() - t, 3)
    except Exception as e:
        return getattr(e, "code", 0), str(e), round(time.time() - t, 3)
ok = ready
if ready:
    text = "The Eiffel Tower is located in the city of"
    s1, r1, t1 = post({"text": text, "layers": "all", "positions": "last", "top_k": 10})
    s2, r2, t2 = post({"text": text, "layers": [10, 30, 50], "positions": [0, 1, 2, 3, 4, 5, 6, 7], "top_k": 10})
    rec["last_all_layers"] = {"status": s1, "seconds": t1,
                              "rows": len(r1.get("readout", [])) if s1 == 200 else None}
    rec["eight_positions"] = {"status": s2, "seconds": t2,
                              "rows": len(r2.get("readout", [])) if s2 == 200 else None}
    for name, body in (("response-last-all-layers.json", r1), ("response-eight-positions.json", r2)):
        with open(os.path.join(out, name), "w") as f:
            json.dump(body, f, indent=1, ensure_ascii=False)
    if s1 == 200:
        rec["sample_top1"] = r1["readout"][-1]["top"][:3]
    ok = s1 == 200 and s2 == 200
json.dump(rec, open(os.path.join(out, "lens-requests.json"), "w"), indent=2)
sys.exit(0 if ok else 1)
PYEOF
rc=$?
kill $SP 2>/dev/null; wait $SP 2>/dev/null
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
exit $rc
