"""Queue an API-format workflow on the PC ComfyUI, log per-node timings, RAM/VRAM minima and outputs.

usage: run_bench.py <api.json> <label> [<patch.json>]
patch.json: {"<node id>": {"<input>": value, ...}, ...}   (applied on top of the api json)
Writes bench/results/<label>.json. RAM guard: POST /interrupt if ComfyUI free RAM < 2 GiB.
env: COMFY=host:port (default 127.0.0.1:8188); KEEP_CACHE=1 keeps ComfyUI's node cache (re-runs only changed nodes);
     OLLAMA=host:port also logs any Ollama model that loads during the run (another GPU user skews timings).
"""
import json, sys, time, uuid, threading, urllib.request, os
import websocket

HOST = os.environ.get("COMFY", "127.0.0.1:8188")
OLLAMA = os.environ.get("OLLAMA")  # optional
RAM_GUARD_GB = 2.0


def http(path, data=None, host=HOST, timeout=10):
    req = urllib.request.Request(f"http://{host}{path}", data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return json.loads(body) if body else None


def main():
    api_path, label = sys.argv[1], sys.argv[2]
    api = json.load(open(api_path))
    if len(sys.argv) > 3:
        for nid, inputs in json.load(open(sys.argv[3])).items():
            if inputs is None:
                api.pop(nid)
            elif "class_type" in inputs:
                api[nid] = inputs
            else:
                api[nid]["inputs"].update(inputs)
    for n in api.values():
        if n["class_type"] == "SaveGLB":
            n["inputs"]["filename_prefix"] = n["inputs"]["filename_prefix"].replace("3d/", f"3d/bench_{label}_")

    q = http("/queue")
    assert not q["queue_running"] and not q["queue_pending"], "ComfyUI queue not empty"
    if not os.environ.get("KEEP_CACHE"):
        http("/free", {"unload_models": True, "free_memory": True})  # also resets the node output cache
        time.sleep(3)

    cid = uuid.uuid4().hex
    ws = websocket.create_connection(f"ws://{HOST}/ws?clientId={cid}", timeout=30)
    pid = http("/prompt", {"prompt": api, "client_id": cid})["prompt_id"]
    t0 = time.time()
    log = {"label": label, "prompt_id": pid, "api": api_path, "start": time.strftime("%F %T"),
           "nodes": [], "ram_min_gb": 99, "vram_min_gb": 99, "ollama_seen": [], "guard_tripped": False}
    stop = threading.Event()

    def monitor():
        k = 0
        while not stop.is_set():
            try:
                s = http("/system_stats", timeout=5)
                ram = s["system"]["ram_free"] / 2**30
                vram = s["devices"][0]["vram_free"] / 2**30
                log["ram_min_gb"] = round(min(log["ram_min_gb"], ram), 2)
                log["vram_min_gb"] = round(min(log["vram_min_gb"], vram), 2)
                if ram < RAM_GUARD_GB and not log["guard_tripped"]:
                    log["guard_tripped"] = True
                    http("/interrupt", {})
                    print(f"!! RAM guard: {ram:.2f} GiB free -> interrupt", flush=True)
                if OLLAMA and k % 5 == 0:
                    m = [x["name"] for x in (http("/api/ps", host=OLLAMA, timeout=5) or {}).get("models", [])]
                    if m and m not in log["ollama_seen"]:
                        log["ollama_seen"].append(m)
                        print(f"!! Ollama loaded {m} during run", flush=True)
            except Exception as e:  # keep monitoring through transient errors
                print("monitor:", e, flush=True)
            k += 1
            stop.wait(2)

    threading.Thread(target=monitor, daemon=True).start()
    cur, cur_t = None, None
    status = "?"
    while True:
        try:
            msg = ws.recv()
        except websocket.WebSocketTimeoutException:
            continue
        if not isinstance(msg, str):
            continue
        m = json.loads(msg)
        d = m.get("data", {})
        if d.get("prompt_id") not in (None, pid):
            continue
        now = time.time()
        if m["type"] == "executing":
            if cur is not None:
                log["nodes"].append({"id": cur, "class": api[cur]["class_type"], "sec": round(now - cur_t, 1)})
                print(f"{now - t0:7.1f}s  done {cur:>3} {api[cur]['class_type']:<28} {now - cur_t:6.1f}s  "
                      f"ram_min {log['ram_min_gb']}  vram_min {log['vram_min_gb']}", flush=True)
            cur, cur_t = d.get("node"), now
            if cur is None:
                break
        elif m["type"] == "executed":
            log.setdefault("outputs", {})[d["node"]] = d.get("output")
        elif m["type"] in ("execution_error", "execution_interrupted"):
            status = m["type"]
            log["error"] = {k: d.get(k) for k in ("node_id", "node_type", "exception_message")}
            print("!!", m["type"], log["error"], flush=True)
            break
        elif m["type"] == "execution_success":
            status = "success"
    if status == "?":
        status = "success"
    stop.set()
    log["status"] = status
    log["total_sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)
    out = os.path.join(os.path.dirname(__file__), "results", f"{label}.json")
    json.dump(log, open(out, "w"), indent=1)
    print(f"== {label}: {status} in {log['total_sec']}s, RAM min {log['ram_min_gb']} GiB, "
          f"VRAM min {log['vram_min_gb']} GiB -> {os.path.relpath(out)}", flush=True)


if __name__ == "__main__":
    main()
