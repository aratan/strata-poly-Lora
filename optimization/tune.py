#!/usr/bin/env python3
"""Launch PolyStrata with temporary config variants, benchmark each, and record results."""
import argparse
import copy
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/victor/Documents/PolyStrata")
TERM = ROOT / "terminal"
OPT = ROOT / "optimization"
VENV_PY = TERM / ".venv" / "bin" / "python"
SERVER = TERM / "serve" / "server.py"
BACKUP = OPT / "backup"
PORT = 8081


def groups(args):
    out = []
    for a in args:
        a = str(a)
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out


def flat(gs):
    return [t for g in gs for t in g]


def set_flag(args, flag, value):
    gs = [g for g in groups(args) if g[0] != flag]
    if value is not None:
        if value == "":
            gs.append([flag])
        else:
            gs.append([flag] + shlex.split(str(value)))
    return flat(gs)


def apply_mods(base_args, mods):
    a = list(base_args)
    for flag, value in (mods or {}).items():
        a = set_flag(a, flag, value)
    return a


def stop_leftovers():
    subprocess.run(["systemctl", "--user", "stop", "polystrata.service"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    out = subprocess.run(["pgrep", "-af", str(TERM / "engine-poly" / "strata-poly")],
                         capture_output=True, text=True).stdout.strip()
    if out:
        for line in out.splitlines():
            pid = int(line.split()[0])
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(1)
        out = subprocess.run(["pgrep", "-af", str(TERM / "engine-poly" / "strata-poly")],
                             capture_output=True, text=True).stdout.strip()
        for line in out.splitlines():
            try:
                os.kill(int(line.split()[0]), signal.SIGKILL)
            except ProcessLookupError:
                pass
    out = subprocess.run(["pgrep", "-af", f"serve/server.py.*--port {PORT}"],
                         capture_output=True, text=True).stdout.strip()
    for line in out.splitlines():
        try:
            os.kill(int(line.split()[0]), signal.SIGTERM)
        except ProcessLookupError:
            pass
    time.sleep(0.3)


def wait_health(port, proc, log_path, timeout=240):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = "\n".join(Path(log_path).read_text(errors="replace").splitlines()[-40:])
            except Exception:
                pass
            raise RuntimeError(f"server exited rc={proc.returncode}\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                d = json.loads(r.read().decode())
            if d.get("loaded"):
                return d
        except Exception:
            pass
        time.sleep(0.5)
    tail = ""
    try:
        tail = "\n".join(Path(log_path).read_text(errors="replace").splitlines()[-40:])
    except Exception:
        pass
    raise RuntimeError(f"timeout waiting for health\n{tail}")


def log_excerpt(path):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except Exception:
        return []
    keys = ("loaded in", "experts outside VRAM", "token's experts", "post-cache VRAM audit",
            "MTP", "KV", "host-KV block cache", "attention cache is cut", "conversation cache sized",
            "draft", "screen", "ready for requests", "effective reserve", "free at the end")
    return [l for l in lines[-160:] if any(k in l for k in keys)]


def start_server(cfg, log_path, cfg_path, port):
    lf = open(log_path, "w")
    env = os.environ.copy()
    for k, v in (cfg.get("env") or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[str(k)] = str(v)
    cmd = [str(VENV_PY), str(SERVER), "--engine", "strata", "--config", str(cfg_path),
           "--port", str(port)]
    return lf, env, cmd


def run_trial(base_cfg, variant, bench_args, port, results_file):
    name = variant["name"]
    tmp_cfg_path = OPT / "tmp" / f"{base_cfg['_slug']}__{name}.json"
    server_log = OPT / "logs" / f"{base_cfg['_slug']}__{name}.server.log"
    cfg = copy.deepcopy(base_cfg)
    cfg.pop("_slug", None)
    args = apply_mods(base_cfg["_base_args"], variant.get("mods"))
    # per-trial copy of the expert profile so every variant starts from the same counts
    prof = base_cfg.get("_profile")
    if prof:
        prof_copy = OPT / "tmp" / f"{base_cfg['_slug']}__{name}.expert-profile.txt"
        shutil.copyfile(prof, prof_copy)
        args = set_flag(args, "--expert-profile", str(prof_copy))
    cfg["args"] = args
    cfg.pop("args_written", None)
    cfg.pop("user_args", None)
    cfg["switch_on_request"] = False
    cfg["log"] = str(server_log).replace(".server.log", ".engine.log")
    env = variant.get("env") or {}
    if env:
        cfg["env"] = dict(cfg.get("env") or {})
        cfg["env"].update(env)
    tmp_cfg_path.write_text(json.dumps(cfg, indent=2))

    print(f"\n=== {name}: {' '.join(args)}", flush=True)
    lf, child_env, cmd = start_server(cfg, server_log, tmp_cfg_path, port)
    t0 = time.time()
    proc = None
    try:
        proc = subprocess.Popen(cmd, cwd=str(TERM), stdout=lf, stderr=subprocess.STDOUT,
                                env=child_env, start_new_session=True)
        health = wait_health(port, proc, server_log)
        load_s = round(time.time() - t0, 1)
        print(f"loaded in {load_s}s: {health.get('model')}", flush=True)
        bench_cmd = [sys.executable, str(OPT / "bench.py"), "--label", name,
                     "--url", f"http://127.0.0.1:{port}", "--model", cfg.get("model_name", "")] + bench_args
        b = subprocess.run(bench_cmd, capture_output=True, text=True, timeout=900)
        print(b.stdout[-4000:], flush=True)
        if b.returncode != 0:
            print(b.stderr[-2000:], flush=True)
        summary = None
        for line in reversed(b.stdout.splitlines()):
            if line.startswith("RESUMEN "):
                summary = json.loads(line[len("RESUMEN "):])
                break
        excerpt = log_excerpt(cfg.get("log", server_log)) + log_excerpt(server_log)
        rec = {
            "variant": name,
            "mods": variant.get("mods"),
            "env": env,
            "args": args,
            "ok": b.returncode == 0 and summary is not None,
            "load_s": load_s,
            "summary": summary,
            "log": excerpt,
        }
    except Exception as e:
        rec = {
            "variant": name,
            "mods": variant.get("mods"),
            "env": env,
            "args": args,
            "ok": False,
            "error": str(e)[-3000:],
            "log": log_excerpt(cfg.get("log", server_log)) + log_excerpt(server_log),
        }
        print(f"FAILED {name}: {e}", flush=True)
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(0.5)
        lf.close()
        stop_leftovers()
    # save incrementally
    data = []
    if results_file.exists():
        try:
            data = json.loads(results_file.read_text())
        except Exception:
            data = []
    data.append(rec)
    results_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--warmup-gen", type=int, default=16)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--long-runs", type=int, default=0)
    ap.add_argument("--long-repeat", type=int, default=24)
    ap.add_argument("--long-gen", type=int, default=128)
    ap.add_argument("--only", default="")
    ap.add_argument("--keep-service-stopped", action="store_true")
    ap.add_argument("--start-service", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = TERM / cfg_path
    base_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    base_cfg["_slug"] = cfg_path.stem
    base_cfg["_base_args"] = list(base_cfg["args"])
    prof = None
    if "--expert-profile" in base_cfg["_base_args"]:
        i = base_cfg["_base_args"].index("--expert-profile")
        if i + 1 < len(base_cfg["_base_args"]):
            prof = base_cfg["_base_args"][i + 1]
    base_cfg["_profile"] = prof
    variants = json.loads(Path(args.variants).read_text())
    only = set(x for x in args.only.split(",") if x)
    bench_args = ["--runs", str(args.runs), "--warmup", str(args.warmup),
                  "--warmup-gen", str(args.warmup_gen), "--gen", str(args.gen)]
    if args.long_runs:
        bench_args += ["--long-runs", str(args.long_runs), "--long-repeat", str(args.long_repeat),
                       "--long-gen", str(args.long_gen)]
    out = Path(args.out)
    stop_leftovers()
    for v in variants:
        if only and v["name"] not in only:
            continue
        run_trial(base_cfg, v, bench_args, PORT, out)
    # ensure service state
    if args.start_service:
        subprocess.run(["systemctl", "--user", "start", "polystrata.service"], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
