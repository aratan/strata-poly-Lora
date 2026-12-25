#!/usr/bin/env python3
"""Tune PolyStrata for long-context (about 121k tokens) decode speed.

Each trial starts the model with one variant of the flags, reads a fixed
~121k-token prompt of varied text (no n-gram repeats) and records prefill and
decode speed. The winner per model is saved back into the model config.

Usage:
  python3 ctx_tune.py --config strata-qwen4-ud-iq2_xs.json --variants variants_ctx_common.json
  python3 ctx_tune.py --apply     # copy winners from results_ctx_*.json into configs
"""
import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune import (TERM, OPT, groups, flat, set_flag, apply_mods,  # noqa: E402
                  stop_leftovers, wait_health, start_server, log_excerpt, PORT)

TARGET_TOKENS = 121000
GEN_TOKENS = 128

WORDS = (
    "agua ciclo vapor nube lluvia rio lago mar suelo roca aire viento clima monte valle "
    "bosque planta hoja raiz tallo flor fruto semilla animal ave pez insecto mamifero "
    "energia fuerza calor frio luz sombra tiempo hora dia noche mes ano estacion "
    "camino puente casa pueblo ciudad calle plaza mercado tienda puerta ventana techo "
    "mesa silla cama libro papel pluma tinta carta numero letra palabra frase texto "
    "persona nino mujer hombre familia amigo vecino viaje barco tren coche avion "
    "trabajo oficio taller fabrica maquina motor cable metal madera piedra arena vidrio "
    "color rojo azul verde blanco negro gris amarillo forma linea circulo cuadro curva "
    "medida peso altura fondo borde centro lado norte sur este oeste arriba abajo dentro"
).split()


def build_blocks(n, seed=7):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        sents = []
        for _ in range(22):
            nw = rnd.randint(9, 14)
            s = " ".join(rnd.choice(WORDS) for _ in range(nw))
            sents.append(s[0].upper() + s[1:] + ".")
        out.append(f"[bloque {i}] " + " ".join(sents))
    return "\n\n".join(out)


def chat(url, model, prompt, gen=GEN_TOKENS, key=""):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": gen,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.perf_counter()
    t_end = time.perf_counter()
    nt = usage.get("completion_tokens") or 0
    res = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": nt,
        "ttft_s": round((t_first or t_end) - t0, 2),
        "total_s": round(t_end - t0, 2),
        "prefill_tok_s": round(usage["prompt_tokens"] / (t_first - t0), 1)
        if usage.get("prompt_tokens") and t_first else None,
        "decode_tok_s": round((nt - 1) / (t_end - t_first), 1) if t_first and nt > 1 else None,
    }
    if timings:
        res["server"] = {k: timings.get(k) for k in
                         ("prompt_per_second", "predicted_per_second", "draft_n",
                          "draft_n_accepted") if k in timings}
    return res


def calibrate(url, model, max_context):
    """chars per token and tokens per block of the varied text."""
    block = build_blocks(6)
    r = chat(url, model, block, gen=1)
    pt = r.get("prompt_tokens") or 0
    if not pt:
        raise RuntimeError(f"no usage: {r}")
    return len(block) / pt, pt / 6.0


def build_target_prompt(tokens_per_block, target):
    n = max(4, int(round(target / tokens_per_block)))
    return build_blocks(n), n


def gpu_temp():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def cool_wait(limit=66, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = gpu_temp()
        if t is None or t <= limit:
            return t
        time.sleep(10)
    return gpu_temp()


def run_trial(base_cfg, variant, prompt, results_file, target):
    name = variant["name"]
    slug = base_cfg["_slug"]
    tmp_cfg = OPT / "tmp" / f"{slug}__ctx_{name}.json"
    server_log = OPT / "logs" / f"{slug}__ctx_{name}.server.log"
    cfg = {k: v for k, v in base_cfg.items() if not k.startswith("_")}
    args = apply_mods(base_cfg["_base_args"], variant.get("mods"))
    cfg["args"] = args
    cfg.pop("args_written", None)
    cfg.pop("user_args", None)
    cfg["switch_on_request"] = False
    cfg["log"] = str(server_log).replace(".server.log", ".engine.log")
    env = variant.get("env") or {}
    if env:
        cfg["env"] = dict(cfg.get("env") or {}, **env)
    tmp_cfg.write_text(json.dumps(cfg, indent=2))

    temp = cool_wait()
    print(f"\n=== {slug} / {name} (gpu {temp}C)", flush=True)
    lf, child_env, cmd = start_server(cfg, server_log, tmp_cfg, PORT)
    t0 = time.time()
    proc = None
    try:
        proc = subprocess.Popen(cmd, cwd=str(TERM), stdout=lf, stderr=subprocess.STDOUT,
                                env=child_env, start_new_session=True)
        health = wait_health(PORT, proc, server_log)
        load_s = round(time.time() - t0, 1)
        print(f"loaded in {load_s}s", flush=True)
        r = chat(f"http://127.0.0.1:{PORT}", cfg.get("model_name", ""), prompt)
        r["gpu_temp_start_c"] = temp
        r["gpu_temp_end_c"] = gpu_temp()
        print(f"result: {r}", flush=True)
        rec = {"model": slug, "variant": name, "mods": variant.get("mods"), "env": env,
               "args": args, "ok": bool(r.get("decode_tok_s")), "load_s": load_s,
               "result": r, "target": target,
               "log": log_excerpt(cfg.get("log", server_log)) + log_excerpt(server_log)}
    except Exception as e:
        print(f"FAILED {name}: {e}", flush=True)
        rec = {"model": slug, "variant": name, "mods": variant.get("mods"), "env": env,
               "args": args, "ok": False, "error": str(e)[-2000:],
               "log": log_excerpt(cfg.get("log", server_log)) + log_excerpt(server_log)}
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
    data = []
    if results_file.exists():
        try:
            data = json.loads(results_file.read_text())
        except Exception:
            data = []
    data.append(rec)
    results_file.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return rec


def max_context_of(base_args):
    if "--max-context" in base_args:
        return int(base_args[base_args.index("--max-context") + 1])
    return 8192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="")
    ap.add_argument("--variants", default="variants_ctx_common.json")
    ap.add_argument("--only", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--calib-only", action="store_true")
    ap.add_argument("--target", type=int, default=TARGET_TOKENS)
    args = ap.parse_args()

    if args.apply:
        return apply_best()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = TERM / cfg_path
    base = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    base["_slug"] = cfg_path.stem
    base["_base_args"] = list(base["args"])
    variants = json.loads(Path(args.variants).read_text())
    only = {x for x in args.only.split(",") if x}
    results_file = OPT / f"results_ctx_{base['_slug']}.json"
    maxctx = max_context_of(base["_base_args"])
    target = min(args.target, maxctx - 2048)

    stop_leftovers()
    # calibrate on the baseline config
    print("calibrating prompt size...", flush=True)
    lf, env, cmd = start_server(base, OPT / "logs" / f"{base['_slug']}__ctx_calib.server.log",
                                cfg_path, PORT)
    proc = subprocess.Popen(cmd, cwd=str(TERM), stdout=lf, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    try:
        wait_health(PORT, proc, OPT / "logs" / f"{base['_slug']}__ctx_calib.server.log")
        cpt, tpb = calibrate(f"http://127.0.0.1:{PORT}", base.get("model_name", ""), maxctx)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        lf.close()
        stop_leftovers()
    prompt, nblocks = build_target_prompt(tpb, target)
    print(f"calibration: {cpt:.2f} chars/token, {tpb:.1f} tokens/block, "
          f"{nblocks} blocks, {len(prompt)} chars", flush=True)
    if args.calib_only:
        return 0

    for v in variants:
        if only and v["name"] not in only:
            continue
        run_trial(base, v, prompt, results_file, target)

    print("\nSUMMARY", flush=True)
    rows = json.loads(results_file.read_text())
    for r in rows:
        res = r.get("result") or {}
        print(f"  {r['variant']:22s} ok={r['ok']!s:5s} "
              f"decode={res.get('decode_tok_s')} prefill={res.get('prefill_tok_s')} "
              f"ttft={res.get('ttft_s')}", flush=True)
    return 0


def apply_best():
    best_file = OPT / "best_ctx.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for slug, info in best.items():
        cfg_path = TERM / f"{slug}.json"
        if not cfg_path.exists():
            print(f"missing {cfg_path}")
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        backup = cfg_path.with_suffix(f".json.bak-{stamp}")
        backup.write_text(cfg_path.read_text(encoding="utf-8-sig"))
        cfg["args"] = info["args"]
        cfg["args_written"] = info["args"]
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        print(f"{slug}: applied {info['variant']} (decode {info['decode_tok_s']} tok/s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
