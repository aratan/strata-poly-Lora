#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible PolyStrata endpoint (short + optional long prompt)."""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

TEXTO = (
    "El ciclo del agua describe el movimiento continuo del agua entre la superficie de la Tierra y la atmosfera. "
    "El Sol calienta el agua de oceanos, lagos y rios y la convierte en vapor que sube a la atmosfera. "
    "Al enfriarse, el vapor se condensa en pequenas gotas que forman las nubes. Cuando las gotas crecen y pesan "
    "demasiado, caen como lluvia, nieve o granizo. Parte del agua que cae se filtra en el suelo y alimenta acuiferos "
    "subterraneos; otra parte escurre por la superficie hasta rios y lagos, y el resto vuelve al mar. "
    "Las plantas tambien devuelven agua al aire mediante la transpiracion, y la nieve y el hielo de las montanas "
    "almacenan agua durante meses antes de liberarla en primavera. El ciclo no tiene principio ni fin, pero su ritmo "
    "depende del clima: en zonas aridas el agua tarda mucho mas en completar el recorrido, mientras que en zonas "
    "humedas el proceso es rapido y constante. Los seres vivos dependen de este ciclo para beber, cultivar alimentos "
    "y mantener los ecosistemas que habitan."
)
INSTRUCCION = (
    "Resume el texto anterior en un parrafo nuevo de unas 180 palabras, con tus propias palabras y sin copiar frases."
)


def gpu_sample():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        p = [x.strip() for x in out[0].split(",")]
        return {"temp": float(p[0]), "vram_mib": float(p[1]), "power_w": float(p[2]), "util": float(p[3])}
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            s = gpu_sample()
            if s:
                s["t"] = time.time()
                self.samples.append(s)
            self.stop_ev.wait(0.5)


def run_once(url, key, model, prompt, gen):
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
    chunks = 0
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=600) as r:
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
                delta = ch[0].get("delta") or {}
                c = delta.get("content") or delta.get("reasoning_content") or ""
                if c:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    t_end = time.perf_counter()
    nt = usage.get("completion_tokens") or chunks
    pt = usage.get("prompt_tokens")
    res = {
        "chunks": chunks,
        "completion_tokens": nt,
        "prompt_tokens": pt,
        "ttft_s": round((t_first or t_end) - t0, 3),
        "total_s": round(t_end - t0, 3),
    }
    if t_first and nt > 1 and t_end > t_first:
        res["decode_tok_s"] = round((nt - 1) / (t_end - t_first), 1)
    else:
        res["decode_tok_s"] = None
    if pt and t_first:
        res["prefill_tok_s"] = round(pt / (t_first - t0), 1)
    if timings:
        res["server_timings"] = {k: timings.get(k) for k in
                                 ("prompt_per_second", "predicted_per_second", "predicted_n", "draft_n", "draft_n_accepted")
                                 if k in timings}
    return res


def summarize(runs):
    dec = [r["decode_tok_s"] for r in runs if r.get("decode_tok_s")]
    pre = [r["prefill_tok_s"] for r in runs if r.get("prefill_tok_s")]
    ttft = [r["ttft_s"] for r in runs]
    return {
        "decode_tok_s_median": round(statistics.median(dec), 1) if dec else None,
        "decode_tok_s_all": dec,
        "prefill_tok_s_median": round(statistics.median(pre), 1) if pre else None,
        "prefill_tok_s_all": pre,
        "ttft_s_median": round(statistics.median(ttft), 2) if ttft else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", default="")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--warmup-gen", type=int, default=16)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--long-runs", type=int, default=0)
    ap.add_argument("--long-repeat", type=int, default=24)
    ap.add_argument("--long-gen", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sampler = Sampler()
    sampler.start()
    short_runs = []
    long_runs = []
    try:
        for i in range(args.warmup):
            prompt = f"[calentamiento {i + 1}]\n{TEXTO}\n\n{INSTRUCCION}"
            w = run_once(args.url, args.key, args.model, prompt, args.warmup_gen)
            print(f"warmup: {w['total_s']}s", flush=True)
        for i in range(args.runs):
            prompt = f"[intento {i + 1}]\n{TEXTO}\n\n{INSTRUCCION}"
            r = run_once(args.url, args.key, args.model, prompt, args.gen)
            print(f"short {i + 1}: {r}", flush=True)
            short_runs.append(r)
        if args.long_runs:
            for i in range(args.long_runs):
                body = (TEXTO + "\n\n") * args.long_repeat
                prompt = f"[largo {i + 1}]\n{body}{INSTRUCCION}"
                r = run_once(args.url, args.key, args.model, prompt, args.long_gen)
                print(f"long {i + 1}: {r}", flush=True)
                long_runs.append(r)
    finally:
        sampler.stop_ev.set()
        sampler.join(timeout=2)

    temps = [s["temp"] for s in sampler.samples]
    vrams = [s["vram_mib"] for s in sampler.samples]
    powers = [s["power_w"] for s in sampler.samples]
    summary = {
        "label": args.label,
        "model": args.model,
        "short": summarize(short_runs) if short_runs else {},
        "short_runs": short_runs,
        "gpu_temp_max_c": max(temps) if temps else None,
        "gpu_temp_avg_c": round(sum(temps) / len(temps), 1) if temps else None,
        "gpu_vram_max_mib": max(vrams) if vrams else None,
        "gpu_power_max_w": max(powers) if powers else None,
    }
    if long_runs:
        summary["long"] = summarize(long_runs)
        summary["long_runs"] = long_runs
        summary["long_prompt_tokens"] = long_runs[0].get("prompt_tokens")
    print("RESUMEN " + json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
