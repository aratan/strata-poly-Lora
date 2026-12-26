# Ajuste a contexto largo (~118k tokens)

Medido el 2026-12-26 con `Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS`
(`terminal/strata-qwen4-swift-qwen4-35b-a3b-uncensored-heretic-gsq-rco-iq3_xxs.json`),
GPU RTX 4060 Laptop 8 GiB, RAM 30 GB, `--kv q8_0 --kv-block-cache`.

Método: un prompt de ~118.000–119.000 tokens (relleno técnico + "Resume en una frase"),
temperatura 0, seed 42, 2 corridas por configuración con textos distintos. Cada corrida
reinicia el motor. `prefill` y `decode` salen de `timings` del servidor; `muro` es el
tiempo total de la petición. El decode varía ±10 tok/s entre corridas: solo cuentan las
diferencias de prefill, que son estables.

## Resultado

| configuración | prefill tok/s | muro (s) | decode tok/s | veredicto |
|---|---|---|---|---|
| base: bias 0.5 desde rank 2 | 1450–1470 | 83–84 | 47–58 | referencia |
| base + `--prompt-batch 2048` | 1558–1564 | 78–79 | 45–65 | **mejor: +7 %** |
| + `--prefill-skip-weight 0.2` | 1686–1728 | 70–74 | 40–65 | **mejor: +8 % más** |
| `--prefill-skip-weight 0.5` | 1673–1694 | 71–73 | 47–55 | sin más ganancia |
| `--mtp-window 6` | 1565–1573 | 77 | 50 | sin cambio |
| `--mtp-window 7` | 1565–1567 | 77–78 | 39–45 | sin cambio |
| `--cache-bias 0.7` desde rank 2 | 1401–1414 | 86–87 | 50–55 | ruido |
| `--cache-bias 0.5` desde rank 1 | 1390–1417 | 86–88 | 46–49 | ruido |
| `--cache-bias 0.35` (1 corrida) | 1396 | 87 | 43 | ruido |
| `--kv q4_0` | 1256–1349 | 90–97 | 47–49 | peor: toca calidad |
| `--expert-swaps 128` | 1262–1350 | 90–97 | 49–51 | sin cambio |
| `--threads 20` | 1454–1455 | 84–85 | 48–53 | sin cambio |
| `--stage-mib 512` | 1455–1457 | 83–84 | 51–55 | sin cambio |
| `--vram-pool` (+ batch 2048) | 1550–1559 | 78–79 | 54–66 | igual que batch solo |
| `--basinkv` (hot fp16) | 707 | 170 | 44 | peor: prefill a la mitad |
| `--basinkv --basinkv-hot-quant q8_0` | 706 | 169 | 46 | peor |
| `--basinkv --basinkv-kv-quant wht_int4` | 735 | 163 | 43 | peor |
| `--kv-block-cache 8192` | — | — | — | no arranca: sin VRAM |

## Configuración recomendada

```
--max-context 131072 --kv q8_0 --kv-block-cache --kv-block-stage-above 0
--cache-bias 0.5 --cache-bias-from-rank 2
--prompt-batch 2048
--prefill-skip-weight 0.2
```

Ganancia frente a la base: prefill 1460 → ~1700 tok/s (+16 %), lectura de 118k de
83 s a 71–73 s. El decode no cambia.

## Comprobación de calidad con `--prefill-skip-weight 0.2`

El flag poda expertos fríos solo durante la lectura del prompt, así que se probó el
recuerdo a contexto largo: un código único (`QX-4471`) colocado al 20 % de un prompt de
118k, preguntado al final. Base 2/2 aciertos, con el flag 2/2 aciertos.

Además, contra el servidor con el flag activo: `tool_search` → `search_docs`,
`tool_python` → `run_python`, `pyexec` devuelve bloque de código y español correcto.

## Límites que quedan

- El KV de 118k no cabe en VRAM (~12 GB); se lee de RAM. El decode queda en 45–65 tok/s.
- VRAM al 90 % (7.366 de 8.188 MiB); no caben más expertos ni más bloques KV.
- `--kv-block-cache 8192` no arranca por falta de VRAM.

## Reproducir

```bash
# prompt de ~118k tokens (relleno + pregunta), 400 tokens de respuesta
python3 - <<'EOF'
import json
filler = "\n".join(f"Parrafo {i}: la cache de expertos guarda en la tarjeta los expertos mas usados." for i in range(7000))
c = f"Nota tecnica.\n\n{filler}\n\nResume en una frase el texto anterior."
json.dump({"model":"x","messages":[{"role":"user","content":c}],"max_tokens":400,
           "temperature":0,"seed":42,"reasoning_effort":"none"}, open("/tmp/long118k.json","w"))
EOF
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
  --data-binary @/tmp/long118k.json | python3 -c "import json,sys;t=json.load(sys.stdin)['timings'];print(t['prompt_n'],round(t['prompt_per_second'],1),round(t['predicted_per_second'],1))"
```
