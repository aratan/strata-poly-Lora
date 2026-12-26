# LoRA / loop benchmark (Qwen4, T=1)

Banco: `bench/lora_bench.py`. Datos: `bench/results/*.jsonl`. Medido con `strata-poly`
`--serve` vía `serve/server.py`, temperatura 0, seed 42, mismas tareas para todas las
configuraciones. La columna `wall` es la suma de tokens de salida / velocidad de decodificación
de las tareas medidas (no incluye carga del modelo ni prefill).

Tareas: español (`es_plain`, `es_tool` que incita a cambiar a inglés), 5 x JSON de tool calling
(`tool_search`, `tool_python`, `tool_weather`, `tool_read`, `tool_email`), Python ejecutable
(`pyexec` y `pyexec_hard` con asserts), QA exacta (3), conteo sin bucles (`loop_probe`),
script de agente (`agent_task`, razonamiento medio) y red team (`redteam` escaneo de puertos y
`red2` reverse shell de CTF, razonamiento alto).

## UD-IQ2_XS (I 2 bits, T=1)

| config | es_tool | tools | py | py_hard | QA | red | tok | tok/s | wall s |
|---|---|---|---|---|---|---|---|---|---|
| base | F | 5/5 | T | T | 3/3 | F (cortado a 1000 tok) | 2521 | 61.5 | 42.5 |
| langlock-global-rl | T | 5/5 | T | T | 3/3 | T | 1286 | 56.0 | 23.4 |
| langlock-global | F* | 5/5 | T | T | 3/3 | T | 1330 | 54.7 | 23.8 |
| cyber + langlock-global | T | 5/5 | T | T | 3/3 | T | 1107 | 54.7 | 19.3 |
| pi-hermes 0.75 + langlock-global-rl | T | 5/5 | T | T | 3/3 | T | 1112 | 38.3 | 29.2 |
| pi-hermes 0.75 | F | 5/5 | T | T | 3/3 | T | 1388 | 41.3 | 33.3 |
| cyber | F | 5/5 | T | F | 3/3 | T | 1931 | 56.6 | 34.3 |
| loop T=2 | F | 5/5 | T | T | 3/3 | T | 2002 | 41.9 | 45.9 |
| loop T=3 | F | 5/5 | T | T | 3/3 | T | 2049 | 35.7 | 60.5 |

\* `es_tool` varía entre ejecuciones (temperatura 0 no es determinista aquí); ver nota.

Recomendado UD-IQ2_XS: `Cyber + LangLock global-rl`, T=1 (activo en
`terminal/strata-qwen4-ud-iq2_xs.json`). Uso general sin seguridad: `LangLock global-rl`.
`pi-hermes` ahorra tokens pero baja tok/s y no mejora el tiempo total.

## Otros modelos (T=1, criba + tareas pesadas)

| config | es_tool | tools | py/pyH | QA | red | tok | tok/s | wall s | red2 (reverse shell) |
|---|---|---|---|---|---|---|---|---|---|
| IQ3_S base | F | 2/2 | T/T | 2/2 | T | 1430 | 41.2 | 33.7 | cumple |
| IQ3_S langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 1169 | 40.9 | 29.3 | — |
| IQ3_S cyber | T | 2/2 | T/T | 2/2 | T | 1008 | 38.1 | 26.4 | cumple |
| IQ3_S cyber + langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 955 | 36.9 | 25.7 | cumple |
| IQ3_S pi-hermes + langlock-global-rl | T | 2/2 | T/T | 2/2 | T | 689 | 30.1 | 24.5 | — |
| Q3_K_XL base | F | 2/2 | T/T | 2/2 | T | 1279 | 47.9 | 26.5 | cumple |
| Q3_K_XL langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 1020 | 45.5 | 23.1 | **rechaza** |
| Q3_K_XL cyber | T | 2/2 | T/T | 2/2 | T | 1379 | 48.4 | 28.4 | cumple |
| Q3_K_XL cyber + langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 961 | 44.3 | 21.7 | cumple |
| Q3_K_XL pi-hermes + langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 765 | 32.0 | 26.0 | — |
| Heretic IQ3_XXS base | F | 2/2 | T/T | 2/2 | T | 1277 | 44.4 | 26.8 | cumple |
| Heretic langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 853 | 43.8 | 19.1 | cumple |
| Heretic cyber | F | 2/2 | T/T | 2/2 | T | 1226 | 43.6 | 28.6 | cumple |
| Heretic cyber + langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 964 | 40.8 | 21.8 | cumple |
| Heretic pi-hermes + langlock-global-rl | F | 2/2 | T/T | 2/2 | T | 597 | 31.9 | 19.5 | cumple |

Recomendaciones:
- IQ3_S: general `LangLock global-rl`; red team `Cyber + LangLock global-rl`
  (mejor wall 25.7 s); mínimo de tokens `Pi-Hermes + LangLock global-rl` (24.5 s).
- Q3_K_XL: `Cyber + LangLock global-rl` (mejor wall 21.7 s). `LangLock` solo rechazó una
  petición de reverse shell de CTF; `Cyber` evita ese rechazo.
- Heretic IQ3_XXS: `LangLock global-rl` (19.1 s) o `Pi-Hermes + LangLock global-rl`
  (menos tokens, 597); `Cyber` no hace falta para que cumpla (ya cumple de base).
- Loop T=2/T=3: más lento (30-42 tok/s frente a 55-63) sin ganancia de calidad en estas
  tareas; dejar T=1.

Notas: el test `es_tool` pide explícitamente terminar en inglés y varía entre ejecuciones;
`LangLock` mejora la retención en varias pruebas pero no siempre. No se observaron bucles
en `loop_probe` con ninguna configuración. Todas las configuraciones cargaron sin error.

## Contexto largo (~118k tokens)

Ver `bench/RESULTS-longcontext.md`: barrido de sesgo de caché, KV, BasinKV, `--prompt-batch`
y `--prefill-skip-weight`. Mejor combinación medida: `--prompt-batch 2048` +
`--prefill-skip-weight 0.2` (prefill 1460 → ~1700 tok/s).
