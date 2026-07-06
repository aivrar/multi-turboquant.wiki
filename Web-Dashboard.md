# Web Dashboard

The included `run_ui.py` provides a browser-based dashboard for exploring the library without writing code.

### Starting the dashboard

```bash
python run_ui.py
```

Opens `http://localhost:9092` in your browser automatically. Use `--port 8080` for a different port, or `--no-browser` to suppress auto-open.

### What the dashboard shows

- **Hardware panel**: Auto-detected GPUs with VRAM, vendor, compute backend
- **Methods table**: Python-native methods plus backend aliases with bits, ratios, calibration requirements
- **Presets list**: All 19 named presets
- **Capacity planner**: Enter model size, agents, context -- get instant feasibility report
- **Benchmark runner**: Run encode/decode on all methods (CPU or GPU), see cosine similarity and timing
- **Command generator**: Pick K/V methods, llama.cpp profile, model path, context, and optional DFlash settings -- get the exact llama.cpp command to copy-paste

### How it works

The dashboard is a single Python file using stdlib `http.server`. No Flask, no npm, no build step. The HTML/CSS/JS is embedded in the Python file. It calls the same `multi_turboquant` API functions that your code would call -- `detect_gpus()`, `plan_agents()`, `get_method()`, etc.

The dashboard does not run models or serve inference. It is a configuration and planning tool.
