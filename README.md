# SimuVerse AI

**Adaptive inventory scenario planning under uncertainty**

CPU-only, local-first engineering and research prototype. No GPU, API key, hosted LLM, or network access is necessary after installing dependencies.

## Problem and proposed contribution

A planner must choose inventory targets without knowing future demand and supply interruptions.

Fit a weekday/trend Ridge forecast and compare with a seasonal-naive baseline on a chronological 14-day validation window; simulate demand and capacity shocks; evaluate common-random-number order-up-to policies; adaptively refine around the best policy; check baseline versus selected on independent draws, then stronger shocks.

The research hypothesis is that a bounded adaptive workflow with explicit verification improves transparency and decision quality relative to simpler baselines. This is a prototype hypothesis, not a claim of published novelty.

## Run

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py --serve --port 8000
```

Open http://127.0.0.1:8000 in a browser. The included demo runs automatically. Change settings, edit the complete JSON, upload a compatible case, then run again. Export either the input or the full result, including decision, metrics, tables, audit trace and limitations.

For reproducible command-line use:

```bash
python app.py --write-demo sample.json --output result.json
python app.py --input sample.json --output replay.json
```

## Input contract

history: 35–4000 daily demands; initial_stock, capacity, lead_time, horizon, scenarios, seed, holding_cost, shortage_cost, order_cost, demand_shock, disruption_probability, risk_weight, budget. Download the demo for a complete valid case.

The demo is generated deterministically; no private or real-world records are bundled. Input validation rejects malformed JSON and out-of-range values.

## Architecture

```text
Browser / CLI -> validated case -> bounded algorithmic agent
                                    |-> specialist model / tools
                                    |-> evaluation and supervisor
               <- JSON evidence, trace and decision
```

- `engine.py`: domain computation, decision policy and verification.
- `app.py`: loopback HTTP server and CLI; no remote API calls.
- `static/`: responsive HTML, CSS and JavaScript dashboard.
- `test_engine.py`: domain-level assertions and edge cases.
- `test_api.py`: HTTP, malformed input, demo and basic security tests.
- `browser_test.py`: Chromium interaction smoke test.
- `.github/workflows/ci.yml`: automated CPU and browser tests.

## Evaluation

Objective = mean cost + risk_weight × (upper-tail cost − mean cost). Report service fill rate and cost on independent simulated worlds, not realized business savings.

The workflow is algorithmic agent orchestration, not a generative AI agent. Synthetic data makes the project reproducible but does not establish real-world performance. See the returned limitations after every run. This local application has no authentication or multi-user isolation; do not expose the HTTP server publicly.

## Test

```bash
python -m unittest discover -v
python app.py --output result.json
python -m pip install playwright
python -m playwright install chromium
python browser_test.py
```

The browser test checks rendering, exports, invalid data, upload, rerun, reset and mobile width. For system Chromium, optionally set CHROMIUM_PATH to its actual executable. CI installs Chromium independently.

## Research evaluation and related work

Run the reproducible CPU benchmark separately from the interactive demo:
```bash
python benchmark.py --output benchmark-results.json
```
The benchmark compares the method against explicit baselines and retains unsuccessful outcomes. The generated report is an experiment artifact, not a scientific publication or proof of novelty. See `benchmark.py` for seeds, protocol and caveats.

Relevant prior work: Rockafellar & Uryasev, Optimization of Conditional Value-at-Risk (2000), https://www.ise.ufl.edu/uryasev/files/2011/11/CVaR1_JOR.pdf. This prototype differs in implementation scope; it does not reproduce or claim to outperform that paper's results.
See the measured example output in [reports/benchmark-results.json](reports/benchmark-results.json).
