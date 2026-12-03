# APAB — Agentic Phased Array Builder

[![PyPI version](https://img.shields.io/pypi/v/apab)](https://pypi.org/project/apab/)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/apab)](https://pypi.org/project/apab/)
[![Tests](https://github.com/jman4162/agentic-phased-array-builder/actions/workflows/tests.yml/badge.svg)](https://github.com/jman4162/agentic-phased-array-builder/actions/workflows/tests.yml)
[![Lint](https://github.com/jman4162/agentic-phased-array-builder/actions/workflows/lint.yml/badge.svg)](https://github.com/jman4162/agentic-phased-array-builder/actions/workflows/lint.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-github.io-teal)](https://jman4162.github.io/agentic-phased-array-builder/)

**[Documentation](https://jman4162.github.io/agentic-phased-array-builder/)** — quickstart, tutorials, concepts, and API reference.

LLM-driven phased-array antenna design and analysis via MCP tools.

APAB connects an LLM agent to engineering tools for phased-array antenna design: array patterns from the array factor ([phased-array-modeling](https://pypi.org/project/phased-array-modeling/)), link budgets and trade studies ([phased-array-systems](https://pypi.org/project/phased-array-systems/)), and Touchstone and far-field import from external EM solvers. Mutual coupling enters the pattern from an S-matrix you supply. The EdgeFEM unit-cell tools are experimental, and their results do not yet feed the array pattern.

![Recorded agent session (qwen3.5:9b on Ollama): the agent computes an 8x8 Taylor-tapered pattern, evaluates a 500 m link, and writes an audited run bundle](docs/assets/demo.svg)

## Features

- **18 MCP tools**: array patterns, system-level link budgets and trades, Touchstone import, sim-versus-measurement comparison, plotting, and experimental EdgeFEM unit-cell runs
- **Agent orchestrator**: natural-language design sessions with automatic tool dispatch
- **Checked against array theory**: directivity, sidelobe level and beamwidth are tested against closed-form results (`tests/test_physics_reference.py`)
- **Trade studies** — DOE sampling with Pareto extraction for multi-objective optimization
- **Offline-first**: the default Ollama provider runs fully local; remote providers are configured explicitly
- **Run bundles**: every agent run writes an audit log and a provenance manifest; OpenTelemetry tracing (sessions, turns, LLM calls, tool calls) is opt-in
- **Framework-neutral**: the same MCP tools drive APAB's own agent, a Strands agent, or a deterministic LangGraph pipeline
- **Extensible**: plugin entry points for LLM providers, EM adapters, and compute backends

## Installation

Requires Python 3.10+.

### Install from PyPI

```bash
pip install apab[ollama]            # array-level tools + Ollama (no C++ deps)
pip install apab[ollama,edgefem]    # + full-wave unit-cell simulation (EdgeFEM)
pip install apab[openai]            # + OpenAI provider
pip install apab[anthropic]         # + Anthropic provider
pip install apab[observability]    # + OpenTelemetry tracing
pip install apab[strands]          # + Strands Agents adapter
pip install apab[langgraph]        # + deterministic LangGraph pipeline
```

For the default LLM provider, install [Ollama](https://ollama.ai) and pull a model:

```bash
ollama pull qwen2.5-coder:14b
```

### EdgeFEM (optional)

EdgeFEM (full-wave solver) is a C++ extension that requires CMake and Eigen3. Only needed for unit-cell simulation; array pattern and system tools work without it.

The EdgeFEM tools are experimental. EdgeFEM's unit-cell reflection results are not yet validated upstream, and with edgefem 1.0.0 every unit-cell run fails while meshing periodic boundaries ("Could not find matching slave edge"). The tools return that failure as a readable error.

- **macOS:** `brew install cmake eigen`
- **Ubuntu/Debian:** `sudo apt-get install cmake libeigen3-dev`
- **Windows:** Install CMake from [cmake.org](https://cmake.org/download/), Eigen3 via vcpkg

Then: `pip install apab[edgefem]`

### Development Installation

```bash
git clone https://github.com/jman4162/agentic-phased-array-builder.git
cd agentic-phased-array-builder
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ollama,edgefem]"
```

## Quick Start — CLI

```bash
# 1. Initialize a project with a ready-to-run config
apab init --name my_array --dir ./my_project --quickstart
cd my_project

# 2. Check your environment (Ollama running? Model pulled?)
apab doctor

# 3. Start an interactive design session
apab design
# Try prompts like:
#   "Design an 8x8 patch array at 28 GHz with Taylor tapering"
#   "Compute the array pattern and evaluate system metrics"

# 4. Or run non-interactively from config
apab run

# 5. Autonomous optimization (inspired by autoresearch)
apab optimize --protocol research.md --max-experiments 20
# Agent iterates: propose change → simulate → keep/discard → repeat

# 6. Generate a report from a run
apab report <run_id>

# 7. Run as MCP server (for Claude Desktop, etc.)
apab mcp serve
```

Tools read and write files only inside the workspace. `apab mcp serve` uses the config's `project.workspace` (relative to the config file), else `$APAB_WORKSPACE`, else a per-user directory (`~/Library/Application Support/apab/workspace` on macOS, `$XDG_DATA_HOME/apab/workspace` on Linux). It prints the path on startup. Copy input files (Touchstone, far-field CSV) into the workspace before asking the agent to import them.

For full-wave unit-cell simulation (requires EdgeFEM), use `--quickstart-fullwave` instead of `--quickstart`.

## Quick Start — Python API

```python
from apab import ArraySpec, ScanPoint, PAMPatternEngine

spec = ArraySpec(
    size=[8, 8],
    spacing_m=[0.005, 0.005],
    taper="uniform",
    steer=ScanPoint(theta_deg=15, phi_deg=0),
)
engine = PAMPatternEngine()
result = engine.full_pattern(spec, freq_hz=28e9)   # steers to spec.steer
print(f"Directivity: {result.directivity_dbi:.2f} dBi")
print(f"Sidelobe level: {result.sidelobe_level_db:.2f} dB")
```

```
Directivity: 21.88 dBi
Sidelobe level: -12.80 dB
```

This is an 8x8 array at 0.467-wavelength spacing (5 mm at 28 GHz), steered 15° off broadside. Directivity assumes isotropic elements radiating into the forward hemisphere, the same convention `system_evaluate` uses; the sidelobe level is the highest sidelobe in visible space (-12.8 dB is the uniform-taper value for N = 8).

See `examples/` for more: coupling analysis, trade studies, agent sessions, and Touchstone import.

## Case Studies

- `examples/09_xband_beamformer_case_study.py`: an X-band AESA on a
  4-channel beamformer that drives its front-end modules directly, from
  receive cascade to detection range. A SysML v2 model and requirement
  check are in `examples/xband_qpx0252_sysml/`.
- `examples/06_full_pipeline_case_study.py`: a 28 GHz case study that
  starts from an EdgeFEM unit cell. It does not run with edgefem 1.0.0
  (see above). The companion `case_study_paper.tex` and `awpl_letter.tex`
  report directivity and sidelobe values from apab 0.5.2 and earlier,
  which were wrong; do not cite them until they are regenerated.

## Configuration

Edit `apab.yaml` to configure your project:

```yaml
project:
  name: my_array
  workspace: ./workspace

llm:
  provider: ollama
  model: qwen2.5-coder:14b
  base_url: http://localhost:11434

unit_cell:
  period_x_mm: 5.0
  period_y_mm: 5.0
  substrate_height_mm: 0.254
  substrate_eps_r: 2.2
  patch_length_mm: 3.0
  patch_width_mm: 3.8

sweep:
  freq_start_ghz: 27.0
  freq_stop_ghz: 29.0
  freq_points: 5
  theta_max_deg: 60
  theta_points: 7
  phi_points: 5

array:
  size: [8, 8]
  spacing_m: [0.005, 0.005]
  taper: taylor
  steer:
    theta_deg: 0
    phi_deg: 0
```

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Agent Orchestrator (LLM ↔ tool-calling loop)   │
├─────────────────────────────────────────────────┤
│  MCP Tool Layer (18 tools via FastMCP)          │
├─────────────────────────────────────────────────┤
│  Domain Wrappers (PAM, PAS, EdgeFEM, importers) │
├─────────────────────────────────────────────────┤
│  External Libraries (edgefem, phased-array-*)   │
└─────────────────────────────────────────────────┘
```

| Layer | Directory | Purpose |
|-------|-----------|---------|
| Agent | `src/apab/agent/` | LLM providers, tool dispatch, orchestration |
| MCP | `src/apab/mcp/` | First-party MCP server with 18 tools |
| Wrappers | `src/apab/pattern/`, `system/`, `coupling/` | Domain logic bridging tools to libraries |
| Core | `src/apab/core/` | Config, schemas, workspace management |

## Available MCP Tools

| Tool | Description |
|------|-------------|
| `edgefem_run_unit_cell` | EdgeFEM unit-cell sweep: reflection magnitude and phase (experimental) |
| `edgefem_surface_impedance` | Unit-cell surface impedance at one frequency (experimental) |
| `edgefem_export_touchstone` | Unit-cell sweep written as a 1-port `.s1p` (experimental) |
| `pattern_compute` | Compute full 2-D array radiation pattern |
| `pattern_plot_cuts` | Generate E/H-plane pattern cut plots |
| `pattern_plot_3d` | Generate 3-D pattern visualization |
| `pattern_multi_beam` | Compute multi-beam pattern |
| `pattern_null_steer` | Compute pattern with null steering |
| `system_evaluate` | Evaluate comms/radar link metrics |
| `system_trade_study` | Run DOE trade study with Pareto extraction |
| `project_init` | Initialize project scaffold |
| `project_validate` | Validate apab.yaml configuration |
| `io_import_touchstone` | Import Touchstone S-parameter file |
| `io_save_hdf5` | Save data to run artifact directory |
| `plot_quicklook` | Generate quick-look summary plot |
| `emtool_list_adapters` | List external EM tool adapters |
| `emtool_import_results` | Import results from external EM tools |
| `compare_sim_measured` | Compare simulated and measured \|S_ii\| (RMSE, worst deviation) |

## Observability

Every agent run (`apab run`, `apab design`, `apab optimize`, the LangGraph
pipeline) produces a run bundle: `audit.json` (that run's tool calls) and
`manifest.json` (config hash, dependency versions, status, token usage).
Tracing is off by default; with it enabled (config below, or
`APAB_OBSERVABILITY=1`), the bundle also gets `trace.jsonl`, one JSON
object per OpenTelemetry span, sharing the manifest's trace ID.

```yaml
observability:
  enabled: true
  otlp_endpoint: http://localhost:4318   # optional: Jaeger, Tempo, etc.
```

Spans follow `apab.session > apab.turn > apab.llm.chat / apab.tool.<name>`
with token counts, latency, cost estimates, and redaction-aware tool
arguments. See [docs/observability.md](docs/observability.md) for the
attribute reference and [lab/](lab/) for a one-container Jaeger setup.

## Agent framework adapters

The MCP tool layer is the stable surface; three frontends drive it:

| Frontend | Entry point | Use when |
|----------|-------------|----------|
| APAB orchestrator | `apab design`, `apab run`, example 04 | Local-first sessions with run bundles |
| Strands agent | `apab.adapters.strands`, example 07 | You already build on Strands; its telemetry traces APAB tools |
| LangGraph pipeline | `apab.adapters.langgraph_pipeline`, example 08 | Reproducible runs with checkpointing, no LLM in the loop |

## Examples

| Example | Shows | Needs |
|---------|-------|-------|
| `01_simple_patch_28ghz.py` | Pattern + system metrics | — |
| `02_coupling_aware_pattern.py` | Coupling from an S-matrix | — |
| `03_system_trade_study.py` | DOE trade study | — |
| `04_agent_session.py` | Programmatic agent session | — |
| `05_touchstone_import.py` | Touchstone import | — |
| `06_full_pipeline_case_study.py` | Full 28 GHz case study | EdgeFEM |
| `07_strands_agent.py` | APAB tools in a Strands agent | strands, Ollama |
| `08_langgraph_golden_pipeline.py` | Checkpointed deterministic pipeline | langgraph |
| `09_xband_beamformer_case_study.py` | X-band AESA case study (SysML v2 model in `xband_qpx0252_sysml/`) | — |

## Development

```bash
# Run all tests
pytest tests/ -v

# Linting and type checking
ruff check src/ tests/
mypy src/apab/

# Prose check for docs (advisory)
scripts/slopcheck.sh

# Run examples
python examples/01_simple_patch_28ghz.py
```

## Disclaimer

**This software is provided for educational and research purposes only.**
Phased-array antenna technology may be subject to export control regulations
including the U.S. International Traffic in Arms Regulations (ITAR) and
Export Administration Regulations (EAR). Users are solely responsible for
ensuring that their use of this tool, including any designs, simulations,
or analyses performed, complies with all applicable laws and regulations.

The authors and contributors make no representations regarding the export
control status of any outputs produced by this software and assume no
liability for any misuse or for any violations of export control
regulations arising from its use.

## License

[MIT](LICENSE)

See [SPEC.md](SPEC.md) for the full specification and [CHANGELOG.md](CHANGELOG.md) for release history.
