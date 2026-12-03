# APAB End-to-End Ollama Demo

A recorded `apab run` with a local Ollama model, from `apab init` to the
agent's summary.

**Date:** 2026-12-02
**Machine:** Apple M3 Max, 36 GB RAM, Ollama on localhost
**Model:** qwen3.5:9b
**APAB version:** 0.6.0

The previous version of this page (apab 0.3.0, qwen2.5-coder:14b) showed
13.92 dBi and a -3.79 dB sidelobe level for this array. Both numbers came
from bugs fixed in 0.6.0 (see CHANGELOG), and the model passed them on
without comment.

---

## Setup

```bash
pip install apab[ollama]        # array and system tools; no C++ deps
ollama pull qwen3.5:9b
```

## Step 1: Initialize and check the environment

```bash
$ apab init --name demo_28ghz --dir ./demo --quickstart
[apab init] Project 'demo_28ghz' created in /path/to/demo
[apab init] Config: demo/apab.yaml
[apab init] Workspace: demo/workspace
[apab init] Quickstart config: 8x8 array, 15-degree steer (array-only, fast)
[apab init] Next: run 'apab doctor' to check your environment

$ cd demo
$ sed -i '' 's/qwen2.5-coder:14b/qwen3.5:9b/' apab.yaml   # use the model pulled above
$ apab doctor
```

```
                                  APAB Environment Check
┏━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Check                  ┃ Status ┃ Details                                              ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Python 3.13.9          │   ✓    │                                                      │
│ Core dependencies      │   ✓    │ All importable                                       │
│ EdgeFEM                │   !    │ Not installed (optional — needed for full-wave       │
│                        │        │ simulation)                                          │
│ Ollama package         │   ✓    │ Installed                                            │
│ Ollama server          │   ✓    │ Reachable at http://localhost:11434                  │
│ Model 'qwen3.5:9b'     │   ✓    │ Available                                            │
│ Model responds         │   ✓    │ OK (10.9s)                                           │
└────────────────────────┴────────┴──────────────────────────────────────────────────────┘

1 warning(s), but all required checks passed. Ready to design.
```

## Step 2: Run the analysis

```bash
$ apab run
```

The prompt `apab run` builds from the config:

> Analyse a phased-array antenna for project 'demo_28ghz'. Array: 8×8,
> spacing 5.0mm × 5.0mm, taper 'uniform', steer θ=15.0° φ=0.0°. Design
> frequency: 30.0 GHz (half-wave spacing). Compute the array pattern,
> evaluate system metrics, and provide a summary with key metrics.

### Tool calls

Arguments as the model sent them; results shortened.

1. `pattern_compute(nx=8, ny=8, dx_m=0.005, dy_m=0.005, freq_hz=3e10, theta0=15, phi0=0, taper="uniform")`
   → `directivity_dbi=22.57`, `sidelobe_level_db=-12.80`, E-plane HPBW 13.2°, H-plane HPBW 12.8°, no warnings
2. `pattern_plot_cuts(..., output_path="pattern_cuts.png")` → written to the run's `artifacts/`
3. `pattern_plot_3d(..., output_path="pattern_3d.png")` → written to the run's `artifacts/`
4. `system_evaluate(..., bandwidth_hz=5e8, range_m=1000, tx_power_w_per_elem=0.1, scenario_type="comms", required_snr_db=10, scan_angle_deg="15", taper="uniform")`
   → `directivity_db=23.04`, `g_peak_db=22.89`, `eirp_dbw=29.95`, `snr_rx_db=21.86`, `link_margin_db=11.86`
5. `system_evaluate(..., scenario_type="radar", target_rcs_dbsm=-5, pd_required="0.9", pfa="1e-6", n_pulses="32", ...)`
   → `snr_margin_db=-32.98`, `detection_range_m=149.8`
6. `plot_quicklook(..., output_path="quicklook.png")`
7. `plot_quicklook(...)` again, with the same arguments

### Final output

```
╭───────────────────────────────── Result ─────────────────────────────────╮
│  ### Array Specifications                                                │
│  - Elements: 8×8 = 64 elements                                           │
│  - Spacing: 5.0mm × 5.0mm (half-wave at 30 GHz)                          │
│  - Operating Frequency: 30.0 GHz                                         │
│  - Steering: θ = 15°, φ = 0°                                             │
│  - Taper: Uniform                                                        │
│                                                                          │
│  ### Pattern Performance Metrics                                         │
│  - Peak Directivity: 22.57 dBi (computed pattern) / 23.04 dB (system     │
│    evaluate)                                                             │
│  - Peak Gain: 22.89 dBi                                                  │
│  - Sidelobe Level (SLL): -12.8 dB (pattern) / -12.6 dB (system)          │
│  - E-plane 3-dB Beamwidth: 13.2°                                         │
│  - H-plane 3-dB Beamwidth: 12.8°                                         │
│                                                                          │
│  System Metrics (Comms Scenario):                                        │
│  - RF Power: 6.4 W total                                                 │
│  - EIRP: 29.95 dBW                                                       │
│  - Path Loss: 122.1 dB                                                   │
│  - Rx Power: -92.1 dBW                                                   │
│  - System SNR: 21.9 dB (11.9 dB margin above required 10 dB)             │
│  - EVM RMS: 8.07%                                                        │
│  - Peak Radiated Power Density: 0.4 W/cm²                                │
│                                                                          │
│  System Metrics (Radar Scenario):                                        │
│  - Peak Power: 6.4 W                                                     │
│  - Detection Range: ~150 m to achieve 90% detection probability          │
│  - Integration Gain: 11.4 dB through 32-pulse noncoherent integration    │
│  - SNR Margin: -33.0 dB (below requirement for optimal performance)      │
│                                                                          │
│  ### Power & Cost                                                        │
│  The system consumes approximately 25.6 W of prime power, with about     │
│  15 W dissipated as heat. The array's total cost reaches $6,400,         │
│  equating to around $100 per element.                                    │
╰──────────────────────────────────────────────────────────────────────────╯
```

Lightly trimmed: the opening sentence and the closing "Key Observations"
paragraph are omitted, and markdown bold markers are removed.

## What the run shows

1. Every figure in the summary matches a tool
   result; the two `system_evaluate` calls were re-run directly to confirm.
   22.57 dBi is the pattern of isotropic elements at 15° scan. 23.04 dB is
   `system_evaluate`'s aperture directivity, 4πA/λ² for the 40 mm square
   aperture at 30 GHz. 22.89 dB is that less 0.15 dB of cos θ scan loss
   at 15°. -12.8 dB is the uniform first sidelobe for N = 8.
2. The frequency came from the prompt: `apab run` states "Design
   frequency: 30.0 GHz" because the quickstart config has no sweep; the
   model did not derive it.
3. The model added a radar case nobody asked for. It picked a -5 dBsm
   target, Pd = 0.9 and 32 pulses itself, so the 150 m detection range
   rests on its own assumptions. The summary does not say so.
4. None of the seven tool calls had an argument error. Strings such as
   `"15"` and `"0.9"` were coerced by the tools' schema validation. The last
   `plot_quicklook` call repeated the previous one.
5. qwen3.5 wrote its answer to the thinking channel and left the reply
   empty; APAB used the thinking text (`Ollama reply had empty content;
   using the thinking text` in the log).
6. Wall time was 108 s for 8 LLM turns and 7 tool calls.

The run bundle (`workspace/runs/<run_id>/`) holds `audit.json` with the
seven calls, `manifest.json`, and the three PNGs under `artifacts/`.

## Configuration used

```yaml
# apab.yaml (generated by: apab init --quickstart; model edited)
project:
  name: "demo_28ghz"
  workspace: "./workspace"

llm:
  provider: ollama
  model: qwen3.5:9b
  base_url: http://localhost:11434
  redaction_mode: none

mcp:
  mode: local

compute:
  backend: local

array:
  size: [8, 8]
  spacing_m: [0.005, 0.005]
  taper: uniform
  steer:
    theta_deg: 15
    phi_deg: 0

outputs:
  export_touchstone: false
  export_hdf5: true
  plots: []
```
