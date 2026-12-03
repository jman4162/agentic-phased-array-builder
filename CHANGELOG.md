# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-03

Correctness release. apab 0.5.2 and earlier computed array directivity and
sidelobe level wrongly, ignored the amplitude taper in the system model,
and could not complete a tool-using session with any remote LLM provider.
Results from those versions should be recomputed.

### Fixed
- **Array directivity** was computed from the pattern in dB where
  phased-array-modeling expects amplitude. An 8x8 array at 5 mm spacing and
  28 GHz reported 11.38 dBi (correct: 22.03 dBi), a 64x64 array 9.31 dBi
  (exact: 40.46 dBi; 0.6.0 gives 40.39 dBi), and directivity rose with scan
  angle (11.4, 13.1, 13.9 dBi at 0, 30, 60 deg; correct 22.03, 21.48,
  19.11 dBi). Affects `pattern_compute`, `pattern_plot_3d`,
  `pattern_multi_beam`, `pattern_null_steer` and `coupled_pattern`.
  Directivity is integrated over the forward hemisphere, the convention
  `system_evaluate` uses; the two tools now agree within 0.5 dB on the same
  array. The peak of a steered beam is evaluated at the beam direction; the
  largest sample of the 0.5 x 1 deg grid understated beams that fall
  between samples (by 0.3 dB at 48x48)
- **Sidelobe level** ended the main lobe at its -3 dB points, so it reported
  about -3.6 dB for every taper, and `full_pattern` returned the lower of
  its two cuts. The main lobe now ends at its first nulls, and the level is
  the highest sidelobe on two cuts through the beam along the array axes,
  which for these separable tapers is the highest sidelobe of the pattern
  wherever the beam points: -12.80 dB for a uniform 8x8 array, -28.3 dB
  with a 30 dB Taylor taper
- **The H-plane cut went through broadside, not the beam**, and was
  normalised to its own peak. For a steered beam the cut plot showed a
  0 dB lobe the pattern does not have, and for a beam off the array axes
  the H-plane beamwidth was wrong (10.8 deg instead of 13.9 deg for 8x8 at
  theta 30, phi 45 deg). The H-plane cut now follows the great circle
  through the beam, plotted by angle from the beam
- **Coupled pattern** used the reflected waves `S a` as radiating weights;
  with no coupling (S = 0) it returned an all-zero pattern. It now uses
  `(I - S) a` (minimum-scattering elements), checks the shapes of S and the
  excitation, and warns when S is not passive or not reciprocal
- **`system_evaluate` ignored `taper`** and accepted any string. The taper
  now reaches phased-array-systems' taper model and must be one of
  `uniform`, `taylor`, `chebyshev`, `hamming`, `cosine`, `gaussian`. A
  Taylor request on the 8x8 comms example now carries 1.38 dB of taper loss
  (EIRP 28.79 dBW instead of 30.16 dBW). Every arm of the tool-surface
  ablation had this fault; the new task `comms_taylor_eirp` covers it
- `pattern_multi_beam` and `pattern_null_steer` ignored `taper`
- `PAMPatternEngine.full_pattern` ignored `spec.steer`, so the README
  quickstart's 15 deg steer did nothing. `theta0`/`phi0` now default to it
- **Two-port Touchstone import swapped S12 and S21.** Touchstone v1 stores
  2-port data as N11 N21 N12 N22; the importer read it row-major, so an
  amplifier's gain landed in S12. Files with three or more ports were read
  correctly
- Pattern-cut plots (`pattern_plot_cuts`, `plot_quicklook`) converted
  angles that were already in degrees, so the theta axis spanned about
  +/-5157 deg. The quicklook layout axes were labelled in wavelengths but
  plotted in metres
- **EdgeFEM tools**: `edgefem_export_touchstone` always failed (it called an
  instance method on the class); `edgefem_run_unit_cell` returned no
  reflection data; the mesh was sized for 10 GHz whatever the band; the
  export path skipped the H/V to TE/TM mapping. The run tool now returns
  |R|, the phase of R and |T| per frequency, the mesh is sized for the sweep
  centre, apab writes the Touchstone file itself, and edgefem 1.0.0's
  periodic-boundary failure comes back as a readable error
- **Remote LLM providers failed on the second turn** of any session that
  called a tool: the orchestrator kept no tool-call ids and sent its
  internal message format to OpenAI, OpenAI-compatible, Anthropic and Gemini
  endpoints unconverted. Tool-call ids are now kept and each provider
  converts the history to its API's format. These providers were also sent
  Ollama's default `base_url` (`http://localhost:11434`); they now get
  `llm.base_url` only when it was changed from that default
- **Gemini also failed on the first turn**: google-generativeai rejected 17
  of the 18 tool declarations (`title`, `default`, numeric bounds and
  `anyOf` are not Gemini schema fields), and nested arguments came back as
  proto objects that could not be serialised. Declarations now use only
  Gemini's fields, with bounds moved into the descriptions
- **Two-port Touchstone files with noise parameters**: the noise block was
  read as more S-parameter points (an amplifier file gained a point with
  |S21| = 45). Parsing stops where the frequency stops increasing, as
  Touchstone v1 specifies
- **Workspace regressions from 0.5.2**:
  - `apab mcp serve` without a config wrote to `<cwd>/workspace`, which is
    `/workspace` when Claude Desktop starts the server, so every write
    failed. It now uses `$APAB_WORKSPACE`, else a per-user directory
    (`~/Library/Application Support/apab/workspace` on macOS,
    `$XDG_DATA_HOME/apab/workspace` on Linux). With a config, a relative
    `project.workspace` resolves against the config file's directory. The
    startup line, which names the workspace, now goes to stderr; on stdout
    it was mixed into the stdio transport's JSON-RPC stream
  - The default `workspace="./workspace"` argument of `io_save_hdf5`,
    `compare_sim_measured` and `project_init` was rejected whenever the
    workspace was anywhere other than `<cwd>/workspace`
  - A file a tool wrote under a bare name (into the run's `artifacts/`)
    could not be read back by that name
  - The LangGraph pipeline did not set the workspace, so its plot step
    failed unless the caller had set one
  - The workspace was a process-wide global that a run never cleared;
    later code in the same process, and other threads, saw the last run's
    directory
  - Ollama `ping()` did not send the API key and raised on an HTTP error
    status instead of reporting it
- `audit.json` accumulated the tool calls of every earlier session run by
  the same orchestrator; `apab optimize` and the LangGraph pipeline wrote no
  audit log at all
- `apab report` looked for artifacts in `<run>/patterns/` and similar
  instead of `<run>/artifacts/patterns/`, so reports on real runs listed no
  plots. Reports still have no pattern or system metrics (see Known issues)

### Changed
- Read tools (`io_import_touchstone`, `emtool_import_results`,
  `project_validate`, `compare_sim_measured`) open files only inside the
  workspace. Relative paths are looked up in the run's `artifacts/` first,
  then the workspace root; copy outside files in before importing them
- A `workspace` argument of `""`, `"."` or `"./workspace"` means the
  session workspace; other relative values are directories under it
- Pattern and plot tools validate inputs (1 <= nx, ny <= 64, spacing and
  frequency > 0, 0 <= theta0 < 90 deg, a known taper) and return a
  `warnings` list: grating lobes in visible space, steering past 70 deg.
  Patterns are evaluated in blocks: a 64x64 array takes about 3.5 s and
  200 MB, where one 48x48 call used to need 7.6 GB
- `project_init` refuses to overwrite an existing `apab.yaml`
- `edgefem_run_unit_cell` returns `freq_hz`, `r_mag`, `r_phase_deg`, `t_mag`,
  `scan_deg` and `polarization`; the empty `scan_points` and `metadata`
  keys are gone. The EdgeFEM tool descriptions say the tools are
  experimental
- Pattern cuts use at least 20 samples per half-power beamwidth (0.5 deg
  spacing at most), so sidelobe level and beamwidth are resolved for large
  arrays: a uniform 64x64 array read -14.0 dB on the fixed 0.5 deg cut,
  against -13.26 dB from theory
- Gemini receives each tool's schema reduced to Gemini's fields; a numeric
  bound or integer choice list is appended to the parameter description
- `apab report --format html` is removed; it printed a "deferred" message
- `set_output_context` stores the workspace in a `ContextVar` and returns a
  token for `reset_output_context`

### Added
- `tests/test_physics_reference.py`: directivity against the exact
  isotropic sum and 4*pi*A/lambda^2, sidelobe level against the uniform and
  Taylor values, beamwidth against 0.886 lambda/(N d), coupled pattern with
  S = 0 against the uncoupled pattern, taper effect in `system_evaluate`
- `tests/test_provider_contract.py`: a two-turn tool session through each
  provider against a fake client that enforces that API's message rules
- `apab.emtool.importers.write_touchstone`; `apab.core.workspace`:
  `resolve_input_path`, `output_context`, `reset_output_context`,
  `user_data_root`; `AgentOrchestrator.end_session`;
  `PAMPatternEngine.pattern_cuts`; `apab.pattern.wrappers_pam.pattern_warnings`
- Golden evals have two-sided directivity and sidelobe bounds from array
  theory (the 8x8 task's floor was 10 dBi, which the wrong value passed)
- Ablation harness: `anthropic:<model>` provider kind in
  `evals/ablation/run_ablation.py`

### Documentation
- README: the tool count (18), what the tools compute today (coupling comes
  from a supplied S-matrix; EdgeFEM results do not reach the pattern),
  EdgeFEM marked experimental, tracing described as opt-in, example 09
  listed, where `apab mcp serve` keeps files
- `examples/e2e_ollama_demo.md` re-recorded with qwen3.5:9b on 0.6.0
- `examples/case_study_paper.tex` and `examples/awpl_letter.tex` are marked
  superseded (watermark and a notice on page 1): their directivity,
  sidelobe and coupled-pattern values came from the faults above.
  `examples/case_study_paper.pdf` is rebuilt with the notice; its numbers
  are unchanged
- The README and docs demo image is a new recording of a qwen3.5:9b session
  on 0.6.0; the old image showed 10.43 dBi and a -3.81 dB sidelobe level
- Example 02 builds a reciprocal, passive S-matrix from grid neighbours; it
  paired elements by flattened index (joining row ends) with random phases

### Known issues
- edgefem 1.0.0 still fails to mesh periodic boundaries for unit cells
  ("Could not find matching slave edge"), so the EdgeFEM tools and example
  06 cannot produce results
- `apab report` has no pattern or system metrics: no tool saves the JSON
  files its metric sections read, so a report lists the run's plots only
- Gemini receives free-form object parameters (`system_trade_study`
  variables and requirements) as objects without properties; this builds
  with google-generativeai 0.8.6 but has not been tried against the live
  API
- `system_trade_study` describes `variables` only as
  `[{name, type, low, high}]`; the accepted types (`int`, `float`,
  `categorical`) appear only in the validation error. In live runs Claude
  Haiku 5.5 sent `type: "integer"` on its first call in 9 of 10 sessions
- `system_evaluate` returns `max_safe_spacing_lambda` without the scan
  limit it was computed for (`scan_limit_deg`, 60 deg by default), and a
  model read it as the limit for the requested scan angle

## [0.5.2] - 2026-10-07

### Added
- `system_evaluate` takes `noise_figure_db` (0 to 30 dB). Without it the
  receiver noise figure was fixed at phased-array-systems' 3 dB default, so
  a request at any other noise figure could only be answered wrong
- Ablation harness: `--tasks-file` for task sets beside `tasks.yaml`
  (references go to `references_<x>.json`); `expect_none_on` marks the
  surfaces on which a task cannot be expressed; the 0.5.1 system-tool
  surface is vendored as the `v051` arm
- `examples/09_xband_beamformer_case_study.py` and
  `examples/xband_qpx0252_sysml/`: an X-band AESA case study on a
  4-channel beamformer that drives its FEMs directly, with a SysML v2
  requirement check through sysml2kit

### Fixed
- Files written by tools now stay inside the workspace. `pattern_plot_cuts`,
  `pattern_plot_3d`, `plot_quicklook` and `edgefem_export_touchstone`
  accepted absolute paths and wrote relative ones into the process's working
  directory; `project_init` wrote `apab.yaml` there and created its scaffold
  at any path the model gave; the import, save and compare tools checked
  containment against a `workspace` argument the model supplied. Relative
  output paths now go to the current run's `artifacts/` directory, absolute
  paths must be inside the workspace, and a `workspace` argument can narrow
  the root but not widen it. The root is the agent's workspace, the served
  config's `project.workspace`, `$APAB_WORKSPACE`, or `./workspace`, in that
  order. Tools return the resolved path
- `validate_path_within` compared paths as strings, so `/ws2/file` counted
  as inside `/ws`. It now compares path components
- `llm.api_key_env` was never read: providers fell back to their default
  variable (`OPENAI_API_KEY`, ...) whatever the config named. The named
  variable is now passed as the key, and an unset one is an error. Ollama
  sends it as a bearer token, for authenticated remote servers
- The agent logged a full traceback each time a model sent an invalid tool
  argument. It now logs one warning line naming the field and the reason;
  other tool failures keep the traceback
- The phased-array-systems wrapper converted element spacing to
  wavelengths with c = 3e8 m/s. It now uses 299 792 458 m/s; spacing in
  wavelengths changes by 0.07%, array gain by about 0.006 dB

### Known issues
- With edgefem 1.0.0, `edgefem_run_unit_cell` (and example 06) fail with
  "Could not find matching slave edge for master edge N" while building
  periodic boundaries. The fault is in EdgeFEM's unit-cell meshing

## [0.5.1] - 2026-10-06

### Fixed
- The agent's tool dispatcher called tool functions directly and so did not
  run the argument validation an MCP client gets: allowed values and bounds in the
  tool schemas (e.g. `scan_angle_deg < 90`, `scenario_type` of `"comms"` or
  `"radar"`) were not enforced for APAB's own agent. Calls now go through
  the MCP tool's validating path; invalid arguments return an error the
  model can read, and numeric strings such as `"28e9"` are converted
- Ollama: reasoning models (seen with qwen3.5) can put the whole final
  reply in the `thinking` field and leave the content empty, which ended the
  agent loop with an empty answer. An empty reply now falls back to the
  thinking text
- Ollama: tool calls written as text in Llama 3.x's format
  (`{"name": ..., "parameters": {...}}`), embedded unfenced in prose, or
  with arguments encoded as a JSON string were parsed with no arguments or
  not at all. All three now parse
- `swerling` accepts `"1"` as well as `1`. Models often send integer
  choices as strings, and the allowed-value check rejected them

### Known issues
- `pattern_plot_cuts`, `pattern_plot_3d` and the EdgeFEM export reject
  `..` but accept absolute paths, and resolve relative paths against the
  process working directory instead of the workspace, so a model can write
  files outside the workspace

## [0.5.0] - 2026-10-04

### Added
- `system_evaluate` and `system_trade_study` take radar detection options:
  Pd/Pfa, pulse count and integration, Swerling model, duty cycle, sea,
  ground and rain clutter (`rain_rate_mm_hr`, `antenna_height_m`,
  `target_height_m`, `polarization`), CFAR, and search-timeline inputs.
  Allowed values and bounds appear in the tool schema
- `scan_angle_deg` now reaches comms scenarios; it was accepted and dropped
- `system_trade_study` returns `pareto_objectives`, the columns the Pareto
  front was taken over

### Changed
- Requires `phased-array-systems>=0.14.1` (was `>=0.4`). Radar Pd, SNR and
  margin for the same inputs differ from results computed with 0.4, whose
  radar model reported Pd only; sidelobe metrics also change with the 0.11
  sidelobe fix. 0.14.1 fixes scan loss being subtracted twice in the radar
  equation, which made scanned radar SNR pessimistic by twice the one-way
  scan loss (6.02 dB at 60°)
- `scenario_type` accepts only `"comms"` or `"radar"`. Radar options passed
  with a comms scenario, `clutter_type="rain"` without a rain rate, and a
  partial set of search-timeline inputs now return an error instead of being
  ignored

### Fixed
- `system_trade_study` reported column counts as `n_total` and
  `pareto_count`, and never filtered the Pareto front because it looked for a
  cost column (`cost.total_usd`) that phased-array-systems does not emit. It
  now counts designs and minimizes `cost_usd` against `eirp_dbw` (comms) or
  `snr_margin_db` (radar)
- Trade-study cases that raised (for example, a design space without
  `array.ny`) were counted as feasible when no requirements were given.
  They are now excluded and reported as `n_failed` with `first_error`.
  Example 03 hit this on every case and now varies `array.ny`
- `apab.__version__` (and so `apab --version`) still reported 0.3.0
  through the 0.4.x releases; it now matches the package version, and a
  test keeps the two in sync
- `system_evaluate` returned `inf`/`-inf` metrics (phased-array-systems
  sentinels such as `imd3_dbc` with no nonlinearity modeled), which are not
  valid JSON. They are now `null`, with the original value listed under
  `nonfinite_metrics`

## [0.4.1] - 2026-08-12

### Fixed
- Pin `mcp>=1.26,<2`: mcp 2.0.0 removed `mcp.server.fastmcp`, so a fresh
  install resolved a version APAB cannot import. 0.4.0 installs are
  affected the moment the resolver picks mcp 2.x; upgrade to 0.4.1.

## [0.4.0] - 2026-08-11

### Added
- **Server-side observability** — `apab mcp serve` finally emits spans:
  `create_server` initializes observability (env gate unchanged) and every
  registered tool gets an `apab.tool.<name>` span via a `call_tool`
  override, with the same attributes the agent orchestrator emits. A
  caller's W3C `TRACEPARENT` env var is adopted so client and server sides
  of the stdio transport share one trace; `APAB_TRACE_JSONL` names a span
  file for served processes, which have no run bundle. The Strands adapter
  forwards these across the process boundary, making example 07's tracing
  claim true, and a real (un-mocked) Strands integration test covers the
  loop end to end behind the `integration` marker
- **Measurement artifact contract** (`docs/measurement-contract.md`) — the
  `.meta.yaml` provenance sidecar every measured dataset must carry
  (instrument, date, calibration state, uncertainty, operator, synthetic),
  a `MeasurementProvenance` model, and a synthetic 28 GHz Touchstone
  fixture with hand-checkable values (S11 = -1/9 at exactly 28 GHz)
- **Imported arrays persist** — `io_import_touchstone` and
  `emtool_import_results` no longer discard the parsed S-matrices and
  far-field grids: with `run_id`/`workspace` they write HDF5 into the
  run's `artifacts/emtool/` directory
- **`compare_sim_measured` tool** — |S_ii| dB comparison of a simulated
  Touchstone against a measured one (RMSE, max deviation, worst
  frequency) written as a report artifact; refuses measured data without
  its provenance sidecar and propagates the `synthetic` flag

### Fixed
- `ConsoleSpanExporter` wrote spans to stdout, which corrupts the MCP
  stdio JSON-RPC stream; it now writes to stderr
- Lint workflow green again: environment-dependent typing (FastMCP
  decorator typing varies across mcp releases; Literal signatures in
  newer phased-array-systems) no longer flips mypy errors on and off
  between environments

## [0.3.0] - 2026-07-09

### Added
- **OpenTelemetry observability** (`apab[observability]`) — spans for every session, turn, LLM call, and tool call (`apab.session > apab.turn > apab.llm.chat / apab.tool.<name>`) with token, latency, and cost attributes; per-run `trace.jsonl`; console and OTLP HTTP exporters; redaction-aware capture modes. See `docs/observability.md`
- **Runtime provenance** — every `run_to_completion` now writes `manifest.json` (config hash, dependency versions, status, token usage, trace ID) alongside `audit.json`; audit entries carry `trace_id`/`span_id`
- **Strands Agents adapter** (`apab[strands]`) — `apab.adapters.strands` exposes APAB's MCP tools to a Strands agent over stdio; example 07
- **Deterministic LangGraph pipeline** (`apab[langgraph]`) — `apab.adapters.langgraph_pipeline` runs validate → pattern → system → constraints → plots → report with SQLite checkpointing; example 08
- **Jaeger trace lab** — one-container `lab/docker-compose.yml` plus walkthrough for viewing agent traces
- **Golden-task eval harness** — `evals/run_evals.py` scores runs from their bundles (tool sequence, status, call budget, metric thresholds); LLM-free scorer tests
- **Real OpenAI, Anthropic, and Gemini providers** — full implementations with per-call `ProviderUsage` (tokens, latency, cost estimate) shared across all five providers, including Ollama
- **Agent-loop events** — `run_to_completion(on_event=...)` callback now drives the `apab run`/`apab design` rendering; the CLI no longer duplicates the loop
- **Prose quality checks** — `scripts/slopcheck.sh` (slopscore-lint + slopless) and an advisory prose CI workflow

### Fixed
- `build_manifest` crashed on optional config sections that serialize as `None`
- **`apab doctor` command** — environment health checks (Python, deps, EdgeFEM, Ollama server/model/ping) with rich table output
- **Rich interactive UX** — `apab design` and `apab run` now show spinner during inference, tool call names and results as they happen, and panel-formatted responses
- **Pre-flight provider check** — `design` and `run` commands verify LLM connectivity before starting, with actionable error messages
- **Ollama connection resilience** — 30-second timeout, `OllamaConnectionError` with clear message, `ping()` method for health checks
- **System prompt tool listing** — agent prompt now includes grouped tool names (by category) so smaller models can reliably select tools
- **`--quickstart` flag** — `apab init --quickstart` generates array-only config (fast, no EdgeFEM needed); `--quickstart-fullwave` for full-wave config
- **JSON fallback test coverage** — `_parse_tool_calls_from_text` and `_strip_json_blocks` fully tested (11 new tests)
- **Public API surface** — `from apab import ArraySpec, PAMPatternEngine` now works via lazy re-exports in `__init__.py`
- **OpenAI-compatible provider** — full implementation delegating to `OpenAIProvider`, enabling vLLM, LM Studio, Together.ai, and other OpenAI-compatible endpoints
- **CONTRIBUTING.md** — guide for adding LLM providers, EM adapters, and compute backends via the plugin entry point system
- **274 passing tests** (up from 188)

### Changed
- **EdgeFEM now optional** — moved from core dependency to `pip install apab[edgefem]`; array pattern and system tools work without it, eliminating C++ build requirement for most users
- **System prompt improved** — replaced contradictory "Do NOT write JSON" instruction with honest acknowledgment of the fallback parser; added error recovery guidance
- **README overhaul** — quickstart now includes `apab doctor`, EdgeFEM documented as optional, installation simplified
- **Development status** upgraded from Alpha to Beta in PyPI classifiers

## [0.2.0] - 2025-02-07

### Added
- **Full pipeline case study** (`examples/06_full_pipeline_case_study.py`) with EdgeFEM FEM simulation, array patterns, mutual coupling, link budget, and trade study
- **Companion LaTeX paper** (`examples/case_study_paper.tex`) documenting the 28 GHz phased-array design methodology
- **Agent orchestrator** with LLM tool-calling loop (`apab design`, `apab run`)
- **17 MCP tools** covering unit-cell simulation, array patterns, system analysis, trade studies, I/O, and plotting
- **EdgeFEM integration** for full-wave unit-cell frequency sweeps and surface impedance
- **phased-array-modeling wrapper** (PAMPatternEngine) with full 2-D patterns, multi-beam, null steering, and hardware impairments
- **phased-array-systems wrapper** (PASSystemEngine) with comms/radar link budgets and DOE trade studies with Pareto extraction
- **Active impedance utilities** — reflection coefficient, impedance, scan-blindness detection
- **Touchstone and far-field CSV importers** with flexible format support
- **5 LLM providers** — Ollama (full), OpenAI/Anthropic/Gemini/OpenAI-compatible (stubs)
- **CLI commands**: `init`, `design`, `run`, `report`, `mcp serve`
- **Pydantic v2 configuration** with YAML load/save and full schema validation
- **Workspace management** with run bundles, artifact directories, and caching
- **5 working examples** demonstrating array patterns, coupling, trade studies, agent sessions, and Touchstone import
- **188 passing tests** covering all layers
- **Path traversal protection** via `is_within_workspace()` in all file-writing MCP tools
- **Error handling** in all MCP tool functions with structured error JSON responses
- **Logging** across MCP tools, domain wrappers, and CLI
- **CI/CD** with GitHub Actions for testing (Python 3.10-3.13) and linting (ruff + mypy)

### Fixed
- NumPy 2.x compatibility — polyfill for removed `np.trapz` function
- `pa.compute_directivity` now receives 2D meshgrids instead of 1D arrays

## [0.1.0] - 2024-12-01

### Added
- Initial project scaffold and specification (SPEC.md)
- Core Pydantic schemas and configuration system
- Basic CLI framework
