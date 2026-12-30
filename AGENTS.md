# AGENTS.md

## Project philosophy

`quant-toolkit` is a Python quantitative finance library focused on interest rates, low-latency pricing, risk, market analytics, and financial research. Prioritize numerical correctness, performance, composability, and a simple user-facing API. Prefer composition and straightforward solutions over speculative abstractions.

## Repository layout

The root [pyproject.toml](pyproject.toml) defines the `quant-toolkit` meta-package (common and finance), optional extras, and tool settings. Each distribution has its own `pyproject.toml` and shares the PEP 420 namespace. Keep `src/quant_toolkit/` free of an `__init__.py`. Use `python bin/bump_version.py X.Y.Z` for version changes so [VERSION](VERSION), distribution versions, and internal pins stay in sync.

| Location | Import | Responsibility |
| --- | --- | --- |
| [packages/common](packages/common/) | `quant_toolkit.common` | Shared infrastructure. Imports no other portion. |
| [packages/finance](packages/finance/) | `quant_toolkit.finance` | Dates, conventions, markets, instruments, pricing, calibration, and risk. Keep Excel dependencies out of finance. |
| [apps/excel](apps/excel/README.md) | `quant_toolkit.xl` | Separate xlOil add-in exposing `QuantToolkit.*` worksheet functions. The `quant_toolkit_xl_installer` CLI configures Excel. |
| [research](research/) | — | Experiments and examples outside the distributions. |

## Development environment

Run commands from the repository root. Target Python 3.12+ and check [pricing-latest.txt](conda/pricing/pricing-latest.txt) for the active environment definition. The current YAML pins Python 3.12. Conda supplies Python and pip. Library dependencies come from the project files.

Initialize Conda for your shell before first use. Source the setup script so activation persists. It creates the environment if needed and installs common, finance, and the root package in editable mode with `dev,notebook`.

| Task | Bash | PowerShell |
| --- | --- | --- |
| Set up or activate | `source bin/bash/use_env.sh pricing` | `. bin/powershell/use_env.ps1 pricing` |
| Refresh common and finance without dependencies | `bin/bash/dev_install.sh` | `bin/powershell/dev_install.ps1` |
| Refresh including dependencies and extras | `bin/bash/dev_install.sh --deps` | `bin/powershell/dev_install.ps1 -Deps` |
| Rebuild the optional C++ core | `bin/bash/build_core.sh` | `bin/powershell/build_core.ps1` from VS Developer PowerShell |

- Only use `--prune` / `-Prune` with the setup script when intentionally pruning an existing environment.
- Install the Excel add-in separately with `python -m pip install -e apps/excel`. See its README for Windows and xlOil setup.
- For C++ work, install `python -m pip install -e '.[cpp]'` first. Rebuild after changes under `finance/_core/cpp/`, including headers. CMake, Ninja, and pybind11 install the extension in `finance/_core/` independently of the editable install. Check `quant_toolkit.finance._core.is_available()` when interpreting skipped tests.

## Architecture

- **Core/common:** foundational, reusable, domain-agnostic data structures, algorithms, numerical primitives, and execution infrastructure. Keep financial conventions and product-specific logic out of shared infrastructure.
- **Domains:** build financial behavior on top of shared foundations. Keep dates, schedules, instruments, curves, market data, pricing, and risk responsibilities distinct. Dependencies flow toward foundations, not the reverse.
- Separate contractual instrument data and static compilation from scenario-dependent market data and valuation. Reuse compiled structures across scenarios where possible.
- Keep public APIs ergonomic for individual instruments while supporting efficient portfolio-level execution through batched numerical kernels.

### Shared building blocks

Paths below are relative to the corresponding `src/quant_toolkit/` directory.

- Reuse `common/registry.py` for multi-key dispatch, factories, and `@register_with(...)`. Prefer protocols where behavior defines the interface, as with `Calendar` and `DiscountCurve`.
- Persist contractual data only. For `Serializable` and `CommonObject`, keep stable `@serializable` names and chain `@upgrade` migrations. Follow the [versioning and frozen-fixture rules](packages/common/src/quant_toolkit/common/object/README.md) before changing a document schema.
- `common/math/line.py` provides `Line1d` for curves, fixings, and paths. Convert dates to float offsets outside the math layer. Choose interpolation in `common/math/interpolation.py` and extrapolation per side. Reuse `with_y` for new values on fixed nodes. See [Line1d examples](docs/curves_line1d.md).
- For preallocated NumPy storage, check `ArrayBuffer`, `ExpandableArrayBuffer`, and `PaginatedArrayBuffer` in `common/array_buffer.py`.

### Finance boundaries

- Build from `dates` through `conventions`, `markets`, `instruments`, and `pricing`. Keep curve keys and index families in `finance/conventions/` and leg/product conventions in `finance/instruments/conventions/`. Keep curve math independent of instruments.
- `Date.toordinal()` and C++ date kernels count days since 1970-01-01. Use `datetime64[D]` arrays for ordinal calendar operations. `Calendars()` is a singleton registry. `StaticCalendar.ordinal` caches business-day tables and roll offsets. Preserve range errors and invalidation when holidays change. See [ordinal calendar notes](docs/ordinal_calendar_notes.md).
- `Term` parses tenors such as `5D`, `3M`, and `1Y` and supports NumPy operations. Date arithmetic dispatches through `finance/dates/term/term_math_registry.py`. Reuse the existing enums for frequency, business-day convention, direction, and roll.
- `DiscountCurve` operates on float day offsets. `ZeroCurve` uses `Line1d` in log-discount or zero-rate space. `CompositeCurve` combines weighted log discounts. Preserve `params`, `with_params`, and `log_df_affine` for engine sensitivities. Use `leaves()` and `replace()` to work with shared components. See the [curve reference](docs/curves/README.md).
- `YieldCurve` adds dates, a key, fixings, and projection conventions. `market[key]` returns that wrapper and `.zero_curve` exposes the math. Use `CurveKey` for projection keys (`USD.SOFR.1D`) and discount keys (`USD.STDCSA`). Each currency has a `YieldCurveGroup`. Register funding aliases on the same curve object to share its parameter block. See [curve architecture](docs/curve_architecture.md) and [market registration](docs/yield_curve_group_plan.md).
- `finance/calibration/` sits beside `pricing` and builds on its compiled programs and gradients. Risk templates reuse its quote instruments and `QuoteJacobian`, so calibration never imports `pricing/risk`. A `RiskTemplate` needs only a market and instruments, not a calibration result.
- Follow the [pricing flow](docs/pricing_architecture.md) from instrument to compiled `PricingProgram` to reprice. Preserve [engine selection](docs/engine_selection.md) so valuation and risk use the same backend.

## DAG and financial math

- Share one domain-agnostic DAG engine across domains. Separate topology (`Dag`), computation definitions (`Graph`), and execution state/cached values (`Run`).
- When adding graph builders for pricing, calibration, schedules, or instrument compilation, keep domain decisions in the builder.
- Keep financial calculations as ordinary, independently testable Python functions. Use `@graph.compute` or `graph.compute(fn)` for named formulas. Declare external inputs with `graph.input(key)`. Use `@graph.node(key, *needs)` for generated keys or restricted `View` access. Never inspect signatures or discover dependencies in the execution hot path.
- Validate dependencies and cycles before execution. Reuse frozen topology and execution plans. Cache shared calculations within the appropriate run/scenario. Scenario forks must invalidate affected descendants without leaking cached values.
- Treat values shared across forks as immutable. Enforce declared reads through nested forks, including cache hits.
- Check [DAG designs](docs/dags/) against [dag.py](packages/common/src/quant_toolkit/common/dag.py) and [graph.py](packages/common/src/quant_toolkit/common/graph.py) before relying on a proposed API or domain integration.

## Performance

- Low latency is a design requirement. Separate setup/compilation from execution.
- Prefer contiguous typed arrays, batched operations, and NumPy/Numba kernels. Use other existing backends where appropriate. Avoid per-instrument Python loops, repeated allocations, reflection, and unnecessary object construction in hot paths.
- Reuse static geometry and intermediate computations. Keep profiling opt-in.
- Benchmark material hot-path changes with representative workloads and preserve numerical parity. Do not trade correctness for unmeasured performance gains.

## Code quality and documentation

- Follow existing package layout, naming, typing, and API conventions. Keep code focused, readable, and appropriately typed. Avoid needless wrappers and frameworks.
- Reserve leading underscores for names used only within their defining class or module. Give shared modules, functions, and attributes ordinary names, even when they are omitted from package exports.
- Use NumPy-style (numpydoc) docstrings for modules, classes, functions, and methods as applicable. Document financial formulas, assumptions, units, conventions, array shapes, and non-obvious numerical behavior where relevant.
- Use explicit annotations and existing package aliases such as `DateType` and `FloatArray`, or NumPy's `NDArray` and `DTypeLike`. Declare public exports once in the package `__init__.py`. Keep `__all__` out of implementation modules.
- Follow Ruff's Python 3.12 target, 120-column width, four-space indentation, and double quotes. Run `ruff check .` and `ruff format --check .` before completion. Discovery covers `packages/**/*.py`. Pass changed Python files outside that tree explicitly. Limit formatting edits to the task.

## Testing

- Unit tests are required for new behavior and bug fixes. Use pytest and follow the existing test layout, naming, fixtures, and assertion conventions.
- Keep tests focused, deterministic, and independent. Use parametrization for meaningful variants and cover boundary cases, failure paths, and regressions.
- For financial/numerical code, test against analytical results, independent reference implementations, or established benchmarks. Use explicit justified tolerances. Test scalar/batch and backend parity where applicable.
- Test DAG dependency validation, caching, and scenario isolation when affected.
- Run relevant unit tests during development and the broader affected suite before completion. Report the commands run and any failures or checks not performed.

### Test commands and helpers

Root pytest discovery covers common and finance under `src/quant_toolkit/<portion>/tests/`. Mirror the source layout and pass other test paths explicitly. The `quant_toolkit.common.testing` base classes `UnitTest`, `IntegrationTest`, `RegressionTest`, and `PerformanceTest` apply their respective pytest markers. Reuse `numpy_array_asserts.py` and `expects_loader.py` for array comparisons and expected data.

```bash
python -m pytest
python -m pytest -m unit
python -m pytest -m "unit and datemath" --no-cov
python -m pytest packages/finance/src/quant_toolkit/finance/tests/unit/dates/test_date.py --no-cov
python -m pytest -m performance --no-cov -s
```

- Default runs collect branch coverage with an 80% threshold and write HTML to `pytest-reports/cov-reports/`. Use `--no-cov` for focused checks and timings. See the root pytest configuration for registered markers.
- Pin numbers with `TableRegressionRunner` from `common/testing/regression.py`: supply `load_inputs` and `execute`, and it stores and compares the tables. [test_layers.py](packages/finance/src/quant_toolkit/finance/tests/regression/test_layers.py) covers calibration, pricing and risk separately. Run it before and after a refactor. Set `REGRESSION_UPDATE_EXPECTS=1` only for a deliberate refresh and review changes under `tests/regression/expects/`.
- Use `Benchmark` and `BenchmarkSuite` from `common/testing/benchmark.py` for correctness checks and comparisons against a baseline. Reports go to `pytest-reports/benchmarks/`. Coverage disables stored-ratio checks. Set `BENCHMARK_UPDATE_EXPECTS=1` only for a deliberate refresh and review changes under `tests/performance/expects/`.

## Working in this repository

Read the relevant implementation, tests, and local guidance before editing. Keep changes scoped, preserve unrelated work, and avoid breaking public APIs without justification. Prefer incremental, tested improvements over large rewrites.
