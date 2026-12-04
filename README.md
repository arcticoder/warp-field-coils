# warp-field-coils

Research code for electromagnetic coil design and field-optimisation experiments, connected to the LQG metric-engineering work in [lqg-ftl-metric-engineering](https://github.com/arcticoder/lqg-ftl-metric-engineering) and [enhanced-simulation-hardware-abstraction-framework](https://github.com/arcticoder/enhanced-simulation-hardware-abstraction-framework).

This is simulation and prototype software. It has not been validated against hardware, and it is not a safety system. Several files and docs in this repo describe results from the author's own runs; treat those as unverified unless you reproduce them yourself.

## What is here

| Area | Location | Purpose |
|---|---|---|
| Field solver | `src/field_solver/` | Electromagnetic field computation, including polymer-corrected terms |
| Coil optimiser | `src/coil_optimizer/` | Coil geometry and current optimisation |
| Control | `src/control/` | Multi-axis steering and trajectory controllers |
| Hardware interface | `src/hardware/` | Real-time control interfaces (simulated unless connected to hardware) |
| Integration | `src/integration/` | Interfaces to other repositories |
| Research scripts | `research/` | Prototype scripts for the subspace transceiver, force-field grid, medical tractor array and imaging concepts |
| Validation | `validation/`, `tests/` | Test and validation scripts |
| Docs | `docs/` | Design notes and reports (many are historical status summaries) |

## Setup

Python 3.13 or later is used in the author's runs.

```bash
pip install -r requirements.txt
```

## Running

```bash
# Basic field optimisation demo
python demos/basic_field_optimization.py

# Unified pipeline, using the example configuration
python run_unified_pipeline.py --config examples/example_config.json

# Test suite
pytest tests/
```

Other demos are in `examples/` (for example `lqg_holodeck_demo.py` and `lqg_subspace_demo.py`).

## Limitations

- Results depend on the model assumptions, solver settings and parameters in each script. They are not calibrated against measurements.
- Polymer-correction and backreaction terms follow the model in `docs/LQG_POLYMER_ENHANCEMENT.md`. That model has not been independently verified.
- The `research/` modules are concept prototypes, not operational systems.

## Licence

See [LICENSE](LICENSE).
