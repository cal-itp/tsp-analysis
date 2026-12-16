# tsp-analysis
Metrics development and related tasks for CalSTA-requested Transit Signal Priority (TSP) projects

## Background

In 2026, Caltrans published [a set of metrics](https://dot.ca.gov/cal-itp/tsp-performance-metrics) to be used for the evaluation of Transit Signal Priority Projects in California. We plan on implementing these metrics on state-funded demonstration projects across California, using this repository.

There are two TSP demonstration projects being supported by Caltrans, one in District 4 and one in District 5. Currently, we implement metrics only for the District 4 project using Automaed Passenger Counter (APC) data provided by the transit partner SamTrans, as well as with SamTrans' GTFS-Schedule. We convert this source data to TIDES data representing actual trips performed and two non-standard but simple files representing the schedule data. We then use this more standard data to implement metrics, so metric implementation does not differ for future projects with different data sources.

## How to Run

This project relies on the Caltrans data warehouse for GTFS-schedule data, so users must have access through an approved @dot.ca.gov login.

1. Open the devcontainer using VS Code (see [data-analyses](https://github.com/cal-itp/data-analyses/blob/main/.devcontainer/caltrans-setup.md)) for Caltrans-specific instructions).
2. Authenticate with `glogin`
3. Install dependencies with `uv sync --group runbook`
4. Convert existing APC data with `make convert`
5. Open and run the notebooks in [/runbooks/](./runbooks/) to view results

## Contributing

Please attempt to maintain the current file structure, as well as the pattern of converting raw data to a standardized sample, saved on GCP.

Before making commits, make sure you have Pre-Commit installed (`uv sync --all-groups` or `uv sync --group dev`).

Run tests with `make test`. If test behavior changed, re-record casettes with `make generate-test-data`.


- [./src/](./src) contains metric and TIDES implementation code.
  - [./converters/](./converters/) contains code to convert raw data to TIDES.
  - metrics/ contains actual metric information.
- [./tests/](./tests) contains tests.
- [/runbooks/](./runbooks/) contains scripts and notebooks to visualize metric outputs.
