# Run the APC -> TIDES converter. Needs Google credentials: run `glogin` first.
#
#   make convert          # ECR (route 400), every service date, to GCS
#   make convert-local    # the same, to output/ecr
#   make convert ROUTE=   # every route
#   make convert DATES="2025-09-02 2025-09-08..2025-09-12"

GCS_ROOT   := gs://calitp-analytics-data/data-analyses/tsp-analysis
APC_DIR    := $(GCS_ROOT)/SamTrans APC September October 2025 w Data Dict/SamTrans APC September October 2025 Separate
APC        := $(APC_DIR)/*_APC.csv
TIMEPOINTS := $(APC_DIR)/ecr_timepoints.csv
GCS_OUTPUT := $(GCS_ROOT)/samtrans_apc_tides

# the APC route to keep (empty for all), and its name in the output path
ROUTE ?= 400
NAME  ?= ecr
# service dates to keep: YYYY-MM-DD or YYYY-MM-DD..YYYY-MM-DD; empty for all
DATES ?=

CONVERT = uv run runbooks/convert_apc.py \
	--apc "$(APC)" \
	--timepoints "$(TIMEPOINTS)" \
	$(if $(ROUTE),--route $(ROUTE)) \
	$(if $(DATES),--dates $(DATES))

## convert to GCS: $(GCS_OUTPUT)/$(NAME)
convert:
	$(CONVERT) --output "$(GCS_OUTPUT)/$(NAME)"

## convert to output/$(NAME), for local runs of the notebooks
convert-local:
	$(CONVERT) --output "output/$(NAME)"

generate-test-data:
	uv run --group test pytest --vcr-record=all -q tests/converters/
	uv run --group test -m tests.data.generate

test:
	uv run --group test pytest
