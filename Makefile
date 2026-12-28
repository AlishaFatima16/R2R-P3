PYTHON ?= python
PROJECT = "$(PYTHON)" -m r2r_project
.DEFAULT_GOAL := help

# Options are supplied explicitly, e.g. make tune ARGS="--run opt1".
TASKS := test validate prepare baseline tune train evaluate predict mlflow demo reproduce integration-check
.PHONY: help install $(TASKS)
help:
	@echo Project 3: install $(TASKS)
	@echo For options use python -m r2r_project --help after installation

install:
	@"$(PYTHON)" -m pip install -e ".[dev]"

$(TASKS):
	@$(PROJECT) $@ $(ARGS)
