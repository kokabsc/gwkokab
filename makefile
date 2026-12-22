ENV_VARS        := RAYON_NUM_THREADS=2 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_DOWNLOADS=4
PIP             := pip
UV              := uv
TARGET          := gwkokab
PIP_FLAGS       ?=
EXTRA           ?=
GROUP           ?=

comma := ,
empty :=
space := $(empty) $(empty)

EXTRA_FLAGS     := $(if $(EXTRA),$(addprefix --extra ,$(subst $(comma),$(space),$(EXTRA))))
GROUP_FLAGS     := $(if $(GROUP),$(addprefix --group ,$(subst $(comma),$(space),$(GROUP))))
PIP_FLAGS_LIST  := $(subst $(comma),$(space),$(PIP_FLAGS))

.DEFAULT_GOAL   := help
.PHONY: all install uninstall cache_clean help docs test check-uv

install: uninstall check-uv
	GWKOKAB_DEV_BUILD=1 $(ENV_VARS) $(UV) $(PIP) install . \
		$(PIP_FLAGS_LIST) -r pyproject.toml \
		$(EXTRA_FLAGS) $(GROUP_FLAGS)

uninstall: check-uv
	@$(UV) $(PIP) uninstall $(TARGET) 2>/dev/null || true

cache_clean: check-uv
	$(UV) cache clean

docs: install
	$(MAKE) -C docs html

test: check-uv
	$(UV) run --no-sync pytest tests

check-uv:
	@command -v $(UV) >/dev/null 2>&1 || { echo >&2 "Error: $(UV) is not installed."; exit 1; }
