# omai: the single interface for routine work. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

MISE := mise exec --
PNPM := $(MISE) pnpm
NODE := $(MISE) node
UV := $(MISE) uv

PACKAGES := engine render meta

.PHONY: help
help: ## List targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

.PHONY: setup
setup: ## Install tools (mise), JS dependencies (pnpm) and the Python dev environment (uv)
	mise install
	$(PNPM) install
	$(UV) sync --group dev

.PHONY: barrels
barrels: ## Regenerate index.ts barrels and the module map
	$(NODE) scripts/barrels.ts

.PHONY: barrels-check
barrels-check: ## Fail if any barrel is stale
	$(NODE) scripts/barrels.ts --check

.PHONY: agent-index
agent-index: ## Regenerate the agent index (llms.txt, packages/{engine,render}/llms.txt and index/) from the @index tags
	$(NODE) scripts/agent-index.ts

.PHONY: agent-index-check
agent-index-check: ## Fail if the agent index is stale or an @index tag is invalid
	$(NODE) scripts/agent-index.ts --check

.PHONY: api-surface
api-surface: ## Regenerate docs/api-surface.txt, the digest of every export's name and signature (the guard of a refactor)
	$(NODE) scripts/api-surface.ts

.PHONY: api-surface-check
api-surface-check: ## Fail if the public surface differs from docs/api-surface.txt (ARGS="--compare <full file>" for a diff)
	$(NODE) scripts/api-surface.ts --check

.PHONY: readme-examples
readme-examples: ## Run the programs in examples/ and write their figures, tapes and index (ARGS="<name>..." for some)
	$(NODE) scripts/readme-examples.ts $(ARGS)

.PHONY: readme-examples-check
readme-examples-check: ## Run the programs in examples/ into a temporary directory and fail if the files there differ (stale figures)
	$(NODE) scripts/readme-examples.ts --check

.PHONY: layers
layers: ## Check layering: no import cycles between domains, the tiers of the core, no new file cycles, the package rules
	$(NODE) scripts/layers.ts

.PHONY: lint
lint: ## Lint TypeScript (Biome), banned globals, hand-built arrays (shown code, and the per-domain ratchet), restated types, and Python (ruff)
	$(PNPM) exec biome check .
	$(NODE) scripts/banned.ts
	$(NODE) scripts/array-ratchet.ts
	$(NODE) scripts/type-definitions.ts --check
	$(UV) run --group dev ruff check oracle scripts
	$(UV) run --group dev ruff format --check oracle scripts

.PHONY: array-ratchet
array-ratchet: ## Lower the per-domain baseline of hand-built arrays in the engine (scripts/array-ratchet.json) to the counts now
	$(NODE) scripts/array-ratchet.ts --update

.PHONY: format
format: ## Format TypeScript and Python
	$(PNPM) exec biome check --write .
	$(UV) run --group dev ruff format oracle scripts

.PHONY: typecheck
typecheck: ## Type-check every package (tsc) and the oracle (pyright)
	@for p in $(PACKAGES); do echo "tsc $$p"; $(PNPM) --dir packages/$$p exec tsc -p tsconfig.json --noEmit || exit 1; done
	@echo "tsc apps/site"; $(PNPM) --dir apps/site exec tsc -p tsconfig.json --noEmit
	@echo "tsc apps/pocs"; $(PNPM) --dir apps/pocs exec tsc -p tsconfig.json --noEmit
	@echo "tsc scripts and config"; $(PNPM) exec tsc -p tsconfig.json
	$(UV) run --group dev --group oracle-core --group oracle-torch --group oracle-prob --group oracle-rl --group oracle-vision pyright oracle

.PHONY: test
test: ## Run unit, property, golden and type tests (Node)
	$(PNPM) exec vitest run

.PHONY: test-watch
test-watch: ## Run tests in watch mode
	$(PNPM) exec vitest

.PHONY: coverage
coverage: ## Run tests with coverage thresholds
	$(PNPM) exec vitest run --coverage

.PHONY: fixtures
fixtures: ## Regenerate golden fixtures from the Python oracle (needs the oracle groups)
	$(UV) run --group oracle-core --group oracle-torch --group oracle-prob --group oracle-rl --group oracle-vision python -m omai_oracle generate

.PHONY: fixtures-check
fixtures-check: ## Regenerate fixtures to a temporary directory and fail on any difference
	$(UV) run --group oracle-core --group oracle-torch --group oracle-prob --group oracle-rl --group oracle-vision python -m omai_oracle check

.PHONY: manifest
manifest: ## Rebuild fixtures/manifest.json from the fixture files (for merge conflicts; runs no case module)
	$(UV) run --group oracle-core python -m omai_oracle manifest

.PHONY: examples
examples: ## Run every @example of the engine core and check its `// =>` lines (ARGS="--only stats" etc.)
	$(NODE) scripts/examples.ts $(ARGS)

.PHONY: ep-check
ep-check: ## The expectation propagation suite in one command (setups, coverage, gaps, evidence, programs, message passing, the compiler, and the generated status page) with a 60 s test timeout
	OMAI_TEST_TIMEOUT=60000 $(PNPM) exec vitest run ep- message-passing probprog/model probprog/inference
	$(MAKE) ep-report-check

.PHONY: ep-compiler-doc
ep-compiler-doc: ## Write docs/probprog/compiler-mappings.md (what the model-to-factor-graph compiler maps) from its mapping tables
	$(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-compiler-doc.ts

.PHONY: ep-compiler-doc-check
ep-compiler-doc-check: ## Fail when docs/probprog/compiler-mappings.md is out of date
	$(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-compiler-doc.ts --check

.PHONY: ep-report
ep-report: ## Write docs/probprog/ep-status.md from the code (operators, coverage, gaps, atoms); about 1 minute
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-report.ts

.PHONY: ep-report-check
ep-report-check: ## Fail when docs/probprog/ep-status.md is out of date or the atlas ep-priors.md names an atom that does not run
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-report.ts --check

.PHONY: probprog-validate
probprog-validate: ## Periodic heavy validation of probabilistic programming (SBC, agreement, Geweke); writes docs/probprog/results (ARGS="--only sbc --scale 2" or "--check"); not part of verify or check
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/probprog-validate.ts $(ARGS)

.PHONY: ep-digest
ep-digest: ## Compute the EP digest (every atom, benchmark model and program: compiled graphs, verdicts, beliefs, evidence, registry) into .cache/ep-digest/ (ARGS="--only gaussian")
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-digest.ts $(ARGS)

.PHONY: ep-digest-check
ep-digest-check: ## Compare the EP digest to docs/probprog/ep-digest.json and say what moved; exit 1 on a change (ARGS="--exact", "--bits", "--only <name>", "--accept" for a deliberate change)
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-digest.ts --check $(ARGS)

.PHONY: vi-digest
vi-digest: ## Compute the VI digest (every target of the variational suite against every setting of the registry's default grid: verdicts and numbers, and the registry) into .cache/vi-digest/ (ARGS="--only gaussian-2d")
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/vi-digest.ts $(ARGS)

.PHONY: vi-digest-check
vi-digest-check: ## Compare the VI digest to docs/probprog/vi-digest.json and say what moved; exit 1 on a change (ARGS="--exact", "--bits", "--only <name>", "--fast" for the cheapest target of each difficulty with every setting, "--all", "--accept" for a deliberate change); the full grid takes tens of minutes
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/vi-digest.ts --check $(ARGS)

.PHONY: vi-report
vi-report: ## Write docs/probprog/vi-status.md from the code and the committed digest (registry counts, targets, the matrix of the default grid, the gaps; ARGS="--live" measures the matrix again, several minutes; ARGS="--digest <file>" reads a digest that is not yet accepted)
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/vi-report.ts $(ARGS)

.PHONY: vi-report-check
vi-report-check: ## Fail when docs/probprog/vi-status.md is out of date, or a wrong or diverged cell of the matrix is claimed by no gap (ARGS="--live" measures the matrix again)
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/vi-report.ts --check $(ARGS)

.PHONY: ep-perf
ep-perf: ## Measure the EP performance (grid integrator, operators per call, ~26 runs end to end, time share per operator, calibration) and write docs/probprog/ep-perf.json and ep-perf.md; about 10 minutes, heavy and periodic, run it on a quiet machine (ARGS="--survey" times every item once, ARGS="--only <keys>" measures a part and writes nothing)
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-perf.ts $(ARGS)

.PHONY: ep-perf-check
ep-perf-check: ## Re-measure and fail when anything is slower than docs/probprog/ep-perf.json by more than 1.5x after normalising by the calibration (ARGS="--only item/atom/gaussian,grid/", "--ratio 2"); not part of verify or check
	nice -n 15 $(NODE) --conditions=source --experimental-transform-types --no-warnings scripts/ep-perf.ts --check $(ARGS)

.PHONY: build
build: barrels ## Build all packages
	@for p in $(PACKAGES); do $(PNPM) --dir packages/$$p run build || exit 1; done

.PHONY: pack
pack: build ## Build every package and pack it into tarballs/ (what a release would publish), with their sizes
	@rm -rf tarballs && mkdir -p tarballs
	@for p in $(PACKAGES); do $(PNPM) --dir packages/$$p pack --pack-destination $(CURDIR)/tarballs || exit 1; done
	@ls -l tarballs | awk 'NR>1 {printf "%10.2f MB  %s\n", $$5/1e6, $$9}'

.PHONY: release
release: ## Release the last released version + 0.0.1: bump the packages, commit and tag (ARGS="--dry-run" to preview, ARGS="--push" to publish)
	$(NODE) scripts/release.ts $(ARGS)

.PHONY: pocs
pocs: ## Serve the proofs of concept (live single-page demos kept out of the site) at http://localhost:5310
	$(PNPM) --dir apps/pocs exec vite

.PHONY: docs-catalogue
docs-catalogue: ## Precompile the docs catalogue into apps/site/.generated/docs (skipped when newer than the sources)
	$(NODE) apps/site/plugins/build-docs.ts --if-stale

.PHONY: dev
dev: docs-catalogue ## Serve the site (gallery and docs) at http://localhost:5300 with hot reload
	$(PNPM) --dir apps/site exec vite

.PHONY: thumbs
thumbs: docs-catalogue ## Make the missing gallery thumbnails in apps/site/public/thumbs (ARGS="--force" for all, "--only axes" for a section; needs Chrome)
	$(NODE) scripts/thumbs.ts $(ARGS)

.PHONY: site-smoke
site-smoke: docs-catalogue ## Open every Guide, Examples and gallery page in headless Chrome; report errors and dead controls (ARGS="--url <site>", "--only guide", "--out <dir>"; needs Chrome)
	$(NODE) scripts/site-smoke.ts $(ARGS)

.PHONY: site
site: docs-catalogue ## Build the site into apps/site/dist
	$(PNPM) --dir apps/site exec vite build

.PHONY: verify
verify: ## Checks scoped to what changed against BASE (default main): the gate for commits and merges
	$(NODE) scripts/verify.ts --base $(or $(BASE),main)

.PHONY: check
check: barrels-check agent-index-check layers api-surface-check lint typecheck test examples readme-examples-check ## Everything, every test (periodic full run; `verify` is the per-change gate)

.PHONY: clean
clean: ## Remove build outputs
	$(PNPM) -r exec rm -rf dist
	rm -rf coverage
