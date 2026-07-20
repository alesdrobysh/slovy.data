# slovy.data — data pipelines for slovy.games
# Run `make` to see all targets. The repo venv is used automatically (no activation needed).

PYTHON   := venv/bin/python
DIMS     ?= 384
WORD     ?= слова

.DEFAULT_GOAL := help

## help: show this help
.PHONY: help
help:
	@echo "slovy.data — data pipelines for slovy.games"
	@echo ""
	@echo "Setup:"
	@echo "  make setup              create venv, install deps, init slouniki submodule"
	@echo "  make validate           verify versioned data integrity"
	@echo ""
	@echo "Pobach:"
	@echo "  make embed              BE→EN translate + embed new words (needs POBACH_GEMINI_API_KEY)"
	@echo "  make compress [DIMS=384]  PCA + Int8 quantize → output/gemini_translated_compressed/"
	@echo "  make targets            regenerate target pool (LLM, needs API key)"
	@echo "  make check WORD=клон    show semantic neighbors of a word"
	@echo "  make umap               2D UMAP coords → output/.../coords.bin"
	@echo ""
	@echo "Valoshka:"
	@echo "  make puzzles            generate puzzles → output/spelling_bee/"
	@echo ""
	@echo "Vocabulary (one-time source builds):"
	@echo "  make db                 build SQLite DBs from sources/ (grammardb + klyshka)"
	@echo ""
	@echo "Publishing (to the versioned dirs; deploying to ../slovy.games is manual):"
	@echo "  make publish [DIMS=384] copy current outputs → pobach/data + valoshka/data"
	@echo ""
	@echo "  make clean              remove __pycache__"

## setup: create venv, install dependencies, init submodules
.PHONY: setup
setup:
	python3.13 -m venv venv
	venv/bin/pip install --upgrade pip
	venv/bin/pip install -r requirements.txt
	git submodule update --init --recursive
	@echo ""
	@echo "✅ Setup complete. Place a GrammarDB release at sources/grammardb (see README)."

## validate: check versioned data integrity
.PHONY: validate
validate:
	$(PYTHON) tools/validate_data.py

## embed: translate + embed new vocabulary words (incremental, uses Gemini API)
.PHONY: embed
embed:
	$(PYTHON) pobach/scripts/generate_gemini_translated_embeddings.py

## compress: PCA + Int8 quantization of the embeddings (DIMS=384)
.PHONY: compress
compress:
	$(PYTHON) pobach/scripts/compress_gemini_embeddings.py $(DIMS)

## targets: regenerate the Pobach target pool (LLM curation)
.PHONY: targets
targets:
	$(PYTHON) pobach/scripts/generate_targets.py

## check: show semantic neighbors (WORD=клон)
.PHONY: check
check:
	$(PYTHON) pobach/scripts/check_neighbors.py $(WORD)

## umap: generate 2D UMAP coordinates from compressed embeddings
.PHONY: umap
umap:
	$(PYTHON) pobach/scripts/generate_umap_coords.py

## puzzles: generate Valoshka puzzles
.PHONY: puzzles
puzzles:
	$(PYTHON) valoshka/scripts/generate_spelling_bee.py

## db: build SQLite databases from sources (one-time; needs sources/grammardb)
.PHONY: db
db:
	$(PYTHON) vocabulary/scripts/convert_grammardb_to_sqlite.py
	$(PYTHON) vocabulary/scripts/convert_html_dictionary.py

## publish: copy current outputs into the versioned data dirs
.PHONY: publish
publish:
	cp output/gemini_translated_compressed/$(DIMS)d/vectors.bin output/gemini_translated_compressed/$(DIMS)d/words.json pobach/data/
	cp output/ultimate_build/targets.json pobach/data/
	cp output/spelling_bee/puzzles.json valoshka/data/
	$(PYTHON) tools/validate_data.py
	@echo ""
	@echo "📦 Published. Deploy manually when ready:"
	@echo "   cp pobach/data/* ../slovy.games/src/data/"
	@echo "   cp valoshka/data/puzzles.json ../slovy.games/src/games/valoshka/data/"

## clean: remove __pycache__
.PHONY: clean
clean:
	find . -name __pycache__ -type d -not -path "./venv/*" -not -path "./sources/*" -exec rm -rf {} +
