# slovy.data — data pipelines for slovy.games
# Run `make` to see all targets. The repo venv is used automatically (no activation needed).

PYTHON   := venv/bin/python
DIMS     ?= 384
WORD     ?= слова
GAME_DIR ?= ../slovy.games

.DEFAULT_GOAL := help

## help: show this help
.PHONY: help
help:
	@echo "slovy.data — data pipelines for slovy.games"
	@echo ""
	@echo "Setup:"
	@echo "  make setup              create venv, install deps, init slouniki submodule"
	@echo "  make test               run pipeline regression tests"
	@echo "  make validate           verify versioned data integrity"
	@echo "  make verify-game        require versioned data to match ../slovy.games byte-for-byte"
	@echo ""
	@echo "Pobach:"
	@echo "  make embed              BE→EN translate + embed new words (needs POBACH_GEMINI_API_KEY)"
	@echo "  make compress [DIMS=384]  PCA + Int8 quantize → output/gemini_translated_compressed/"
	@echo "  make targets            score target candidates (LLM, needs API key)"
	@echo "  make check WORD=клон    show semantic neighbors of a word"
	@echo "  make umap               2D UMAP coords → output/.../coords.bin"
	@echo ""
	@echo "Valoshka:"
	@echo "  make puzzles            generate puzzles → output/spelling_bee/"
	@echo ""
	@echo "Vocabulary (one-time source builds):"
	@echo "  make db                 build SQLite DBs from sources/ (GrammarDB + tsblm2022)"
	@echo ""
	@echo "Publishing (to the versioned dirs; deploying to ../slovy.games is manual):"
	@echo "  make publish [DIMS=384] copy current outputs → pobach/data + valoshka/data"
	@echo "  make deploy [GAME_DIR=../slovy.games] copy validated data into the game checkout"
	@echo ""
	@echo "  make clean              remove __pycache__"

## setup: create venv, install dependencies, init submodules
.PHONY: setup
setup:
	python3 -m venv venv
	venv/bin/pip install --upgrade pip
	venv/bin/pip install -r requirements.txt
	git submodule update --init --recursive
	git -C sources/slouniki sparse-checkout init --cone
	git -C sources/slouniki sparse-checkout set brs beldeu tsblm2022
	@echo ""
	@echo "✅ Setup complete. Place a GrammarDB release at sources/grammardb (see README)."

## validate: check versioned data integrity
.PHONY: validate
validate:
	$(PYTHON) tools/validate_data.py

## test: run pipeline regression tests
.PHONY: test
test:
	$(PYTHON) -m unittest discover -s tests -v

## verify-game: compare versioned artifacts with the slovy.games checkout
.PHONY: verify-game
verify-game: validate
	$(PYTHON) tools/verify_consumer_data.py --game-dir "$(GAME_DIR)"

## embed: translate + embed new vocabulary words (incremental, uses Gemini API)
.PHONY: embed
embed:
	$(PYTHON) pobach/scripts/generate_gemini_translated_embeddings.py \
		--translations pobach/translation_overrides.json

## compress: PCA + Int8 quantization of the embeddings (DIMS=384)
.PHONY: compress
compress:
	$(PYTHON) pobach/scripts/compress_gemini_embeddings.py $(DIMS)

## targets: score Pobach target candidates (final pool curation is intentional/manual)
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
	@echo "📦 Published. Deploy when ready:"
	@echo "   make deploy GAME_DIR=../slovy.games"

## deploy: validate and copy versioned artifacts into a slovy.games checkout
.PHONY: deploy
deploy: validate
	test -d "$(GAME_DIR)/src/data"
	test -d "$(GAME_DIR)/src/games/valoshka/data"
	cp pobach/data/vectors.bin pobach/data/words.json pobach/data/targets.json "$(GAME_DIR)/src/data/"
	cp valoshka/data/puzzles.json "$(GAME_DIR)/src/games/valoshka/data/"
	$(PYTHON) tools/verify_consumer_data.py --game-dir "$(GAME_DIR)"

## clean: remove __pycache__
.PHONY: clean
clean:
	find . -name __pycache__ -type d -not -path "./venv/*" -not -path "./sources/*" -exec rm -rf {} +
