# xks-id
#
#   make                  the engine (out/xksid, C17) and the interface (xksid-tui, Rust)
#   make out/xksid        the engine alone: needs a C compiler and nothing else
#   make check            the tests
#   make install          binaries to $(PREFIX)/bin, the service file to ~/.config/systemd/user
#   make hook-claude-code the model notice hook into ~/.claude/settings.json (needs jq)
#   make hook-codex       the model notice hook into ~/.codex/hooks.json (needs jq)
#   make hook-agy         the native AGY plugin into ~/.gemini/config/plugins/xks-id
#   make hook-omp [OMP_PROFILE=NAME]
#                         the model notice hook into an omp profile (the default one without a name)
#   make fetch-vectors    download the decision vectors (about 1 GB) to $(MODEL_DIR) and check them
#   make install-vectors VECTORS=DIR
#                         dvec.tok, dvec.vec.f32 and dvec.head from DIR to $(MODEL_DIR)
#
# Only for someone who builds a vector table from a decision model (docs/VECTORS.md).
# These tools link llama.cpp (b11960 or newer, built as shared libraries):
#   make distil LLAMA_DIR=/path/to/llama.cpp LLAMA_BUILD=/path/to/llama.cpp/build

CC        ?= cc
CFLAGS    ?= -std=c17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes -Werror
CXX       ?= g++
CXXFLAGS  ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror
PREFIX    ?= $(HOME)/.local
MODEL_DIR ?= $(HOME)/.local/share/xksid
UNIT_DIR  ?= $(HOME)/.config/systemd/user
VECTORS_URL ?= https://huggingface.co/Lasimeri/xks-id-vectors/resolve/main

XKSID_SRC = src/xksid/xksid.c src/xksid/art.c src/xksid/audit.c src/xksid/cal.c src/xksid/ipc.c \
            src/xksid/rules.c src/xksid/sanitize.c src/xksid/sha256.c src/xksid/tok.c src/xksid/vec.c \
            src/xksid/d1/d1_gguf.c src/xksid/d1/d1_kernels.c src/xksid/d1/d1_forward.c src/xksid/d1/d1_tok.c
XKSID_HDR = src/xksid/art.h src/xksid/audit.h src/xksid/cal.h src/xksid/ipc.h \
            src/xksid/rules.h src/xksid/sanitize.h src/xksid/sha256.h src/xksid/tok.h src/xksid/vec.h src/xksid/d1/d1_runner.h
TUI       = tui/target/release/xksid-tui

LLAMA_INC = -isystem $(LLAMA_DIR)/src -isystem $(LLAMA_DIR)/include -isystem $(LLAMA_DIR)/ggml/include \
            -isystem $(LLAMA_DIR)/common -isystem $(LLAMA_DIR)/vendor
LLAMA_LIB = -L$(LLAMA_BUILD)/bin -lllama-common -lllama -lggml-base -Wl,-rpath,$(LLAMA_BUILD)/bin

.PHONY: all tui check install hook-claude-code hook-codex hook-agy hook-omp fetch-vectors install-vectors distil
all: out/xksid tui

out/xksid: $(XKSID_SRC) $(XKSID_HDR)
	@mkdir -p out
	$(CC) $(CFLAGS) $(XKSID_SRC) -lm -pthread -o $@

tui:
	cd tui && cargo build --release --offline

out/xksid-fit: src/xksid/fit.c src/xksid/tok.c src/xksid/vec.c src/xksid/tok.h src/xksid/vec.h
	@mkdir -p out
	$(CC) $(CFLAGS) src/xksid/fit.c src/xksid/tok.c src/xksid/vec.c -lm -o $@

out/vec_test: tests/vec_test.c src/xksid/vec.c src/xksid/vec.h
	@mkdir -p out
	$(CC) $(CFLAGS) tests/vec_test.c src/xksid/vec.c -lm -o $@

# The window is made small so that it wraps several times within the test.
out/cal_test: tests/cal_test.c src/xksid/cal.c src/xksid/cal.h
	@mkdir -p out
	$(CC) $(CFLAGS) -DXC_WINDOW=2500 tests/cal_test.c src/xksid/cal.c -lm -o $@

check: out/xksid out/vec_test out/cal_test
	out/vec_test
	out/cal_test out/cal_test.f32
	sh tests/run.sh
	sh tests/notify.sh
	sh tests/stop.sh
	sh tests/compat.sh
	sh tests/v3.sh

install: all
	install -d $(PREFIX)/bin $(UNIT_DIR)
	install -m 755 out/xksid $(PREFIX)/bin/xksid
	install -m 755 $(TUI) $(PREFIX)/bin/xksid-tui
	install -m 644 integrations/systemd/xksid.service $(UNIT_DIR)/xksid.service
	@echo "installed. Nothing was started or enabled: docs/SETUP.md has the next steps."

# The harness hooks: each target changes one file of that harness and says which
# (integrations/wire.sh). Neither is part of install.
hook-claude-code:
	sh integrations/wire.sh claude-code

hook-codex:
	sh integrations/wire.sh codex

hook-agy:
	sh integrations/wire.sh agy

hook-omp:
	sh integrations/wire.sh omp $(OMP_PROFILE)

# An interrupted download continues where it stopped. The files are used only if all three
# match docs/vectors.sha256.
fetch-vectors:
	install -d $(MODEL_DIR)
	for f in dvec.tok dvec.head dvec.vec.f32; do \
		curl --location --fail --continue-at - --output $(MODEL_DIR)/$$f $(VECTORS_URL)/$$f || exit 1; \
	done
	cd $(MODEL_DIR) && sha256sum --check $(CURDIR)/docs/vectors.sha256

install-vectors:
	@test -n "$(VECTORS)" || { echo "set VECTORS to the directory that holds dvec.tok, dvec.vec.f32 and dvec.head"; exit 1; }
	install -d $(MODEL_DIR)
	install -m 644 $(VECTORS)/dvec.tok $(VECTORS)/dvec.vec.f32 $(VECTORS)/dvec.head $(MODEL_DIR)/

distil: out/xksid-distil out/xksid-tokpack out/xksid-fit

out/xksid-tokpack: src/distil/xksid-tokpack.cpp
	@test -n "$(LLAMA_DIR)" -a -n "$(LLAMA_BUILD)" || { echo "set LLAMA_DIR and LLAMA_BUILD"; exit 1; }
	@mkdir -p out
	$(CXX) $(CXXFLAGS) $(LLAMA_INC) $< $(LLAMA_LIB) -o $@

out/xksid-distil: src/distil/xksid-distil.cpp
	@test -n "$(LLAMA_DIR)" -a -n "$(LLAMA_BUILD)" || { echo "set LLAMA_DIR and LLAMA_BUILD"; exit 1; }
	@mkdir -p out
	@printf '%s\n' -xc++ $(CXXFLAGS) $(LLAMA_INC) > src/distil/compile_flags.txt
	$(CXX) $(CXXFLAGS) $(LLAMA_INC) $< $(LLAMA_LIB) -o $@
