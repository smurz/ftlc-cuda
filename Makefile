# FTLC 0.4.26 is the default C compiler. Override CC for an independent build.
FTLC ?= ftlc
ifeq ($(origin CC),default)
CC := $(FTLC)
endif
CFLAGS ?= -O3 -std=c17
CPPFLAGS += -D_GNU_SOURCE
SOURCES := $(sort $(wildcard src/*.c))
HEADERS := $(wildcard src/*.h src/*.inc)
OUTPUT ?= build/ftlc-cuda
PREFIX ?= /usr/local

.PHONY: all install
all: $(OUTPUT)
$(OUTPUT): $(SOURCES) $(HEADERS) Makefile
	mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SOURCES) -o $@
install: $(OUTPUT)
	install -Dm755 $(OUTPUT) $(DESTDIR)$(PREFIX)/bin/ftlc-cuda

# NVIDIA ships a host ELF archive. FTLC can only link its own objects.
API_CC ?= gcc
CUDA_HOME ?= /usr/local/cuda
NVPTXCOMPILER ?= $(CUDA_HOME)
API_LIB ?= $(firstword $(wildcard $(NVPTXCOMPILER)/lib*/libnvptxcompiler_static.a))
API_OUTPUT ?= build/ftlc-cuda-api

.PHONY: api
api: $(API_OUTPUT)
$(API_OUTPUT): $(SOURCES) $(HEADERS) Makefile $(API_LIB)
	@test -f "$(API_LIB)" || { echo "Set NVPTXCOMPILER to the NVIDIA PTX Compiler SDK directory" >&2; exit 1; }
	mkdir -p $(@D)
	$(API_CC) $(CPPFLAGS) $(CFLAGS) -DFTLC_PTX_API -pthread -I$(NVPTXCOMPILER)/include \
		$(SOURCES) $(API_LIB) -lm -ldl -lstdc++ -o $@
