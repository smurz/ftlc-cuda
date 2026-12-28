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
