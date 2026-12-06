CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Werror -pedantic
PYTHON ?= python3

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHLIB_EXT := dylib
    SHLIB_FLAGS := -dynamiclib
else
    SHLIB_EXT := so
    SHLIB_FLAGS := -shared -fPIC
endif

BUILD_DIR := cpp/build
SHLIB := $(BUILD_DIR)/libbounded_nearest.$(SHLIB_EXT)
CPP_TEST := $(BUILD_DIR)/test_bounded_nearest

.PHONY: all lib test-cpp test-py test bench clean

all: lib

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

lib: $(SHLIB)

$(SHLIB): cpp/bounded_nearest.cpp cpp/bounded_nearest.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(SHLIB_FLAGS) -o $@ cpp/bounded_nearest.cpp

$(CPP_TEST): cpp/test_bounded_nearest.cpp cpp/bounded_nearest.cpp cpp/bounded_nearest.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ cpp/test_bounded_nearest.cpp cpp/bounded_nearest.cpp

test-cpp: $(CPP_TEST)
	./$(CPP_TEST)

test-py: lib
	PYTHONPATH=src $(PYTHON) -m pytest

test: test-cpp test-py

bench: lib
	PYTHONPATH=src $(PYTHON) benchmarks/run_benchmarks.py

clean:
	rm -rf $(BUILD_DIR) .pytest_cache
