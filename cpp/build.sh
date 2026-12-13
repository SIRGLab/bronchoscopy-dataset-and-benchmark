#!/usr/bin/env bash
# Builds libbronchovo, the bronchovo_eval CLI and the unit tests into cpp/build.
# Override the compiler with CXX=...
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
mkdir -p build
FLAGS="-std=c++17 -O2 -Wall -Wextra -Iinclude"
$CXX $FLAGS -fPIC -shared src/metrics.cpp -o build/libbronchovo.so
$CXX $FLAGS src/metrics.cpp tools/bronchovo_eval.cpp -o build/bronchovo_eval
$CXX $FLAGS src/metrics.cpp tests/test_metrics.cpp -o build/test_metrics
./build/test_metrics
