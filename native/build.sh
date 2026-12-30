#!/bin/sh
# Usage: native/build.sh llama.cpp-source llama.cpp-bin [output-dir]
set -eu
src=$(realpath "$1")
bin=$(realpath "$2")
out=${3:-build/native}
mkdir -p "$out"
here=$(dirname "$0")
# CC may include a compiler driver subcommand such as 'zig cc'.
${CC:-cc} -std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -fPIC -shared \
  -DGGML_BACKEND_DL -I"$src/ggml/include" -I"$src/ggml/src" ${CPPFLAGS:-} \
  "$here/backend.c" "$here/graphics.c" -L"$bin" -lggml -lggml-base \
  ${GL_LIBS:--lEGL -lGL} -lm -Wl,-z,defs -Wl,-rpath,'$ORIGIN' \
  -o "$out/libggml-helixcore.so"
${CC:-cc} -std=c11 -O2 -Wall -Wextra -I"$src/ggml/include" ${CPPFLAGS:-} \
  "$here/check.c" -L"$bin" -lggml -lggml-base -lm -o "$out/helix-check"
