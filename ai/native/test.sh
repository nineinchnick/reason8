#!/usr/bin/env bash
# Compile and run the tests of the parts of the library that need no engine:
# the command budget, the choice, the bot's own orders, the event file, the
# army's state and pings, the sharing of builders, the learned retreat's
# inputs, and the neural policy, the
# army model, the player army models and the army's general against their
# test vectors (tests/models). build.sh runs it with the compiler of the
# library before every build, CI with the system's compiler.
#
#   ai/native/test.sh [--windows] <work dir> <json lib> <compiler> [option ...]
#
# <json lib> is the folder with BARb's jsoncpp (json/jsoncpp.cpp, json/json.h),
# src/lib of its sources. Everything after it is the compiler's command: its
# own options (a sanitizer's, say) come before the ones the tests are always
# compiled with. The programs are left in <work dir>.
#
# --windows is for a compiler that makes Windows programs (MinGW): they are
# linked statically, and run only where Windows programs run (WSL).
set -euo pipefail

windows=
if [ "${1:-}" = --windows ]; then
	windows=1
	shift
fi
work_dir=$(realpath "${1:?work dir}")
json_lib=$(realpath "${2:?json lib: src/lib of the sources of BARb}")
shift 2
compiler=("$@")
if [ ${#compiler[@]} = 0 ]; then
	echo "test.sh needs the compiler's command after the json lib" >&2
	exit 1
fi
here=$(dirname "$(realpath "$0")")
models=$(realpath -m "$here/../../tests/models")
ort_platform=linux
ort_lib=libonnxruntime.so.1
run=1
if [ -n "$windows" ]; then
	ort_platform=windows
	ort_lib=onnxruntime.dll
	if [ ! -e /proc/sys/fs/binfmt_misc/WSLInterop ]; then
		run=
	fi
fi
mkdir -p "$work_dir"
cd "$work_dir"

jobs=${TEST_JOBS:-$(nproc 2>/dev/null || echo 4)}
if ! [[ "$jobs" =~ ^[1-9][0-9]*$ ]]; then
	echo "TEST_JOBS must be a positive integer, got: $jobs" >&2
	exit 1
fi

ort_dir=$work_dir/onnxruntime
"$here/fetch_onnxruntime.sh" "$ort_platform" "$ort_dir"
if ! cmp -s "$ort_dir/$ort_lib" "$work_dir/$ort_lib"; then
	cp "$ort_dir/$ort_lib" "$work_dir/$ort_lib"
fi

policy_vec_1=$models/policy_vectors.json
policy_vec_2=$models/policy_attention_vectors.json
army_vec=$models/army_vectors.json
army_control=$models/army_control
army_general=$models/army_general
if [ -n "$windows" ] && [ -n "$run" ]; then
	policy_vec_1=$(wslpath -w "$policy_vec_1")
	policy_vec_2=$(wslpath -w "$policy_vec_2")
	army_vec=$(wslpath -w "$army_vec")
	army_control=$(wslpath -w "$army_control")
	army_general=$(wslpath -w "$army_general")
fi

cxx=${compiler[0]}
cxx_flags=""
if [ ${#compiler[@]} -gt 1 ]; then
	printf -v cxx_flags '%s ' "${compiler[@]:1}"
	cxx_flags=${cxx_flags% }
fi

cmake_args=(
	-S "$here/tests"
	-B "$work_dir/test-build"
	"-DCMAKE_CXX_COMPILER=$cxx"
	"-DNATIVE_DIR=$here"
	"-DJSON_LIB=$json_lib"
	"-DORT_INCLUDE=$ort_dir/include"
	"-DOUTPUT_DIR=$work_dir"
	"-DPOLICY_VECTORS=$policy_vec_1;$policy_vec_2"
	"-DARMY_VECTORS=$army_vec"
	"-DARMY_CONTROL=$army_control"
	"-DARMY_GENERAL=$army_general"
	"-DTEST_POLICY_ASAN_OPTIONS=${ASAN_OPTIONS:+$ASAN_OPTIONS:}detect_leaks=0"
)
if [ -n "$cxx_flags" ]; then
	cmake_args+=("-DCMAKE_CXX_FLAGS=$cxx_flags" "-DCMAKE_EXE_LINKER_FLAGS=$cxx_flags")
fi
if command -v ninja >/dev/null; then
	cmake_args+=(-G Ninja)
fi
if [ -n "$windows" ]; then
	cmake_args+=(-DCMAKE_SYSTEM_NAME=Windows)
fi

cmake "${cmake_args[@]}" >/dev/null
cmake --build "$work_dir/test-build" -j "$jobs"

if [ -z "$run" ]; then
	echo "the tests' .exe built but not run: this system runs no Windows programs" >&2
	exit 0
fi

ctest --test-dir "$work_dir/test-build" -j "$jobs" --output-on-failure
