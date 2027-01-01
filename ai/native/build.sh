#!/usr/bin/env bash
# Build BARb (CircuitAI) from source with the Reason8 command governor, the
# live state and the next orders, without root, for Linux x86-64 or Windows
# x86-64, from the engine source at the tag of the engine the library will
# run in. See docs/reference/in-game.md, "Our own build of BARb's library".
# `reason8 bot build` runs it.
#
#   ai/native/build.sh [--platform linux|windows] [--sources-only] <work dir> [engine tag] [engine commit]
#
# Linux (the default) builds with a conda-forge GCC 13 toolchain and BAR's
# prebuilt static libraries. Windows cross-compiles in BAR's own build image,
# the one the engine's release builds the Windows engine in, run by podman
# (or docker) without network.
#
# Leaves the library, stripped, at <work dir>/libSkirmishAI.so (Linux) or
# <work dir>/SkirmishAI.dll (Windows), and <work dir>/reason8_library.json,
# which says what it was built from: the platform, the engine tag and commit,
# and the SHA-256 of the library and of the files in ai/native.
#
# Everything downloaded is checked before it runs: micromamba and the
# toolchain packages against the SHA-256 recorded here and in toolchain.lock,
# the build image against the digest recorded in engine.sh, the sources
# against the commits recorded in engine.sh. A different engine tag needs its
# commit as the third argument; for Windows, check that windows_image is still
# the one that engine's release used.
#
# --sources-only stops after downloading and checking the sources (step 2),
# before any file of ours goes into them: the state to keep in a cache.
set -euo pipefail

here=$(dirname "$(realpath "$0")")
# shellcheck source=engine.sh
source "$here/engine.sh"

micromamba_version=2.10.0-0
micromamba_package_sha256=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b
micromamba_sha256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd

platform=linux
sources_only=
while :; do
	case ${1:-} in
	--platform)
		platform=${2:?--platform linux or windows}
		shift 2
		;;
	--sources-only)
		sources_only=1
		shift
		;;
	*) break ;;
	esac
done
case $platform in
linux)
	library_name=libSkirmishAI.so
	runtime_library_name=libonnxruntime.so.1
	;;
windows)
	library_name=SkirmishAI.dll
	runtime_library_name=onnxruntime.dll
	;;
*)
	echo "unknown platform $platform: linux or windows" >&2
	exit 1
	;;
esac

system="$(uname -s) $(uname -m)"
if [ "$system" != "Linux x86_64" ]; then
	echo "build.sh builds on Linux x86_64 only, this is $system" >&2
	exit 1
fi

work_dir=$(realpath "${1:?work dir}")
tag=${2:-$default_tag}
if [ "$tag" = "$default_tag" ]; then
	commit=${3:-$default_commit}
else
	commit=${3:?the commit of engine tag $tag}
fi
jobs=${JOBS:-4}
mkdir -p "$work_dir"
cd "$work_dir"

# Stop unless the checkout in directory $1 is at commit $2.
verify_commit() {
	local found
	found=$(git -C "$1" rev-parse HEAD)
	if [ "$found" != "$2" ]; then
		echo "$1 is at commit $found, expected $2" >&2
		exit 1
	fi
}

# 1. toolchain. Linux: GCC 13 (as BAR's own build image), CMake, Ninja,
#    headers; the glibc 2.17 sysroot keeps the library loadable where the
#    engine is (2.27). toolchain.lock lists the packages; micromamba checks
#    each one's SHA-256. Windows: the build image, with MinGW GCC 13, CMake,
#    Ninja and BAR's Windows libraries (mingwlibs64) inside; the container
#    runtime checks it against the digest when it pulls it
if [ -n "$sources_only" ]; then
	: # the sources need git only
elif [ "$platform" = windows ]; then
	if command -v podman >/dev/null; then
		# rootless podman: keep our user id inside, so the files stay ours
		container=(podman run --userns=keep-id)
	elif command -v docker >/dev/null; then
		container=(docker run)
	else
		echo "the Windows build needs podman or docker" >&2
		exit 1
	fi
	# The image already launches both compilers through ccache. Only use
	# a cache in the work directory mounted at the same path on both sides.
	if [[ ${CCACHE_DIR:-} = "$work_dir/"* && -z ${CCACHE_DISABLE:-} ]]; then
		container+=(-e CCACHE_DIR -e CCACHE_MAXSIZE -e CCACHE_COMPILERCHECK)
	else
		container+=(-e CCACHE_DISABLE=1)
	fi
	container+=(--rm --network=none --user "$(id -u):$(id -g)"
	-v "$work_dir:$work_dir:z" -v "$here:$here:ro,z" -w "$work_dir"
	-e JOBS="$jobs" "$windows_image")
elif [ ! -x tools/env/bin/x86_64-conda-linux-gnu-g++ ]; then
	mkdir -p tools/bin
	curl -fsSL -o tools/micromamba.tar.bz2 \
		"https://conda.anaconda.org/conda-forge/linux-64/micromamba-$micromamba_version.tar.bz2"
	echo "$micromamba_package_sha256  tools/micromamba.tar.bz2" | sha256sum --check --quiet
	# python3 unpacks it: tar needs bzip2, which not every host has
	python3 -c 'import sys, tarfile
with tarfile.open(sys.argv[1], "r:bz2") as package, open(sys.argv[2], "wb") as binary:
    binary.write(package.extractfile("bin/micromamba").read())' \
		tools/micromamba.tar.bz2 tools/micromamba.download
	echo "$micromamba_sha256  tools/micromamba.download" | sha256sum --check --quiet
	rm tools/micromamba.tar.bz2
	chmod +x tools/micromamba.download
	mv tools/micromamba.download tools/bin/micromamba
	MAMBA_ROOT_PREFIX=$work_dir/tools/mamba tools/bin/micromamba create -y -q \
		-p "$work_dir/tools/env" --file "$here/toolchain.lock"
fi
if [ "$platform" = linux ] && [ -z "$sources_only" ]; then
	export PATH=$work_dir/tools/env/bin:$PATH
fi

# 2. sources: the engine at the tag, BARb at the engine's submodule commit.
#    The engine commit fixes the commit of every submodule
if [ ! -d recoil ]; then
	git clone -q --depth 1 --branch "$tag" https://github.com/beyond-all-reason/RecoilEngine recoil.download
	verify_commit recoil.download "$commit"
	mv recoil.download recoil
	git -C recoil submodule update -q --init --recursive --depth 1 --jobs 4 \
		"${engine_submodules[@]}"
fi
verify_commit recoil "$commit"
if [ "$platform" = linux ]; then
	if [ ! -d spring-static-libs ]; then
		git clone -q --depth 1 --branch "$static_libs_branch" \
			https://github.com/beyond-all-reason/spring-static-libs.git spring-static-libs.download
		verify_commit spring-static-libs.download "$static_libs_commit"
		mv spring-static-libs.download spring-static-libs
	fi
	verify_commit spring-static-libs "$static_libs_commit"
fi
if [ -n "$sources_only" ]; then
	exit
fi

# 3. our changes: the governor, the live state, the next orders, the bot's
#    own orders and the army's answers (new files), ONNX Runtime C API headers,
#    the engine tag the library is built for, and the patches to BARb's own files
ort_dir=$work_dir/onnxruntime
"$here/fetch_onnxruntime.sh" "$platform" "$ort_dir"
rsync --checksum "$ort_dir/$runtime_library_name" "$work_dir/$runtime_library_name"

barb=recoil/AI/Skirmish/BARb
barb_commit=$(git -C recoil rev-parse "$commit:AI/Skirmish/BARb")
verify_commit "$barb" "$barb_commit"
added_source_file=0
native_sources=(
	"$here/AiOptions.h"
	"$here/Budget.h"
	"$here/Governor.h"
	"$here/Governor.cpp"
	"$here/LiveState.h"
	"$here/LiveState.cpp"
	"$here/Choice.h"
	"$here/Model.h"
	"$here/Network.h"
	"$here/OnnxPolicy.h"
	"$here/OnnxPolicy.cpp"
	"$here/Policy.h"
	"$here/ArmyModel.h"
	"$here/LiveEntities.h"
	"$here/EnemyUnits.h"
	"$here/EnemySightings.h"
	"$here/ModelInputs.h"
	"$here/OrderBook.h"
	"$here/OwnOrders.h"
	"$here/PlacesAndTargets.h"
	"$here/FactoryCounts.h"
	"$here/FactoryExit.h"
	"$here/FactoryHelp.h"
	"$here/FriendlyFrames.h"
	"$here/SiteSearch.h"
	"$here/Timing.h"
	"$here/WayOutOrder.h"
	"$here/WorkTask.h"
	"$here/NextOrder.h"
	"$here/NextOrder.cpp"
	"$here/ArmyState.h"
	"$here/TeamPings.h"
	"$here/ArmyAnswers.h"
	"$here/ArmyAnswers.cpp"
	"$here/ArmyControl.h"
	"$here/ArmyControl.cpp"
	"$here/Events.h"
	"$here/Events.cpp"
	"$here/Sharing.h"
	"$here/SharingLive.h"
	"$here/SharingLive.cpp"
	"$here/Sha256.h"
	"$here/UnitClasses.h"
	"$here/ArmyTrees.h"
	"$here/OnnxModel.h"
	"$here/ControlInputs.h"
	"$here/ControlSetup.h"
	"$here/TeamNews.h"
	"$here/GeneralInputs.h"
	"$here/GeneralExplore.h"
	"$here/GeneralNetwork.h"
	"$here/GeneralPings.h"
	"$here/ScriptStarts.h"
	"$here/SightMap.h"
	"$here/TeamSight.h"
	"$here/RetreatInputs.h"
	"$here/RetreatOrders.h"
	"$here/GeneralController.h"
	"$here/GeneralController.cpp"
	"$here/UnifiedContract.h"
	"$here/UnifiedDifficulty.h"
	"$here/UnifiedManifest.h"
	"$here/UnifiedModel.h"
	"$here/UnifiedView.h"
	"$here/UnifiedState.h"
	"$here/UnifiedDecision.h"
	"$here/UnifiedOrders.h"
	"$here/UnifiedGround.h"
	"$here/UnifiedMetal.h"
	"$here/UnifiedEngine.h"
	"$here/UnifiedController.h"
	"$here/UnifiedController.cpp"
	"$ort_dir/include/onnxruntime_c_api.h"
	"$ort_dir/include/onnxruntime_error_code.h"
	"$ort_dir/include/onnxruntime_ep_c_api.h"
)
for source_file in "${native_sources[@]}"; do
	if [ ! -e "$barb/src/$(basename "$source_file")" ]; then
		added_source_file=1
		break
	fi
done
# --checksum skips unchanged files (preserving destination mtimes for Ninja)
# and updates changed files with current mtime so Ninja rebuilds them.
rsync --checksum "${native_sources[@]}" "$barb/src/"
build_header="#define REASON8_ENGINE_TAG \"$tag\""
if [ "$(cat "$barb/src/Reason8Build.h" 2>/dev/null)" != "$build_header" ]; then
	if [ ! -e "$barb/src/Reason8Build.h" ]; then
		added_source_file=1
	fi
	echo "$build_header" >"$barb/src/Reason8Build.h"
fi
if ! grep -q 'reason8::RegisterNextOrder' "$barb/src/circuit/script/InitScript.cpp"; then
	git -C "$barb" checkout -q src/circuit/script/InitScript.cpp
	patch -s -d "$barb" -p1 <"$here/InitScript.patch"
fi
if ! grep -q 'reason8::NextOrderRecoverBuild' "$barb/src/circuit/task/UnitTask.cpp" ||
	! grep -q 'reason8::NextOrderPlayerCommand' "$barb/src/circuit/CircuitAI.cpp" ||
	! grep -q 'reason8::CheatingOn' "$barb/src/circuit/CircuitAI.cpp"; then
	git -C "$barb" checkout -q src/circuit/task/UnitTask.cpp src/circuit/CircuitAI.cpp
	patch -s -d "$barb" -p1 <"$here/OrderEvents.patch"
	patch -s -d "$barb" -p1 <"$here/Cheating.patch"
fi
"$here/patch_barb.sh" "$barb" "$barb_commit" "$here/AIExport.patch"
"$here/patch_barb.sh" "$barb" "$barb_commit" "$here/FriendlyFrames.patch"

# 4. the tests of the parts that need no engine (test.sh), with the same
#    compiler and BARb's jsoncpp; then the engine tree configured for the AI
#    only, the one target built and stripped
cmake_options=(-G Ninja -Wno-dev
	-DCMAKE_BUILD_TYPE=RELWITHDEBINFO
	"-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"
	"-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O3 -g -DNDEBUG"
	-DAI_TYPES=NATIVE "-DAI_EXCLUDE_REGEX=^(CppTestAI|CircuitAI|NullAI.*|.*Test.*)$"
	-DBUILD_TESTING=OFF -DBUILD_spring-legacy=OFF -DBUILD_spring-headless=OFF
	-DBUILD_spring-dedicated=OFF)
cmake_options_stamp=$(
	printf '%s\n' "${cmake_options[@]}"
	for source_file in "${native_sources[@]}"; do
		basename "$source_file"
	done | LC_ALL=C sort
)
needs_cmake=0
if [ ! -f build/build.ninja ] || [ "$added_source_file" = 1 ] ||
	[ "$(cat build/.cmake_options 2>/dev/null)" != "$cmake_options_stamp" ]; then
	needs_cmake=1
fi
json_lib=$work_dir/$barb/src/lib
if [ "$platform" = linux ]; then
	TEST_JOBS="${TEST_JOBS:-$jobs}" "$here/test.sh" "$work_dir" "$json_lib" x86_64-conda-linux-gnu-g++

	export PKG_CONFIG_LIBDIR=$work_dir/spring-static-libs/lib/pkgconfig:$work_dir/tools/env/lib/pkgconfig
	export CMAKE_PREFIX_PATH=$work_dir/spring-static-libs:$work_dir/tools/env
	export PREFER_STATIC_LIBS=TRUE
	if [ "$needs_cmake" = 1 ]; then
		cmake -S recoil -B build "${cmake_options[@]}" \
			-DCMAKE_C_COMPILER=x86_64-conda-linux-gnu-gcc \
			-DCMAKE_CXX_COMPILER=x86_64-conda-linux-gnu-g++ >/dev/null
		printf '%s\n' "$cmake_options_stamp" >build/.cmake_options
	fi
	ninja -C build -j "$jobs" BARb
	x86_64-conda-linux-gnu-strip --strip-unneeded -o "$library_name" \
		"build/AI/Skirmish/BARb/data/$library_name"
else
	# Run both the standalone Windows test compilation and the BARb build inside
	# one container invocation (the image's CMAKE_TOOLCHAIN_FILE picks MinGW and
	# its MINGWLIBS the libraries; the image cannot execute .exe binaries).
	# shellcheck disable=SC2016 # expanded in the container
	"${container[@]}" bash -c 'set -e
		here=$1 work_dir=$2 json_lib=$3 needs_cmake=$4 stamp=$5
		shift 5
		TEST_JOBS="${TEST_JOBS:-$JOBS}" "$here/test.sh" --windows \
			"$work_dir" "$json_lib" x86_64-w64-mingw32-g++-posix
		if [ "$needs_cmake" = 1 ]; then
			cmake -S recoil -B build "$@" >/dev/null
			printf "%s\n" "$stamp" >build/.cmake_options
		fi
		ninja -C build -j "$JOBS" BARb
		x86_64-w64-mingw32-strip --strip-unneeded -o SkirmishAI.dll \
			build/AI/Skirmish/BARb/data/SkirmishAI.dll' \
		-- "$here" "$work_dir" "$json_lib" "$needs_cmake" "$cmake_options_stamp" "${cmake_options[@]}"
fi

# 5. what the library was built from. The hash of our library source files is
#    over "<sha256>  <name>" lines in byte order of the names, excluding unit
#    tests (test_*.cpp and test.sh), as reason8.bot.library computes it
library=$work_dir/$library_name
runtime_library=$work_dir/$runtime_library_name
sources_sha256=$(cd "$here" && find . -maxdepth 1 -type f \
	! -name 'test_*.cpp' ! -name 'test.sh' -printf '%f\n' | LC_ALL=C sort |
	xargs -r sha256sum -- | sha256sum | cut -d' ' -f1)
cat >reason8_library.json <<EOF
{
 "platform": "$platform",
 "library": "$library_name",
 "runtime_library": "$runtime_library_name",
 "engine_tag": "$tag",
 "engine_commit": "$commit",
 "library_sha256": "$(sha256sum "$library" | cut -d' ' -f1)",
 "runtime_library_sha256": "$(sha256sum "$runtime_library" | cut -d' ' -f1)",
 "sources_sha256": "$sources_sha256"
}
EOF
echo "$library"
