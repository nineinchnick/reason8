# Pinned engine sources, submodules, static libraries and Windows build image
# used by ai/native/build.sh. CI keys the library-sources cache and native
# ccache prefix on this file (plus toolchain.lock) so routine edits to
# build.sh do not invalidate cached engine sources or BARb compilations.
default_tag=2026.09.03
default_commit=8688dcc2690a8db4e6624dd516ef5da8cf3c5ec8
static_libs_branch=18.04
static_libs_commit=25a1f8685b3e60fc09aa111a70a1f6a8c89c8154
# image_version[amd64-windows] of docker-build-v2/images_versions.sh in the
# engine at default_tag: the image its release built the Windows engine in
windows_image=ghcr.io/beyond-all-reason/recoil-build-amd64-windows@sha256:3ba630ac0c181a95dde522c3a4a81df2302914c7c4e6674e6bde0d4f6bf058ef
engine_submodules=(
	AI/Skirmish/BARb
	rts/lib/tracy
	rts/lib/gflags
	rts/lib/entt
	rts/lib/cereal
	rts/lib/RmlUi
	rts/lib/lunasvg
	rts/lib/fastgltf
	rts/lib/simdjson
	rts/lib/nowide
	rts/lib/fmt
	rts/lib/mimalloc
	rts/lib/sse2neon
	rts/lib/streflop
	tools/pr-downloader
)
