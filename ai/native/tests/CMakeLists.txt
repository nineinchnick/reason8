cmake_minimum_required(VERSION 3.20)
project(reason8_native_tests LANGUAGES CXX)

include(CTest)

set(NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." CACHE PATH "ai/native source directory")
set(JSON_LIB "" CACHE PATH "BARb src/lib directory holding json/jsoncpp.cpp")
set(RECOIL_DIR "" CACHE PATH "Optional Recoil tree with the generated BARb build header")
set(ORT_INCLUDE "" CACHE PATH "ONNX Runtime include directory")
set(OUTPUT_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Directory for test executables")
set(FIXTURE_ROOT "" CACHE STRING "Model fixture directory as seen by the test executables")
set(UNIFIED_NETWORK "" CACHE STRING "Optional second player network for test_unified_player, a path without its ending")
set(TEST_POLICY_ASAN_OPTIONS "detect_leaks=0" CACHE STRING "ASAN_OPTIONS for test_policy")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${OUTPUT_DIR}")

# jsoncpp is BARb's third-party file, compiled without our strict warning flags.
add_library(jsoncpp OBJECT "${JSON_LIB}/json/jsoncpp.cpp")
target_include_directories(jsoncpp PUBLIC "${JSON_LIB}")
target_compile_options(jsoncpp PRIVATE -O2)

set(TEST_COMPILE_OPTIONS -O2 -Wall -Wextra -Werror)
if(WIN32)
	set(TEST_LINK_OPTIONS -static)
else()
	set(TEST_LINK_OPTIONS -ldl)
endif()

function(add_native_test target)
	cmake_parse_arguments(ARG "USES_JSON" "" "SOURCES;ARGS" ${ARGN})
	add_executable(${target} "${NATIVE_DIR}/${target}.cpp" ${ARG_SOURCES})
	target_include_directories(${target} PRIVATE "${NATIVE_DIR}" "${ORT_INCLUDE}")
	target_compile_options(${target} PRIVATE ${TEST_COMPILE_OPTIONS})
	target_link_options(${target} PRIVATE ${TEST_LINK_OPTIONS})
	if(ARG_USES_JSON)
		target_link_libraries(${target} PRIVATE jsoncpp)
	endif()
	add_test(NAME ${target} COMMAND ${target} ${ARG_ARGS} WORKING_DIRECTORY "${OUTPUT_DIR}")
endfunction()

if(NOT WIN32)
	add_test(NAME test_onnxruntime COMMAND bash "${CMAKE_CURRENT_LIST_DIR}/test_onnxruntime.sh")
endif()

add_native_test(test_budget)
add_native_test(test_next_order USES_JSON)
add_native_test(test_way_out_order)
add_native_test(test_own_orders)
add_native_test(test_factory_exit USES_JSON ARGS "${FIXTURE_ROOT}/factory_exits.json")
add_native_test(test_events SOURCES "${NATIVE_DIR}/Events.cpp")
add_native_test(test_sharing)
add_native_test(
	test_policy
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS
		"${FIXTURE_ROOT}/policy_vectors.json"
		"${FIXTURE_ROOT}/policy_attention_vectors.json"
)
add_native_test(test_army USES_JSON ARGS "${FIXTURE_ROOT}/army_vectors.json")
add_native_test(test_army_models USES_JSON)
add_native_test(test_retreat_inputs)
add_native_test(
	test_onnx_model
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS "${FIXTURE_ROOT}/onnx_outputs.onnx"
)
# A graph without the outputs it reads has to fail its checks and not crash it.
add_test(
	NAME test_onnx_model_on_another_graph
	COMMAND test_onnx_model "${FIXTURE_ROOT}/army_general/general.onnx"
	WORKING_DIRECTORY "${OUTPUT_DIR}"
)
set_tests_properties(
	test_onnx_model_on_another_graph
	PROPERTIES PASS_REGULAR_EXPRESSION "test_onnx_model: [0-9]+ checks failed"
)
add_native_test(
	test_army_general
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS
		"${FIXTURE_ROOT}/army_general"
		"${FIXTURE_ROOT}/army_general_push"
		"${FIXTURE_ROOT}/army_orders"
)
add_native_test(test_general_explore USES_JSON ARGS "${FIXTURE_ROOT}/general_explore.json")
add_native_test(test_army_state USES_JSON ARGS "${FIXTURE_ROOT}/army_losses.json")
add_native_test(test_enemy_sightings USES_JSON)
add_native_test(test_team_pings)
add_native_test(test_script_starts USES_JSON)
add_native_test(
	test_unified_player
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS "${FIXTURE_ROOT}/unified_player/small"
)
set(TESTS_WITH_ONNX_RUNTIME test_unified_player)
if(UNIFIED_NETWORK)
	add_test(
		NAME test_unified_player_on_another_network
		COMMAND test_unified_player "${UNIFIED_NETWORK}"
		WORKING_DIRECTORY "${OUTPUT_DIR}"
	)
	list(APPEND TESTS_WITH_ONNX_RUNTIME test_unified_player_on_another_network)
endif()
add_native_test(test_unified_orders)

if(RECOIL_DIR AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
	function(add_engine_test target)
		add_native_test(${target} ${ARGN})
		target_include_directories(${target} SYSTEM PRIVATE
			"${RECOIL_DIR}/rts"
			"${RECOIL_DIR}/AI/Skirmish/BARb/src"
		)
	endfunction()

	add_engine_test(test_governor SOURCES "${NATIVE_DIR}/Events.cpp")
	add_engine_test(test_empty_wait SOURCES "${NATIVE_DIR}/Events.cpp")
	add_engine_test(test_enemy_units USES_JSON)
	add_engine_test(test_friendly_frames USES_JSON)
	add_engine_test(test_live_state USES_JSON SOURCES "${NATIVE_DIR}/Events.cpp")
	# AngelScript casts each method it binds to one common type.
	target_compile_options(test_live_state PRIVATE -Wno-cast-function-type)

	foreach(target test_unified_controller test_unified_pace)
		add_engine_test(
			${target}
			USES_JSON
			SOURCES
				"${NATIVE_DIR}/Events.cpp"
				"${NATIVE_DIR}/OnnxPolicy.cpp"
				"${NATIVE_DIR}/UnifiedController.cpp"
			ARGS "${FIXTURE_ROOT}/unified_player/scripted.json"
		)
		target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
	endforeach()
	add_engine_test(test_unified_ground)

	# These run our files that use BARb's own on small stand-ins for them
	# (BarbFakes.h), so BARb's sources are not among their include folders.
	set(FAKES_DIR "${CMAKE_BINARY_DIR}/fakes")
	foreach(
		header
		CircuitAI.h OOAICallback.h WrappOOAICallback.h circuit/CircuitAI.h map/MapManager.h module/BuilderManager.h module/FactoryManager.h
		module/MilitaryManager.h setup/SetupManager.h spring/SpringMap.h task/IdleTask.h
		task/UnitTask.h terrain/TerrainData.h terrain/TerrainManager.h unit/CircuitDef.h
		unit/CircuitUnit.h util/Profiler.h util/math/Geometry.h
	)
		file(CONFIGURE OUTPUT "${FAKES_DIR}/${header}" CONTENT "#include \"BarbFakes.h\"\n" @ONLY)
	endforeach()
	file(CONFIGURE OUTPUT "${FAKES_DIR}/Reason8Build.h" CONTENT "#define REASON8_ENGINE_TAG \"test\"\n" @ONLY)
	function(add_barb_test target)
		add_native_test(${target} ${ARGN})
		target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_LIST_DIR}" "${FAKES_DIR}")
		target_include_directories(${target} SYSTEM PRIVATE "${RECOIL_DIR}/rts")
	endfunction()

	add_barb_test(
		test_army_control
		USES_JSON
		SOURCES
			"${NATIVE_DIR}/Events.cpp"
			"${NATIVE_DIR}/GeneralController.cpp"
			"${NATIVE_DIR}/Governor.cpp"
			"${NATIVE_DIR}/OnnxPolicy.cpp"
		ARGS "${FIXTURE_ROOT}/army_general"
	)

	# BARb's own file with the AIExport.patch of this checkout on it: another
	# checkout may have left its patch in the shared engine tree. A copy, because an
	# include in quotes looks next to the file first.
	set(PATCHED_DIR "${CMAKE_BINARY_DIR}/patched")
	add_custom_command(
		OUTPUT "${PATCHED_DIR}/src/AIExport.cpp"
		COMMAND
			bash "${CMAKE_CURRENT_LIST_DIR}/patched_ai_export.sh" "${RECOIL_DIR}/AI/Skirmish/BARb"
			"${NATIVE_DIR}/AIExport.patch" "${PATCHED_DIR}"
		DEPENDS "${NATIVE_DIR}/AIExport.patch" "${CMAKE_CURRENT_LIST_DIR}/patched_ai_export.sh"
		VERBATIM
	)
	add_barb_test(test_ai_export USES_JSON SOURCES "${PATCHED_DIR}/src/AIExport.cpp")
	target_include_directories(test_ai_export PRIVATE "${PATCHED_DIR}/src")
	target_compile_definitions(test_ai_export PRIVATE BUILDING_AI BUILDING_SKIRMISH_AI)
	list(APPEND TESTS_WITH_ONNX_RUNTIME test_army_control test_unified_controller test_unified_pace)
endif()

# Prebuilt libonnxruntime.so manages its own arena/threads and can crash LSan's
# stop-the-world leak scan at exit; keep ASan memory checks and UBSan active.
set_tests_properties(
	test_policy test_onnx_model test_onnx_model_on_another_graph test_army_general
	${TESTS_WITH_ONNX_RUNTIME}
	PROPERTIES ENVIRONMENT "ASAN_OPTIONS=${TEST_POLICY_ASAN_OPTIONS}"
)
