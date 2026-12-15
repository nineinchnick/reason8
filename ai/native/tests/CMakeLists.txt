cmake_minimum_required(VERSION 3.20)
project(reason8_native_tests LANGUAGES CXX)

include(CTest)

set(NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." CACHE PATH "ai/native source directory")
set(JSON_LIB "" CACHE PATH "BARb src/lib directory holding json/jsoncpp.cpp")
set(ORT_INCLUDE "" CACHE PATH "ONNX Runtime include directory")
set(OUTPUT_DIR "${CMAKE_BINARY_DIR}" CACHE PATH "Directory for test executables")
set(POLICY_VECTORS "" CACHE STRING "Semicolon-separated policy test vector paths")
set(ARMY_VECTORS "" CACHE STRING "Semicolon-separated army test vector paths")
set(ARMY_CONTROL "" CACHE STRING "Semicolon-separated player army model export folders")
set(ARMY_GENERAL "" CACHE STRING "Semicolon-separated army general export folders")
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

add_native_test(test_budget)
add_native_test(test_next_order USES_JSON)
add_native_test(test_own_orders)
add_native_test(test_events SOURCES "${NATIVE_DIR}/Events.cpp")
add_native_test(test_sharing)
add_native_test(
	test_policy
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS ${POLICY_VECTORS}
)
add_native_test(test_army USES_JSON ARGS ${ARMY_VECTORS})
add_native_test(
	test_army_models
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS ${ARMY_CONTROL}
)
add_native_test(
	test_army_general
	USES_JSON
	SOURCES "${NATIVE_DIR}/OnnxPolicy.cpp"
	ARGS ${ARMY_GENERAL}
)
add_native_test(test_army_state USES_JSON)
add_native_test(test_army_control)
add_native_test(test_team_pings USES_JSON)
add_native_test(test_retreat_inputs)

# Prebuilt libonnxruntime.so manages its own arena/threads and can crash LSan's
# stop-the-world leak scan at exit; keep ASan memory checks and UBSan active.
set_tests_properties(
	test_policy test_army_models test_army_general
	PROPERTIES ENVIRONMENT "ASAN_OPTIONS=${TEST_POLICY_ASAN_OPTIONS}"
)
