/* Reason8 ONNX Runtime backend for the neural policy (ADR 0008). GPL-2.0-or-later.
 *
 * Loads ONNX Runtime's pure C API dynamically at runtime via dlopen (Linux) or
 * LoadLibraryW (Windows) and OrtGetApiBase() (implemented in OnnxPolicy.cpp so
 * platform headers never pollute callers). This keeps the library's Linux
 * binary compatible with the engine's glibc 2.17 sysroot at link time, avoids
 * C++ ABI mismatches with MinGW on Windows, and ensures onnxruntime.dll /
 * libonnxruntime.so.1 is found right next to libSkirmishAI.so / SkirmishAI.dll
 * regardless of the engine's working directory or DLL search path.
 *
 * Each .r8onnx bundle holds four self-contained ONNX subgraphs:
 *   1. encode: runs once per builder decision (entities, attention, pooling, keys);
 *   2. order:  runs per order in a batch (torso + previous order -> state, what);
 *   3. heads:  runs per tried answer (state + answer -> given, stop, facing,
 *              target, spot, anchor);
 *   4. cell:   runs per tried anchor (given + anchor_entities + anchor -> cell).
 *
 * Sessions use single-threaded intra-op execution (1 thread) with ORT_ENABLE_ALL
 * so that many AIs in one process do not oversubscribe CPU cores. */

#ifndef REASON8_ONNX_POLICY_H
#define REASON8_ONNX_POLICY_H

#include "onnxruntime_c_api.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace reason8 {

inline const char* const POLICY_ONNX_FORMAT = "reason8.neural-policy-onnx/1";
inline const char* const POLICY_ONNX_MAGIC = "R8ONNX01";

namespace onnx_runtime {

inline bool CheckStatus(const OrtApi* api, OrtStatus* status, const char* context, std::string& error)
{
	if (status == nullptr) {
		return true;
	}
	const char* message = api->GetErrorMessage(status);
	error = std::string(context) + ": " + (message != nullptr ? message : "unknown error");
	api->ReleaseStatus(status);
	return false;
}

/* Process-wide ONNX Runtime library handle, OrtApi table, OrtEnv and CPU memory info. */
class OrtRuntime {
public:
	static OrtRuntime* Instance(std::string& error);

	const OrtApi* Api() const { return api; }
	OrtEnv* Env() const { return env; }
	OrtMemoryInfo* MemoryInfo() const { return memoryInfo; }

	~OrtRuntime() = default;

private:
	OrtRuntime() = default;
	OrtRuntime(const OrtRuntime&) = delete;
	OrtRuntime& operator=(const OrtRuntime&) = delete;

	bool Init(std::string& error);

	const OrtApi* api = nullptr;
	OrtEnv* env = nullptr;
	OrtMemoryInfo* memoryInfo = nullptr;
};

struct ValueDeleter {
	const OrtApi* api = nullptr;
	void operator()(OrtValue* value) const
	{
		if (value != nullptr && api != nullptr) {
			api->ReleaseValue(value);
		}
	}
};
using UniqueValue = std::unique_ptr<OrtValue, ValueDeleter>;

struct SessionDeleter {
	const OrtApi* api = nullptr;
	void operator()(OrtSession* session) const
	{
		if (session != nullptr && api != nullptr) {
			api->ReleaseSession(session);
		}
	}
};
using UniqueSession = std::unique_ptr<OrtSession, SessionDeleter>;

struct SessionOptionsDeleter {
	const OrtApi* api = nullptr;
	void operator()(OrtSessionOptions* options) const
	{
		if (options != nullptr && api != nullptr) {
			api->ReleaseSessionOptions(options);
		}
	}
};
using UniqueSessionOptions = std::unique_ptr<OrtSessionOptions, SessionOptionsDeleter>;

template <typename T>
ONNXTensorElementDataType ElementType();
template <>
inline ONNXTensorElementDataType ElementType<float>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
template <>
inline ONNXTensorElementDataType ElementType<std::int64_t>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
}
template <>
inline ONNXTensorElementDataType ElementType<std::int32_t>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
}
template <>
inline ONNXTensorElementDataType ElementType<std::int16_t>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
}
template <>
inline ONNXTensorElementDataType ElementType<std::int8_t>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
}
template <>
inline ONNXTensorElementDataType ElementType<std::uint8_t>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
}
template <>
inline ONNXTensorElementDataType ElementType<bool>()
{
	return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
}

/* Wraps caller-owned contiguous memory as an OrtValue without copying. */
template <typename T>
UniqueValue WrapTensor(const OrtRuntime& runtime, const T* data, std::size_t count, const std::vector<std::int64_t>& shape)
{
	OrtValue* raw = nullptr;
	OrtStatus* status = runtime.Api()->CreateTensorWithDataAsOrtValue(runtime.MemoryInfo(),
		const_cast<T*>(data), count * sizeof(T), shape.data(), shape.size(), ElementType<T>(), &raw);
	if (status != nullptr) {
		runtime.Api()->ReleaseStatus(status);
		return UniqueValue(nullptr, ValueDeleter{runtime.Api()});
	}
	return UniqueValue(raw, ValueDeleter{runtime.Api()});
}

/* Wraps caller-owned uint8_t buffer (0/1) as a BOOL OrtValue without copying. */
inline UniqueValue WrapBoolTensor(
	const OrtRuntime& runtime, const std::uint8_t* data, std::size_t count, const std::vector<std::int64_t>& shape)
{
	OrtValue* raw = nullptr;
	OrtStatus* status = runtime.Api()->CreateTensorWithDataAsOrtValue(runtime.MemoryInfo(),
		const_cast<std::uint8_t*>(data), count, shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &raw);
	if (status != nullptr) {
		runtime.Api()->ReleaseStatus(status);
		return UniqueValue(nullptr, ValueDeleter{runtime.Api()});
	}
	return UniqueValue(raw, ValueDeleter{runtime.Api()});
}

inline bool CheckTensorOutput(
	const OrtApi* api, OrtValue* value, ONNXTensorElementDataType expectedType, std::size_t expectedCount)
{
	if (value == nullptr) {
		return false;
	}
	OrtTensorTypeAndShapeInfo* info = nullptr;
	if (OrtStatus* status = api->GetTensorTypeAndShape(value, &info); status != nullptr || info == nullptr) {
		if (status != nullptr) {
			api->ReleaseStatus(status);
		}
		return false;
	}
	ONNXTensorElementDataType actualType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
	std::size_t actualCount = 0;
	OrtStatus* typeStatus = api->GetTensorElementType(info, &actualType);
	OrtStatus* countStatus = typeStatus == nullptr ? api->GetTensorShapeElementCount(info, &actualCount) : nullptr;
	api->ReleaseTensorTypeAndShapeInfo(info);
	if (typeStatus != nullptr) {
		api->ReleaseStatus(typeStatus);
		return false;
	}
	if (countStatus != nullptr) {
		api->ReleaseStatus(countStatus);
		return false;
	}
	return actualType == expectedType && actualCount >= expectedCount;
}

inline bool CopyFloats(const OrtApi* api, OrtValue* value, std::vector<float>& destination, std::size_t count)
{
	if (!CheckTensorOutput(api, value, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, count)) {
		destination.assign(count, 0.f);
		return false;
	}
	float* data = nullptr;
	OrtStatus* status = api->GetTensorMutableData(value, reinterpret_cast<void**>(&data));
	if (status != nullptr || data == nullptr) {
		if (status != nullptr) {
			api->ReleaseStatus(status);
		}
		destination.assign(count, 0.f);
		return false;
	}
	destination.assign(data, data + count);
	return true;
}

inline bool CopyFloatsTo(const OrtApi* api, OrtValue* value, float* destination, std::size_t count)
{
	if (!CheckTensorOutput(api, value, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, count)) {
		std::fill(destination, destination + count, 0.f);
		return false;
	}
	float* data = nullptr;
	OrtStatus* status = api->GetTensorMutableData(value, reinterpret_cast<void**>(&data));
	if (status != nullptr || data == nullptr) {
		if (status != nullptr) {
			api->ReleaseStatus(status);
		}
		std::fill(destination, destination + count, 0.f);
		return false;
	}
	std::memcpy(destination, data, count * sizeof(float));
	return true;
}

inline bool CopyBools(const OrtApi* api, OrtValue* value, std::uint8_t* destination, std::size_t count)
{
	if (!CheckTensorOutput(api, value, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, count)) {
		std::memset(destination, 0, count);
		return false;
	}
	std::uint8_t* data = nullptr;
	OrtStatus* status = api->GetTensorMutableData(value, reinterpret_cast<void**>(&data));
	if (status != nullptr || data == nullptr) {
		if (status != nullptr) {
			api->ReleaseStatus(status);
		}
		std::memset(destination, 0, count);
		return false;
	}
	std::memcpy(destination, data, count);
	return true;
}

/* Whether `session` has a graph output named `outputName`. */
inline bool SessionHasOutput(const OrtApi* api, OrtSession* session, const char* outputName)
{
	if (api == nullptr || session == nullptr || outputName == nullptr) {
		return false;
	}
	std::size_t outputCount = 0;
	if (OrtStatus* status = api->SessionGetOutputCount(session, &outputCount); status != nullptr) {
		api->ReleaseStatus(status);
		return false;
	}
	OrtAllocator* allocator = nullptr;
	if (OrtStatus* status = api->GetAllocatorWithDefaultOptions(&allocator); status != nullptr || allocator == nullptr) {
		if (status != nullptr) {
			api->ReleaseStatus(status);
		}
		return false;
	}
	for (std::size_t index = 0; index < outputCount; ++index) {
		char* name = nullptr;
		if (OrtStatus* status = api->SessionGetOutputName(session, index, allocator, &name); status != nullptr) {
			api->ReleaseStatus(status);
			continue;
		}
		const bool matches = name != nullptr && std::strcmp(name, outputName) == 0;
		if (name != nullptr) {
			OrtStatus* freeStatus = api->AllocatorFree(allocator, name);
			if (freeStatus != nullptr) {
				api->ReleaseStatus(freeStatus);
			}
		}
		if (matches) {
			return true;
		}
	}
	return false;
}

}  // namespace onnx_runtime

}  // namespace reason8

#endif  // REASON8_ONNX_POLICY_H
