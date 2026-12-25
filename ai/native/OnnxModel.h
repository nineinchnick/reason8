/* Reason8 runner for one plain ONNX graph (ADR 0008). GPL-2.0-or-later.
 *
 * The army's models (tools/export_army_general.py) are single .onnx files with
 * named inputs and float or integer outputs, unlike the policy's bundle
 * (OnnxPolicy.h). Uses the process-wide ONNX Runtime of OnnxPolicy.cpp, with
 * one intra-op thread like the policy's sessions. */

#ifndef REASON8_ONNX_MODEL_H
#define REASON8_ONNX_MODEL_H

#include "OnnxPolicy.h"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace reason8 {

namespace onnx_runtime {

/* One output of a run, flattened: its values are in the vector of its type. */
struct TensorValues {
	ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
	std::vector<std::int64_t> shape;
	std::vector<float> floats;
	std::vector<std::int64_t> integers;
};

inline bool Describe(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType& type,
	std::vector<std::int64_t>& shape, std::string& error)
{
	std::size_t rank = 0;
	if (!CheckStatus(api, api->GetTensorElementType(info, &type), "GetTensorElementType", error)
		|| !CheckStatus(api, api->GetDimensionsCount(info, &rank), "GetDimensionsCount", error)) {
		return false;
	}
	shape.assign(rank, 0);
	return CheckStatus(api, api->GetDimensions(info, shape.data(), rank), "GetDimensions", error);
}

template <typename T>
bool CopyValues(const OrtApi* api, OrtValue* value, const char* name, std::size_t count, std::vector<T>& destination,
	std::string& error)
{
	destination.clear();
	if (count == 0) {
		return true;  // the runtime may keep no memory for a tensor without elements
	}
	T* data = nullptr;
	if (!CheckStatus(api, api->GetTensorMutableData(value, reinterpret_cast<void**>(&data)), name, error)) {
		return false;
	}
	if (data == nullptr) {
		error = std::string("output ") + name + " has no data";
		return false;
	}
	destination.assign(data, data + count);
	return true;
}

/* Copies a tensor of floats or 64-bit integers; false with `error` when `value` holds
 * something else or nothing. */
inline bool ReadTensor(const OrtApi* api, OrtValue* value, const char* name, TensorValues& tensor, std::string& error)
{
	tensor = {};
	if (value == nullptr) {
		error = std::string("output ") + name + " has no value";
		return false;
	}
	OrtTensorTypeAndShapeInfo* info = nullptr;
	if (!CheckStatus(api, api->GetTensorTypeAndShape(value, &info), name, error)) {
		return false;
	}
	if (info == nullptr) {
		error = std::string("output ") + name + " has no type and shape";
		return false;
	}
	std::size_t count = 0;
	const bool described = Describe(api, info, tensor.type, tensor.shape, error)
		&& CheckStatus(api, api->GetTensorShapeElementCount(info, &count), name, error);
	api->ReleaseTensorTypeAndShapeInfo(info);
	if (!described) {
		return false;
	}
	if (tensor.type == ElementType<float>()) {
		return CopyValues(api, value, name, count, tensor.floats, error);
	}
	if (tensor.type == ElementType<std::int64_t>()) {
		return CopyValues(api, value, name, count, tensor.integers, error);
	}
	error = std::string("output ") + name + " is neither a float nor a 64-bit integer tensor";
	return false;
}

}  // namespace onnx_runtime

class OnnxModel {
public:
	/* A tensor the caller owns, kept alive until `Run` returns. */
	struct Input {
		std::string name;
		ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
		const void* data = nullptr;
		std::size_t bytes = 0;
		std::vector<std::int64_t> shape;
	};

	template <typename T>
	static Input Tensor(const std::string& name, const std::vector<T>& values, std::vector<std::int64_t> shape)
	{
		return Input{name, onnx_runtime::ElementType<T>(), values.data(), values.size() * sizeof(T), std::move(shape)};
	}

	/* Bytes of 0 and 1 as a BOOL tensor. */
	static Input Bools(const std::string& name, const std::vector<std::uint8_t>& values, std::vector<std::int64_t> shape)
	{
		return Input{name, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, values.data(), values.size(), std::move(shape)};
	}

	// An input only points at its values: a temporary would be gone by the time `Run` reads it.
	template <typename T>
	static Input Tensor(const std::string& name, std::vector<T>&& values, std::vector<std::int64_t> shape) = delete;
	static Input Bools(const std::string& name, std::vector<std::uint8_t>&& values, std::vector<std::int64_t> shape)
		= delete;

	bool Load(const std::string& path, std::string& error)
	{
		std::vector<char> bytes;
		return Read(path, bytes, error) && Load(bytes, path, error);
	}

	/* The bytes of the file at `path`; false with `error` when it cannot be opened. */
	static bool Read(const std::string& path, std::vector<char>& bytes, std::string& error)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file) {
			error = "cannot open " + path;
			return false;
		}
		bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
		return true;
	}

	/* The graph in `bytes`, named `name` in errors: a caller that checks the bytes
	 * runs the graph it checked. */
	bool Load(const std::vector<char>& bytes, const std::string& name, std::string& error)
	{
		onnx_runtime::OrtRuntime* loadedRuntime = onnx_runtime::OrtRuntime::Instance(error);
		if (loadedRuntime == nullptr) {
			return false;
		}
		const OrtApi* api = loadedRuntime->Api();
		OrtSessionOptions* rawOptions = nullptr;
		if (!onnx_runtime::CheckStatus(api, api->CreateSessionOptions(&rawOptions), "CreateSessionOptions", error)) {
			return false;
		}
		onnx_runtime::UniqueSessionOptions options(rawOptions, onnx_runtime::SessionOptionsDeleter{api});
		if (!onnx_runtime::CheckStatus(api, api->SetIntraOpNumThreads(options.get(), 1), "SetIntraOpNumThreads", error)
			|| !onnx_runtime::CheckStatus(api, api->SetInterOpNumThreads(options.get(), 1), "SetInterOpNumThreads", error)
			|| !onnx_runtime::CheckStatus(
				api, api->SetSessionExecutionMode(options.get(), ORT_SEQUENTIAL), "SetSessionExecutionMode", error)
			|| !onnx_runtime::CheckStatus(api, api->SetSessionGraphOptimizationLevel(options.get(), ORT_ENABLE_ALL),
				"SetSessionGraphOptimizationLevel", error)) {
			return false;
		}
		OrtSession* rawSession = nullptr;
		if (!onnx_runtime::CheckStatus(api,
				api->CreateSessionFromArray(loadedRuntime->Env(), bytes.data(), bytes.size(), options.get(), &rawSession),
				name.c_str(), error)) {
			return false;
		}
		runtime = loadedRuntime;
		session = onnx_runtime::UniqueSession(rawSession, onnx_runtime::SessionDeleter{api});
		return true;
	}

	/* What the graph says of one of its inputs or outputs; a dimension it leaves open,
	 * such as the batch, is -1. */
	struct Port {
		std::string name;
		ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
		std::vector<std::int64_t> shape;

		bool operator==(const Port&) const = default;
	};

	using Output = onnx_runtime::TensorValues;

	/* Runs the graph and copies each named output, of floats or 64-bit integers; false
	 * with `error` when the run fails or an output holds something else. */
	bool Run(const std::vector<Input>& inputs, const std::vector<std::string>& outputNames, std::vector<Output>& outputs,
		std::string& error) const
	{
		if (session == nullptr) {
			error = "no model loaded";
			return false;
		}
		const OrtApi* api = runtime->Api();
		std::vector<onnx_runtime::UniqueValue> values;
		std::vector<const OrtValue*> rawInputs;
		std::vector<const char*> inputNames;
		for (const Input& input : inputs) {
			OrtValue* raw = nullptr;
			if (!onnx_runtime::CheckStatus(api,
					api->CreateTensorWithDataAsOrtValue(runtime->MemoryInfo(), const_cast<void*>(input.data), input.bytes,
						input.shape.data(), input.shape.size(), input.type, &raw),
					input.name.c_str(), error)) {
				return false;
			}
			values.emplace_back(raw, onnx_runtime::ValueDeleter{api});
			rawInputs.push_back(raw);
			inputNames.push_back(input.name.c_str());
		}
		std::vector<const char*> names;
		for (const std::string& name : outputNames) {
			names.push_back(name.c_str());
		}
		std::vector<OrtValue*> rawOutputs(names.size(), nullptr);
		OrtStatus* status = api->Run(session.get(), nullptr, inputNames.data(), rawInputs.data(), rawInputs.size(),
			names.data(), names.size(), rawOutputs.data());
		std::vector<onnx_runtime::UniqueValue> results;
		for (OrtValue* raw : rawOutputs) {
			results.emplace_back(raw, onnx_runtime::ValueDeleter{api});
		}
		if (!onnx_runtime::CheckStatus(api, status, "Run", error)) {
			return false;
		}
		outputs.assign(names.size(), {});
		for (std::size_t index = 0; index < names.size(); ++index) {
			if (!onnx_runtime::ReadTensor(api, results[index].get(), names[index], outputs[index], error)) {
				return false;
			}
		}
		return true;
	}

	/* The same for outputs of floats alone, with their dimensions in `*outputShapes`
	 * when provided. */
	bool Run(const std::vector<Input>& inputs, const std::vector<std::string>& outputNames,
		std::vector<std::vector<float>>& outputs, std::string& error,
		std::vector<std::vector<std::int64_t>>* outputShapes = nullptr) const
	{
		std::vector<Output> found;
		if (!Run(inputs, outputNames, found, error)) {
			return false;
		}
		outputs.assign(found.size(), {});
		if (outputShapes != nullptr) {
			outputShapes->assign(found.size(), {});
		}
		for (std::size_t index = 0; index < found.size(); ++index) {
			if (found[index].type != onnx_runtime::ElementType<float>()) {
				error = "output " + outputNames[index] + " is not a float tensor";
				return false;
			}
			outputs[index] = std::move(found[index].floats);
			if (outputShapes != nullptr) {
				(*outputShapes)[index] = std::move(found[index].shape);
			}
		}
		return true;
	}

	/* The graph's inputs and outputs, in its order, with their types and dimensions;
	 * false with `error` before a load and when one is not a tensor. */
	bool InputPorts(std::vector<Port>& ports, std::string& error) const { return Ports(true, ports, error); }
	bool OutputPorts(std::vector<Port>& ports, std::string& error) const { return Ports(false, ports, error); }

	/* The names of the graph's inputs and outputs, in its order; empty before a load. */
	std::vector<std::string> InputNames() const { return Names(true); }
	std::vector<std::string> OutputNames() const { return Names(false); }

private:
	std::vector<std::string> Names(bool inputs) const
	{
		std::vector<std::string> names;
		if (session == nullptr) {
			return names;
		}
		const OrtApi* api = runtime->Api();
		OrtAllocator* allocator = nullptr;
		std::size_t count = 0;
		if (OrtStatus* status = api->GetAllocatorWithDefaultOptions(&allocator); status != nullptr) {
			api->ReleaseStatus(status);
			return names;
		}
		OrtStatus* status = inputs ? api->SessionGetInputCount(session.get(), &count)
								   : api->SessionGetOutputCount(session.get(), &count);
		if (status != nullptr) {
			api->ReleaseStatus(status);
			return names;
		}
		for (std::size_t index = 0; index < count; ++index) {
			char* name = nullptr;
			status = inputs ? api->SessionGetInputName(session.get(), index, allocator, &name)
							: api->SessionGetOutputName(session.get(), index, allocator, &name);
			if (status != nullptr) {
				api->ReleaseStatus(status);
				return {};
			}
			names.emplace_back(name);
			if (OrtStatus* freed = api->AllocatorFree(allocator, name); freed != nullptr) {
				api->ReleaseStatus(freed);
			}
		}
		return names;
	}

	bool Ports(bool inputs, std::vector<Port>& ports, std::string& error) const
	{
		ports.clear();
		const std::vector<std::string> names = Names(inputs);
		if (names.empty()) {
			error = "the graph names no inputs or outputs";
			return false;
		}
		const OrtApi* api = runtime->Api();
		for (std::size_t index = 0; index < names.size(); ++index) {
			OrtTypeInfo* info = nullptr;
			OrtStatus* status = inputs ? api->SessionGetInputTypeInfo(session.get(), index, &info)
									   : api->SessionGetOutputTypeInfo(session.get(), index, &info);
			if (!onnx_runtime::CheckStatus(api, status, names[index].c_str(), error)) {
				return false;
			}
			const OrtTensorTypeAndShapeInfo* tensor = nullptr;
			Port& port = ports.emplace_back();
			port.name = names[index];
			bool described = onnx_runtime::CheckStatus(
				api, api->CastTypeInfoToTensorInfo(info, &tensor), names[index].c_str(), error);
			if (described && tensor == nullptr) {
				error = names[index] + " is not a tensor";
				described = false;
			}
			described = described && onnx_runtime::Describe(api, tensor, port.type, port.shape, error);
			api->ReleaseTypeInfo(info);
			if (!described) {
				return false;
			}
		}
		return true;
	}

	onnx_runtime::OrtRuntime* runtime = nullptr;
	onnx_runtime::UniqueSession session{nullptr, onnx_runtime::SessionDeleter{}};
};

}  // namespace reason8

#endif  // REASON8_ONNX_MODEL_H
