/* Reason8 runner for one plain ONNX graph (ADR 0008). GPL-2.0-or-later.
 *
 * The army's models (tools/export_army_general.py) are single .onnx files with
 * named inputs and float outputs of any batch size, unlike the policy's bundle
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

	/* Runs the graph and copies each named float output, flattened, into `outputs`,
	 * and its dimensions into `*outputShapes` when provided. */
	bool Run(const std::vector<Input>& inputs, const std::vector<std::string>& outputNames,
		std::vector<std::vector<float>>& outputs, std::string& error,
		std::vector<std::vector<std::int64_t>>* outputShapes = nullptr) const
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
		if (outputShapes != nullptr) {
			outputShapes->assign(names.size(), {});
		}
		for (std::size_t index = 0; index < names.size(); ++index) {
			std::vector<std::int64_t> shape;
			const std::size_t count = ShapeAndCount(api, results[index].get(), shape);
			if (!onnx_runtime::CopyFloats(api, results[index].get(), outputs[index], count)) {
				error = std::string("output ") + names[index] + " is not a float tensor";
				return false;
			}
			if (outputShapes != nullptr) {
				(*outputShapes)[index] = std::move(shape);
			}
		}
		return true;
	}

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

	static std::size_t ShapeAndCount(const OrtApi* api, OrtValue* value, std::vector<std::int64_t>& shape)
	{
		shape.clear();
		OrtTensorTypeAndShapeInfo* info = nullptr;
		if (value == nullptr) {
			return 0;
		}
		if (OrtStatus* status = api->GetTensorTypeAndShape(value, &info); status != nullptr || info == nullptr) {
			if (status != nullptr) {
				api->ReleaseStatus(status);
			}
			return 0;
		}
		std::size_t rank = 0;
		if (OrtStatus* status = api->GetDimensionsCount(info, &rank); status != nullptr) {
			api->ReleaseStatus(status);
		} else {
			shape.resize(rank);
			if (OrtStatus* dimStatus = api->GetDimensions(info, shape.data(), rank); dimStatus != nullptr) {
				api->ReleaseStatus(dimStatus);
				shape.clear();
			}
		}
		std::size_t count = 0;
		if (OrtStatus* status = api->GetTensorShapeElementCount(info, &count); status != nullptr) {
			api->ReleaseStatus(status);
			count = 0;
		}
		api->ReleaseTensorTypeAndShapeInfo(info);
		return count;
	}

	onnx_runtime::OrtRuntime* runtime = nullptr;
	onnx_runtime::UniqueSession session{nullptr, onnx_runtime::SessionDeleter{}};
};

}  // namespace reason8

#endif  // REASON8_ONNX_MODEL_H
