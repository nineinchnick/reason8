/* Tests of the runner of one ONNX graph (OnnxModel.h): the types and shapes it keeps, on
 * tests/models/onnx_outputs.onnx (tests/models/test_onnx_outputs.py), whose outputs are
 * its input as floats, as 64-bit integers and as booleans; and what it refuses when the
 * runtime hands it nothing, with stand-ins for the runtime's functions. ai/native/test.sh
 * compiles and runs it.
 *
 * GPL-2.0-or-later. */

#include "OnnxModel.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using reason8::OnnxModel;
namespace onnx_runtime = reason8::onnx_runtime;

int failures = 0;

bool Expect(bool condition, const char* what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_onnx_model.cpp:%d: %s\n", line, what);
		++failures;
	}
	return condition;
}
#define EXPECT(condition) Expect((condition), #condition, __LINE__)

bool Mentions(const std::string& error, const char* text) { return error.find(text) != std::string::npos; }

/* `rows` rows of two numbers through the graph. */
bool Run(const OnnxModel& model, std::int64_t rows, const std::vector<std::string>& outputs,
	std::vector<OnnxModel::Output>& found, std::string& error)
{
	const std::vector<float> values(static_cast<std::size_t>(2 * rows), 3.f);
	return model.Run({OnnxModel::Tensor("values", values, {rows, 2})}, outputs, found, error);
}

void TestTypesAndShapes(const OnnxModel& model)
{
	std::string error;
	std::vector<OnnxModel::Output> found;
	if (!EXPECT(Run(model, 1, {"floats", "integers"}, found, error)) || !EXPECT(found.size() == 2)) {
		return;
	}
	EXPECT(found[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && found[0].floats == std::vector<float>(2, 3.f));
	EXPECT(found[1].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && found[1].integers == std::vector<std::int64_t>(2, 3));
	EXPECT(!Run(model, 1, {"flags"}, found, error));
	EXPECT(Mentions(error, "flags is neither"));
}

/* An output without elements keeps its type, so that integers are not taken for floats. */
void TestEmptyOutputs(const OnnxModel& model)
{
	std::string error;
	std::vector<OnnxModel::Output> found;
	if (!EXPECT(Run(model, 0, {"floats", "integers"}, found, error)) || !EXPECT(found.size() == 2)) {
		return;
	}
	for (const OnnxModel::Output& output : found) {
		EXPECT((output.shape == std::vector<std::int64_t>{0, 2}) && output.floats.empty() && output.integers.empty());
	}
	EXPECT(found[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
		&& found[1].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);

	const std::vector<float> none;
	const std::vector<OnnxModel::Input> inputs = {OnnxModel::Tensor("values", none, {0, 2})};
	std::vector<std::vector<float>> floats;
	std::vector<std::vector<std::int64_t>> shapes;
	if (!EXPECT(model.Run(inputs, {"floats"}, floats, error, &shapes))
		|| !EXPECT(floats.size() == 1 && shapes.size() == 1)) {
		return;
	}
	EXPECT(floats[0].empty() && (shapes[0] == std::vector<std::int64_t>{0, 2}));
	EXPECT(!model.Run(inputs, {"integers"}, floats, error, &shapes));
	EXPECT(Mentions(error, "integers is not a float tensor"));
}

/* What the stand-ins below give for a tensor. */
OrtTensorTypeAndShapeInfo* shapeInfo = nullptr;
std::size_t elementCount = 0;
void* data = nullptr;
int dataReads = 0;

OrtApi StandIns()
{
	OrtApi api{};
	api.GetTensorTypeAndShape = [](const OrtValue*, OrtTensorTypeAndShapeInfo** info) noexcept -> OrtStatus* {
		*info = shapeInfo;
		return nullptr;
	};
	api.GetTensorElementType = [](const OrtTensorTypeAndShapeInfo*, ONNXTensorElementDataType* type) noexcept -> OrtStatus* {
		*type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
		return nullptr;
	};
	api.GetDimensionsCount = [](const OrtTensorTypeAndShapeInfo*, std::size_t* rank) noexcept -> OrtStatus* {
		*rank = 1;
		return nullptr;
	};
	api.GetDimensions = [](const OrtTensorTypeAndShapeInfo*, std::int64_t* dimensions, std::size_t) noexcept -> OrtStatus* {
		dimensions[0] = static_cast<std::int64_t>(elementCount);
		return nullptr;
	};
	api.GetTensorShapeElementCount = [](const OrtTensorTypeAndShapeInfo*, std::size_t* count) noexcept -> OrtStatus* {
		*count = elementCount;
		return nullptr;
	};
	api.ReleaseTensorTypeAndShapeInfo = [](OrtTensorTypeAndShapeInfo*) noexcept {};
	api.GetTensorMutableData = [](OrtValue*, void** found) noexcept -> OrtStatus* {
		++dataReads;
		*found = data;
		return nullptr;
	};
	return api;
}

void TestNothingToRead()
{
	const OrtApi api = StandIns();
	// the stand-ins only pass these on
	int place = 0;
	OrtValue* const value = reinterpret_cast<OrtValue*>(&place);
	OrtTensorTypeAndShapeInfo* const someInfo = reinterpret_cast<OrtTensorTypeAndShapeInfo*>(&place);
	onnx_runtime::TensorValues tensor;
	std::string error;

	EXPECT(!onnx_runtime::ReadTensor(&api, nullptr, "target", tensor, error));
	EXPECT(Mentions(error, "target has no value"));
	EXPECT(!onnx_runtime::ReadTensor(&api, value, "target", tensor, error));
	EXPECT(Mentions(error, "target has no type and shape"));

	shapeInfo = someInfo;
	elementCount = 2;
	EXPECT(!onnx_runtime::ReadTensor(&api, value, "target", tensor, error));
	EXPECT(Mentions(error, "target has no data") && tensor.integers.empty());
	EXPECT(dataReads == 1);

	std::vector<std::int64_t> stored = {40, 77};
	data = stored.data();
	EXPECT(onnx_runtime::ReadTensor(&api, value, "target", tensor, error));
	EXPECT(tensor.integers == stored && tensor.shape == std::vector<std::int64_t>{2});

	// without elements there is nothing to ask for, and nothing of the last tensor stays
	elementCount = 0;
	EXPECT(onnx_runtime::ReadTensor(&api, value, "target", tensor, error));
	EXPECT(dataReads == 2 && tensor.integers.empty() && tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64);
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_onnx_model onnx_outputs.onnx\n");
		return 2;
	}
	OnnxModel model;
	std::string error;
	if (!model.Load(argv[1], error)) {
		std::fprintf(stderr, "test_onnx_model: %s\n", error.c_str());
		return 1;
	}
	TestTypesAndShapes(model);
	TestEmptyOutputs(model);
	TestNothingToRead();
	if (failures > 0) {
		std::fprintf(stderr, "test_onnx_model: %d checks failed\n", failures);
		return 1;
	}
	std::printf("test_onnx_model: passed\n");
	return 0;
}
