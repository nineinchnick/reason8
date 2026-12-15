/* Tests of the player army models (tools/export_army_control.py,
 * docs/reference/army-control-models.md) against their test vectors: the clock,
 * the first MOVE and the destination network through ONNX Runtime
 * (OnnxModel.h), the selection trees through ArmyTrees.h. ai/native/test.sh
 * compiles and runs it on tests/models/army_control, small random models; give
 * it the folder of a real export to check that one:
 *
 *   ./test_army_models tests/models/army_control <data dir>/models/army_control_v1
 *
 * ONNX Runtime must give PyTorch's outputs within the manifest's tolerance,
 * relative to values above one. The trees' margins must be XGBoost's to the bit.
 * It reports what one decision of each model takes.
 *
 * GPL-2.0-or-later. */

#include "ArmyTrees.h"
#include "OnnxModel.h"
#include "Sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using reason8::ArmyTrees;
using reason8::OnnxModel;

namespace {

int failures = 0;

void Fail(const std::string& what)
{
	if (failures < 20) {
		std::fprintf(stderr, "test_army_models: %s\n", what.c_str());
	}
	++failures;
}

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		Fail("test_army_models.cpp:" + std::to_string(line) + ": " + what);
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

struct Tensor {
	std::vector<std::int64_t> shape;
	std::vector<float> values;
	std::vector<std::uint8_t> bytes;  // for uint8 and bool tensors

	std::size_t Count() const
	{
		std::size_t count = 1;
		for (std::int64_t dimension : shape) {
			count *= static_cast<std::size_t>(dimension);
		}
		return count;
	}
};

double Seconds(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

bool ReadJson(const std::string& path, Json::Value& document)
{
	std::ifstream file(path, std::ios::binary);
	std::stringstream text;
	text << file.rdbuf();
	Json::CharReaderBuilder builder;
	std::string errors;
	if (!file || !Json::parseFromStream(builder, text, &document, &errors)) {
		Fail("cannot read " + path + " " + errors);
		return false;
	}
	return true;
}

/* A tensor of vectors.json: its dtype, shape and flat values, null for NaN. */
Tensor ReadTensor(const Json::Value& given)
{
	Tensor tensor;
	for (const Json::Value& dimension : given["shape"]) {
		tensor.shape.push_back(dimension.asInt64());
	}
	const std::string dtype = given["dtype"].asString();
	for (const Json::Value& value : given["values"]) {
		if (dtype == "float32") {
			tensor.values.push_back(
				value.isNull() ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(value.asDouble()));
		} else {
			tensor.bytes.push_back(static_cast<std::uint8_t>(value.asInt()));
		}
	}
	EXPECT(tensor.values.size() + tensor.bytes.size() == tensor.Count());
	return tensor;
}

/* The largest error, relative to the expected value where that is above one; infinite when
 * the sizes differ. */
double Difference(const std::vector<float>& actual, const std::vector<float>& expected)
{
	if (actual.size() != expected.size()) {
		return std::numeric_limits<double>::infinity();
	}
	double worst = 0.;
	for (std::size_t index = 0; index < actual.size(); ++index) {
		const double wanted = expected[index];
		const double error = std::fabs(actual[index] - wanted) / std::max(1.0, std::fabs(wanted));
		worst = std::isnan(error) ? std::numeric_limits<double>::infinity() : std::max(worst, error);
	}
	return worst;
}

std::uint32_t Bits(float value)
{
	std::uint32_t bits = 0;
	std::memcpy(&bits, &value, sizeof(bits));
	return bits;
}

std::string Join(const std::string& directory, const std::string& name)
{
	return directory + "/" + name;
}

bool LoadModel(OnnxModel& model, const std::string& path)
{
	std::string error;
	if (!model.Load(path, error)) {
		Fail(error);
		return false;
	}
	return true;
}

double CheckClock(const std::string& directory, const Json::Value& manifest, const Json::Value& vectors)
{
	OnnxModel model;
	if (!LoadModel(model, Join(directory, manifest["clock"]["file"].asString()))) {
		return 0.;
	}
	const int width = static_cast<int>(manifest["clock"]["inputs"]["history"].size());
	const int hidden = manifest["clock"]["inputs"]["state"].asInt();
	double worst = 0.;
	double slowest = 0.;
	for (const Json::Value& sequence : vectors["clock"]) {
		const Tensor history = ReadTensor(sequence["history"]);
		const Tensor logits = ReadTensor(sequence["logits"]);
		const Tensor probabilities = ReadTensor(sequence["probabilities"]);
		EXPECT(history.shape.size() == 3 && history.shape[2] == width);
		const std::int64_t players = history.shape[0];
		const std::int64_t steps = history.shape[1];
		std::vector<float> state(static_cast<std::size_t>(players * hidden), 0.f);
		for (std::int64_t step = 0; step < steps; ++step) {
			std::vector<float> row;
			std::vector<float> expectedLogits;
			std::vector<float> expectedProbabilities;
			for (std::int64_t player = 0; player < players; ++player) {
				const auto start = history.values.begin() + (player * steps + step) * width;
				row.insert(row.end(), start, start + width);
				const std::size_t at = static_cast<std::size_t>((player * steps + step) * 4);
				expectedLogits.insert(expectedLogits.end(), logits.values.begin() + at, logits.values.begin() + at + 4);
				expectedProbabilities.insert(expectedProbabilities.end(), probabilities.values.begin() + at,
					probabilities.values.begin() + at + 4);
			}
			std::vector<std::vector<float>> outputs;
			std::string error;
			const auto started = std::chrono::steady_clock::now();
			if (!model.Run({OnnxModel::Tensor("history", row, {players, width}),
							   OnnxModel::Tensor("state", state, {players, hidden})},
					{"logits", "probabilities", "next_state"}, outputs, error)) {
				Fail(error);
				return worst;
			}
			slowest = std::max(slowest, Seconds(started));
			worst = std::max({worst, Difference(outputs[0], expectedLogits),
				Difference(outputs[1], expectedProbabilities)});
			state = outputs[2];
		}
	}
	std::printf("  clock: largest error %.3g, slowest interval %.3f ms\n", worst, 1000 * slowest);
	return worst;
}

double CheckFirstMove(const std::string& directory, const Json::Value& manifest, const Json::Value& vectors)
{
	OnnxModel model;
	if (!LoadModel(model, Join(directory, manifest["first_move"]["file"].asString()))) {
		return 0.;
	}
	const Tensor history = ReadTensor(vectors["first_move"]["history"]);
	const Tensor probability = ReadTensor(vectors["first_move"]["probability"]);
	std::vector<std::vector<float>> outputs;
	std::string error;
	if (!model.Run({OnnxModel::Tensor("history", history.values, history.shape)}, {"probability"}, outputs, error)) {
		Fail(error);
		return 0.;
	}
	const double worst = Difference(outputs[0], probability.values);
	std::printf("  first move: largest error %.3g over %lld intervals\n", worst,
		static_cast<long long>(history.shape[0]));
	return worst;
}

void CheckSelection(const std::string& directory, const Json::Value& manifest, const Json::Value& vectors)
{
	for (const char* name : {"state", "replacement"}) {
		ArmyTrees trees;
		std::string error;
		if (!trees.Load(Join(directory, manifest["selection"][name]["file"].asString()), error)) {
			Fail(error);
			continue;
		}
		EXPECT(trees.Name() == name);
		EXPECT(trees.Inputs().size() == manifest["selection"]["inputs"].size());
		const Tensor rows = ReadTensor(vectors["selection"][name]["rows"]);
		const Tensor margin = ReadTensor(vectors["selection"][name]["margin"]);
		const Tensor probability = ReadTensor(vectors["selection"][name]["probability"]);
		const std::size_t width = trees.Inputs().size();
		if (rows.values.size() != margin.values.size() * width || probability.values.size() != margin.values.size()) {
			Fail(std::string("selection ") + name + ": vectors of the wrong size");
			continue;
		}
		int differentMargins = 0;
		int differentProbabilities = 0;
		double worst = 0.;
		const auto started = std::chrono::steady_clock::now();
		for (std::size_t row = 0; row < margin.values.size(); ++row) {
			const std::span<const float> inputs(rows.values.data() + row * width, width);
			const float got = trees.Margin(inputs);
			differentMargins += Bits(got) != Bits(margin.values[row]);
			const float chance = trees.Probability(inputs);
			differentProbabilities += Bits(chance) != Bits(probability.values[row]);
			worst = std::max(worst, static_cast<double>(std::fabs(chance - probability.values[row])));
		}
		const double perUnit = Seconds(started) / std::max<std::size_t>(1, margin.values.size());
		EXPECT(differentMargins == 0);
		// XGBoost's logistic transform is expf of the same margin: one rounding at most.
		EXPECT(worst <= 1.2e-7);
		std::printf("  selection %s: %zu trees, %zu units, %d margins and %d probabilities differ "
					"(largest %.3g), %.2f us per unit\n",
			name, trees.TreeCount(), margin.values.size(), differentMargins, differentProbabilities, worst,
			1e6 * perUnit);
	}
}

void CheckDestination(const std::string& directory, const Json::Value& manifest, const Json::Value& vectors)
{
	OnnxModel model;
	if (!LoadModel(model, Join(directory, manifest["destination"]["file"].asString()))) {
		return;
	}
	double worst = 0.;
	double worstCenter = 0.;
	double slowest = 0.;
	for (const Json::Value& batch : vectors["destination"]) {
		const Tensor grid = ReadTensor(batch["grid"]);
		const Tensor group = ReadTensor(batch["group"]);
		const Tensor features = ReadTensor(batch["features"]);
		const Tensor offset = ReadTensor(batch["offset"]);
		const Tensor valid = ReadTensor(batch["valid"]);
		std::vector<std::vector<float>> outputs;
		std::string error;
		const auto started = std::chrono::steady_clock::now();
		if (!model.Run(
				{OnnxModel::Tensor("grid", grid.bytes, grid.shape), OnnxModel::Tensor("group", group.values, group.shape),
					OnnxModel::Tensor("features", features.values, features.shape),
					OnnxModel::Tensor("offset", offset.values, offset.shape),
					OnnxModel::Bools("valid", valid.bytes, valid.shape)},
				{"logits", "correction", "layout", "center", "points"}, outputs, error)) {
			Fail(error);
			return;
		}
		slowest = std::max(slowest, Seconds(started));
		const char* names[] = {"logits", "correction", "layout", "center", "points"};
		for (int index = 0; index < 5; ++index) {
			const Tensor expected = ReadTensor(batch[names[index]]);
			double& part = index < 3 ? worst : worstCenter;
			part = std::max(part, Difference(outputs[index], expected.values));
		}
	}
	EXPECT(worst <= manifest["vectors"]["tolerance"].asDouble());
	EXPECT(worstCenter <= manifest["vectors"]["center_tolerance"].asDouble());
	std::printf("  destination: largest error %.3g, of the center %.3g, slowest batch %.3f ms\n", worst, worstCenter,
		1000 * slowest);
}

int CheckPackage(const std::string& directory)
{
	const int before = failures;
	Json::Value manifest;
	Json::Value vectors;
	if (!ReadJson(Join(directory, "manifest.json"), manifest)) {
		return 1;
	}
	EXPECT(manifest["format"].asString() == "reason8.army-control/1");
	const Json::Value entries[] = {manifest["clock"], manifest["first_move"], manifest["selection"]["state"],
		manifest["selection"]["replacement"], manifest["destination"], manifest["vectors"]};
	for (const Json::Value& entry : entries) {
		const std::string file = entry["file"].asString();
		if (reason8::HashFile(Join(directory, file)).sha256 != entry["sha256"].asString()) {
			Fail(directory + ": " + file + " does not have the manifest's SHA-256");
		}
	}
	if (!ReadJson(Join(directory, manifest["vectors"]["file"].asString()), vectors)) {
		return 1;
	}
	const double tolerance = manifest["vectors"]["tolerance"].asDouble();
	std::printf("%s\n", directory.c_str());
	EXPECT(CheckClock(directory, manifest, vectors) <= tolerance);
	EXPECT(CheckFirstMove(directory, manifest, vectors) <= tolerance);
	CheckSelection(directory, manifest, vectors);
	CheckDestination(directory, manifest, vectors);
	return failures == before ? 0 : 1;
}

void TestMalformedTrees()
{
	const std::string prefix = R"({"format": "reason8.army-trees/1", "name": "t", "objective": "binary:logistic",
		"inputs": ["a", "b"], "base_margin": 0.5, "trees": [)";
	auto load = [&](const std::string& trees, std::string& error) {
		Json::Value document;
		Json::CharReaderBuilder builder;
		std::string errors;
		std::istringstream stream(prefix + trees + "]}");
		EXPECT(Json::parseFromStream(builder, stream, &document, &errors));
		ArmyTrees model;
		const bool loaded = model.Read(document, error);
		return std::pair{loaded, model};
	};
	std::string error;
	const std::string good = R"({"feature": [1, -1, -1], "threshold": [2, 0, 0], "left": [1, -1, -1],
		"right": [2, -1, -1], "default_left": [true, false, false], "leaf": [0, -1.5, 2]})";
	auto [loaded, model] = load(good, error);
	EXPECT(loaded);
	const float below[] = {9.f, 1.f};
	const float above[] = {9.f, 2.f};
	const float missing[] = {9.f, std::numeric_limits<float>::quiet_NaN()};
	EXPECT(model.Margin(below) == -1.0f);
	EXPECT(model.Margin(above) == 2.5f);
	EXPECT(model.Margin(missing) == -1.0f);
	EXPECT(std::fabs(model.Probability(above) - 1.f / (1.f + std::exp(-2.5f))) < 1e-7f);
	const float narrow[] = {9.f};
	EXPECT(std::isnan(model.Margin(narrow)) && std::isnan(model.Probability(narrow)));
	// A child before its parent could loop; an input past the inputs reads past the row.
	EXPECT(!load(R"({"feature": [1, -1], "threshold": [2, 0], "left": [0, -1], "right": [1, -1],
		"default_left": [true, false], "leaf": [0, 1]})",
		error)
				.first);
	EXPECT(!load(R"({"feature": [2, -1, -1], "threshold": [2, 0, 0], "left": [1, -1, -1], "right": [2, -1, -1],
		"default_left": [true, false, false], "leaf": [0, 1, 2]})",
		error)
				.first);
	EXPECT(!load(R"({"feature": [-1], "threshold": [0, 1], "left": [-1], "right": [-1],
		"default_left": [false], "leaf": [1]})",
		error)
				.first);
	// An empty tree is refused as empty, before its other fields' lengths are compared.
	EXPECT(!load(R"({"feature": [], "threshold": [1], "left": [], "right": [], "default_left": [], "leaf": []})",
		error)
				.first);
	EXPECT(error == "tree 0 is empty");
	// A value of the wrong type is refused, not thrown; a failed reload keeps the trees.
	const std::string wrongType = R"({"feature": [1, -1, -1], "threshold": [2, 0, 0], "left": [1, -1, -1],
		"right": [2, -1, -1], "default_left": [true, false, false], "leaf": [0, "one", 2]})";
	EXPECT(!load(wrongType, error).first);
	Json::Value document;
	Json::CharReaderBuilder builder;
	std::istringstream stream("[1, 2]");
	EXPECT(Json::parseFromStream(builder, stream, &document, &error));
	EXPECT(!model.Read(document, error));
	EXPECT(model.Margin(above) == 2.5f && model.TreeCount() == 1);
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "usage: test_army_models <export folder>...\n");
		return 2;
	}
	TestMalformedTrees();
	int result = failures == 0 ? 0 : 1;
	for (int index = 1; index < argc; ++index) {
		result = std::max(result, CheckPackage(argv[index]));
	}
	return result;
}
