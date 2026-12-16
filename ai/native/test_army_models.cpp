/* Retreat tree evaluation and malformed exports. GPL-2.0-or-later. */
#include "ArmyTrees.h"
#include "ControlInputs.h"
#include "RetreatInputs.h"
#include <limits>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>

using reason8::ArmyTrees;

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

void TestRetreatBundles()
{
	using namespace reason8::retreat;
	for (const std::size_t width : {LEGACY_INPUTS, INPUTS}) {
		Json::Value document;
		Json::CharReaderBuilder builder;
		std::string error;
		std::istringstream stream(R"({"format": "reason8.army-trees/1", "name": "retreat_risk",
			"objective": "binary:logistic", "base_margin": 0.5,
			"trees": [{"feature": [0, -1, -1], "threshold": [2, 0, 0], "left": [1, -1, -1],
			"right": [2, -1, -1], "default_left": [true, false, false], "leaf": [0, -1.5, 2]}]})");
		EXPECT(Json::parseFromStream(builder, stream, &document, &error));
		for (std::size_t index = 0; index < width; ++index) {
			document["inputs"].append(INPUT_NAMES[index]);
		}
		document["trees"][0]["feature"][0] = static_cast<int>(width - 1);
		ArmyTrees model;
		EXPECT(model.Read(document, error));
		EXPECT(SameInputs(model.Inputs()));
		Row row{};
		const auto inputs = std::span<const float>(row).first(model.Inputs().size());
		EXPECT(model.Margin(inputs) == -1.f);
		row[width - 1] = 2.f;
		EXPECT(model.Margin(inputs) == 2.5f);
	}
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
	EXPECT(!load("", error).first);
	for (const char* field : {"base_margin", "threshold", "leaf"}) {
		Json::Value invalid;
		Json::CharReaderBuilder builder;
		std::istringstream stream(prefix + good + "]}");
		EXPECT(Json::parseFromStream(builder, stream, &invalid, &error));
		auto& value = std::string(field) == "base_margin" ? invalid[field] : invalid["trees"][0][field][0];
		value = 1e100;
		ArmyTrees rejected;
		EXPECT(!rejected.Read(invalid, error));
	}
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

	// Non-array inputs field must be rejected.
	Json::Value objectInputs;
	std::istringstream objectInputsStream(
		R"({"format": "reason8.army-trees/1", "objective": "binary:logistic", "name": "t", "inputs": {"a": "x"}, "base_margin": 0, "trees": [)"
		+ good + "]}");
	EXPECT(Json::parseFromStream(builder, objectInputsStream, &objectInputs, &error));
	ArmyTrees modelWithObjectInputs;
	EXPECT(!modelWithObjectInputs.Read(objectInputs, error));

	// default_left: false sends NaN to the right branch.
	auto [rightLoaded, rightModel] = load(
		R"({"feature": [1, -1, -1], "threshold": [2, 0, 0], "left": [1, -1, -1], "right": [2, -1, -1],
			"default_left": [false, false, false], "leaf": [0, -1.5, 2]})",
		error);
	EXPECT(rightLoaded && rightModel.Margin(missing) == 2.5f);

	// ExportHealth handles non-finite inputs safely.
	const float nan = std::numeric_limits<float>::quiet_NaN();
	const float inf = std::numeric_limits<float>::infinity();
	EXPECT(reason8::control::ExportHealth(nan, 100.f) == 0);
	EXPECT(reason8::control::ExportHealth(50.f, nan) == 0);
	EXPECT(reason8::control::ExportHealth(inf, 100.f) == 0);
	EXPECT(reason8::control::ExportHealth(50.f, 100.f) == 50);
}

}  // namespace

int main()
{
	TestRetreatBundles();
	TestMalformedTrees();
	return failures == 0 ? 0 : 1;
}
