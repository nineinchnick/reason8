/* Standalone officer input and ONNX parity tests. GPL-2.0-or-later. */
#include "OfficerModel.h"
#include "json/json.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace reason8;

void Require(bool ok, const std::string& error)
{
	if (!ok) {
		throw std::runtime_error(error);
	}
}

void Check(float actual, float expected)
{
	// Allow fused float operations in ONNX Runtime. Compare offsets in cells.
	Require(std::abs(actual - expected) <= 0.00005f * std::max(1.f, std::abs(expected)),
		std::to_string(actual) + " differs from " + std::to_string(expected));
}

void TestInputs()
{
	OfficerAssignment task{};
	task.cellX = 1;
	task.cellZ = 3;
	task.ageFrames = 90;
	task.commanderDamage = 10;
	task.factoryDamage = 20;
	task.extractorDamage = 30;
	std::array<OfficerMember, 2> members{};
	auto& first = members.front();
	first.position = {1024, 512};
	first.displacement = {-10, 20};
	first.healthPercent = 45;
	first.lostPercent = 15;
	first.speed = 85;
	first.weaponRange = 256;
	first.order = {1536, 256};
	first.queueAgeFrames = 30;
	first.alliedFront = {0, 1536};
	first.friendlyMetal = 800;
	first.hostileMetal = 1100;
	first.hostileRange = 512;
	first.sightAgeFrames = 60;
	first.radarAgeFrames = 120;
	first.repair = {512, 0};
	first.repairPower = 150;
	first.connected = true;
	first.ground = 0.7f;
	first.route = 0.6f;
	first.governorDelayFrames = 15;
	members.back().position = {2048, 0};
	auto inputs = OfficerInputs::Pack(task, members);
	Require(!inputs.precise && inputs.units.size() == 62, "expected two members and a cell");
	Check(inputs.center.x, 1536);
	Check(inputs.center.z, 256);
	Check(inputs.goal.x, 1536);
	Check(inputs.goal.z, 3584);
	const float expected[] = {
		-0.5f, 0.25f, -0.1f, 0.2f, 0.45f, 0.15f, 0.85f, 0.25f, 0.5f, -0.25f, 1, std::log(2.f),
		-1, 1, 0.8f, 1.1f, 0.5f, std::log(3.f), std::log(5.f), -0.5f, -0.5f, 1.5f, 1, 0.7f,
		0.6f, 0.01f, 0.02f, 0.03f, std::log(4.f), 0.5f, 1,
	};
	static_assert(std::size(expected) == OfficerInputs::features);
	for (std::size_t i = 0; i < std::size(expected); ++i) {
		Check(inputs.units[i], expected[i]);
	}
	Check(inputs.units[31 + 11], -1);
	Check(inputs.units[31 + 17], -1);
	Check(inputs.units.back(), 0);
	task.point = {1540.25f, 3120.75f};
	inputs = OfficerInputs::Pack(task, members);
	Require(inputs.precise, "lost supplied point");
	Check(inputs.goal.x, 1540.25f);
	Check(inputs.goal.z, 3120.75f);
}

void TestModel(const std::string& path)
{
	OfficerModel model;
	std::string error;
	OfficerPrediction result;
	Require(!model.Predict({}, 0.f, result, error), "empty roster accepted");
	Require(!model.Load(path + "/missing.onnx", error), "missing model accepted");
	Require(model.Load(path + "/officer.onnx", error), error);
	std::ifstream stream(path + "/vectors.json");
	Json::Value vectors;
	Require(Json::parseFromStream(Json::CharReaderBuilder{}, stream, &vectors, &error), error);
	Require(vectors.size() >= 3, "missing officer vectors");
	constexpr float cell = OfficerInputs::cellSize;
	for (const auto& test : vectors) {
		OfficerInputs inputs;
		for (const auto& row : test["units"]) {
			for (const auto& value : row) {
				inputs.units.push_back(value.asFloat());
			}
		}
		inputs.center = {test["center"][0][0].asFloat() * cell, test["center"][0][1].asFloat() * cell};
		inputs.goal = {test["goal"][0][0].asFloat() * cell, test["goal"][0][1].asFloat() * cell};
		inputs.precise = test["precise"][0][0].asBool();
		const float draw = test["draw"][0].asFloat();
		Require(!model.Predict(inputs, 1.f, result, error), "upper draw endpoint accepted");
		Require(!model.Predict(inputs, -0.5f, result, error), "negative draw accepted");
		Require(model.Predict(inputs, draw, result, error), error);
		Require(static_cast<int>(result.chosen) == test["chosen"][0].asInt(), "different timing draw");
		for (unsigned i = 0; i < result.timing.size(); ++i) {
			Check(result.timing[i], test["timing"][0][i].asFloat());
		}
		for (unsigned i = 0; i < result.command.size(); ++i) {
			Check(result.command[i], test["command"][0][i].asFloat());
		}
		Check(result.shift, test["shift"][0].asFloat());
		Check((result.destination.x - inputs.center.x) / cell, test["offset"][0][0].asFloat());
		Check((result.destination.z - inputs.center.z) / cell, test["offset"][0][1].asFloat());
		Check(result.logScale.x, test["log_scale"][0][0].asFloat());
		Check(result.logScale.z, test["log_scale"][0][1].asFloat());
		Require(result.members.size() == test["units"].size(), "roster length changed");
		for (unsigned i = 0; i < result.members.size(); ++i) {
			const auto& member = result.members[i];
			Check(member.selection, test["selection"][i].asFloat());
			Check((member.destination.x - result.destination.x) / cell, test["correction"][i][0].asFloat());
			Check((member.destination.z - result.destination.z) / cell, test["correction"][i][1].asFloat());
			Check(member.displacement.x / 100, test["movement"][i][0].asFloat());
			Check(member.displacement.z / 100, test["movement"][i][1].asFloat());
			Check(member.damage, test["damage"][i].asFloat());
			Check(member.death, test["death"][i].asFloat());
		}
		inputs.units.back() = std::numeric_limits<float>::quiet_NaN();
		Require(!model.Predict(inputs, draw, result, error), "nonfinite features accepted");
		inputs.units.pop_back();
		Require(!model.Predict(inputs, draw, result, error), "short features accepted");
	}
}

}  // namespace

int main(int argc, char** argv)
{
	try {
		TestInputs();
		Require(argc > 1, "expected officer model directory");
		for (int i = 1; i < argc; ++i) {
			TestModel(argv[i]);
		}
	} catch (const std::exception& error) {
		std::cerr << "test_officer: " << error.what() << '\n';
		return 1;
	}
	return 0;
}
