/* Tests of the army's general (tools/export_army_general.py,
 * tools/export_army_orders.py, docs/reference/army-general-file.md): its
 * networks against the test vectors through ONNX Runtime (OnnxModel.h,
 * ArmyOrders.h), and its inputs, moments and matching (GeneralInputs.h).
 * ai/native/test.sh compiles and runs it on tests/models/army_general and
 * tests/models/army_orders, small random networks of formats 3 and 4, and on
 * tests/models/army_destinations.json, the examples of where units are headed
 * that the answers' queries must give alike, and on
 * tests/models/army_threat_steps.json, the steps that size threats; give it the folder of a real
 * export to check that one too:
 *
 *   ./test_army_general tests/models/army_general <data dir>/models/army_general_v4
 *
 * ONNX Runtime must give PyTorch's log-shares within the manifest's
 * tolerance, relative to values above one. It reports what one decision of
 * the network takes.
 *
 * GPL-2.0-or-later. */

#include "ArmyOrders.h"
#include "ArmyState.h"
#include "GeneralInputs.h"
#include "SightMap.h"
#include "OnnxModel.h"
#include "OrdersSteps.h"
#include "Sha256.h"

#include "json/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using reason8::OnnxModel;
using namespace reason8::general;

namespace {

int failures = 0;

void Fail(const std::string& what)
{
	if (failures < 20) {
		std::fprintf(stderr, "test_army_general: %s\n", what.c_str());
	}
	++failures;
}

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		Fail("test_army_general.cpp:" + std::to_string(line) + ": " + what);
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

bool Near(double actual, double expected, double tolerance = 1e-6)
{
	return std::fabs(actual - expected) <= tolerance;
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

/* A tensor of vectors.json as floats, NaN for null. */
std::vector<float> Values(const Json::Value& tensor)
{
	std::vector<float> values;
	for (const Json::Value& value : tensor["values"]) {
		values.push_back(value.isNull() ? std::nanf("") : value.asFloat());
	}
	return values;
}

template <std::size_t N>
bool SameNames(const Json::Value& given, const std::array<const char*, N>& expected)
{
	if (!given.isArray() || given.size() != N) {
		return false;
	}
	for (std::size_t index = 0; index < N; ++index) {
		if (given[static_cast<Json::ArrayIndex>(index)].asString() != expected[index]) {
			return false;
		}
	}
	return true;
}

void TestExport(const std::string& folder)
{
	Json::Value manifest, vectors;
	if (!ReadJson(folder + "/manifest.json", manifest) || !ReadJson(folder + "/vectors.json", vectors)) {
		return;
	}
	EXPECT(manifest["format"].asString() == "reason8.army-general/3");
	EXPECT(SameNames(manifest["classes"], CLASS_NAMES) || SameNames(manifest["classes"], PLACED_CLASS_NAMES));
	const auto names = [](const Json::Value& list) {
		std::vector<std::string> found;
		for (const Json::Value& name : list) {
			found.push_back(name.asString());
		}
		return found;
	};
	const std::vector<int> channels = ChannelIndex(names(manifest["channels"]["cells"]),
		names(manifest["channels"]["static"]), names(manifest["channels"]["global"]));
	EXPECT(!channels.empty());
	const auto read = static_cast<std::int64_t>(channels.size());
	EXPECT(SameNames(manifest["moment_kinds"], MOMENT_KIND_NAMES));
	EXPECT(manifest["settings"]["tick_frames"].asInt() == TICK_FRAMES);
	EXPECT(manifest["settings"]["event_half_life_frames"].asInt() == EVENT_HALF_LIFE_FRAMES);
	for (const char* key : {"general", "unit_classes", "maps"}) {
		const std::string file = manifest[key]["file"].asString();
		EXPECT(reason8::HashOf(folder + "/" + file).sha256 == manifest[key]["sha256"].asString());
	}
	OnnxModel network;
	std::string error;
	if (!network.Load(folder + "/" + manifest["general"]["file"].asString(), error)) {
		Fail("cannot load the general: " + error);
		return;
	}
	const double tolerance = manifest["vectors"]["tolerance"].asDouble();
	double worst = 0.;
	double slowest = 0.;
	for (const Json::Value& item : vectors["general"]) {
		const std::vector<float> inputs = Values(item["inputs"]);
		const std::vector<float> expected = Values(item["log_shares"]);
		const auto batch = item["inputs"]["shape"][0].asInt64();
		EXPECT(expected.size() == static_cast<std::size_t>(batch) * manifest["classes"].size() * manifest["horizons"].size() * CELLS);
		std::vector<std::uint8_t> onMap;
		for (const Json::Value& value : item["on_map"]["values"]) {
			onMap.push_back(static_cast<std::uint8_t>(value.asInt()));
		}
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> outputShapes;
		const std::vector<std::int64_t> expectedShape = {
			batch, static_cast<std::int64_t>(manifest["classes"].size()), static_cast<std::int64_t>(manifest["horizons"].size()), CELLS};
		const auto started = std::chrono::steady_clock::now();
		EXPECT(inputs.size() == static_cast<std::size_t>(batch * read) * CELLS);
		const bool ran = network.Run({OnnxModel::Tensor("inputs", inputs, {batch, read, SIDE, SIDE}),
										 OnnxModel::Bools("on_map", onMap, {batch, CELLS})},
			{"log_shares"}, outputs, error, &outputShapes);
		slowest = std::max(slowest, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
		if (!ran || outputShapes[0] != expectedShape || outputs[0].size() != expected.size()) {
			Fail("the general did not run: " + error);
			continue;
		}
		for (std::size_t index = 0; index < expected.size(); ++index) {
			const auto row = index / (expected.size() / batch);
			if (!onMap[row * CELLS + index % CELLS]) {
				EXPECT(std::isnan(expected[index]));
				EXPECT(std::isinf(outputs[0][index]) && outputs[0][index] < 0.f);  // off the map
				continue;
			}
			EXPECT(std::isfinite(expected[index]) && std::isfinite(outputs[0][index]));
			const double difference = std::fabs(outputs[0][index] - expected[index]) / std::max(1., std::fabs(double(expected[index])));
			worst = std::max(worst, difference);
		}
	}
	if (!(worst <= tolerance)) {
		Fail(folder + ": ONNX Runtime differs from PyTorch by " + std::to_string(worst));
	}
	std::printf("test_army_general: %s: largest difference %.2g, slowest run %.2f ms\n", folder.c_str(), worst, slowest);
}

std::vector<std::uint8_t> Mask(const Json::Value& tensor)
{
	std::vector<std::uint8_t> values;
	for (const Json::Value& value : tensor["values"]) {
		values.push_back(static_cast<std::uint8_t>(value.asInt()));
	}
	return values;
}

/* The largest difference of `actual` from `expected` on the map, relative to
 * values above one; false in `valid` when a value off the map is not minus
 * infinity in `actual` and missing in `expected`. */
double Difference(std::span<const float> actual, std::span<const float> expected, std::span<const std::uint8_t> onMap,
	bool& valid)
{
	double worst = 0.;
	if (actual.size() != expected.size()) {
		valid = false;
		return worst;
	}
	const std::size_t rows = onMap.size() / CELLS;
	for (std::size_t index = 0; index < expected.size(); ++index) {
		const std::size_t row = index / (expected.size() / rows);
		if (!onMap[row * CELLS + index % CELLS]) {
			valid = valid && std::isnan(expected[index]) && std::isinf(actual[index]) && actual[index] < 0.f;
			continue;
		}
		valid = valid && std::isfinite(expected[index]) && std::isfinite(actual[index]);
		worst = std::max(worst, std::fabs(actual[index] - expected[index]) / std::max(1., std::fabs(double(expected[index]))));
	}
	return worst;
}

/* A plain difference relative to values above one, of values that are all finite. */
double Difference(std::span<const float> actual, std::span<const float> expected, bool& valid)
{
	double worst = 0.;
	valid = valid && actual.size() == expected.size();
	for (std::size_t index = 0; index < std::min(actual.size(), expected.size()); ++index) {
		valid = valid && std::isfinite(expected[index]) && std::isfinite(actual[index]);
		worst = std::max(worst, std::fabs(actual[index] - expected[index]) / std::max(1., std::fabs(double(expected[index]))));
	}
	return worst;
}

/* A format 4 export: the body against the vectors, then the destinations from the
 * body's own features, as the player runs them, at the vectors' two main targets. */
void TestOrdersExport(const std::string& folder, const Json::Value& manifest, const Json::Value& vectors)
{
	reason8::ArmyOrders network;
	std::string error;
	if (!network.Load(folder, manifest, error)) {
		Fail("cannot load the army orders network: " + error);
		return;
	}
	const double tolerance = manifest["vectors"]["tolerance"].asDouble();
	const Json::Value& pairs = vectors["destinations"];
	EXPECT(!vectors["body"].empty() && pairs.size() == 2 * vectors["body"].size());
	std::map<std::string, double> worst{{"when", 0.}, {"plan", 0.}, {"features", 0.}, {"destinations", 0.}};
	double ignored = std::numeric_limits<double>::infinity();
	double slowestBody = 0., slowestDestinations = 0.;
	int comparedTargets = 0;
	bool valid = true;
	for (Json::ArrayIndex index = 0; index < vectors["body"].size() && 2 * index + 1 < pairs.size(); ++index) {
		const Json::Value& item = vectors["body"][index];
		const std::vector<float> inputs = Values(item["inputs"]);
		const std::vector<std::uint8_t> onMap = Mask(item["on_map"]);
		const auto batch = item["inputs"]["shape"][0].asInt64();
		reason8::ArmyOrders::Reading reading;
		auto started = std::chrono::steady_clock::now();
		if (!network.Read(inputs, onMap, batch, reading, error)) {
			Fail("the body did not run: " + error);
			continue;
		}
		slowestBody = std::max(slowestBody, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
		worst["when"] = std::max(worst["when"], Difference(reading.When(), Values(item["when"]), valid));
		worst["plan"] = std::max(worst["plan"], Difference(reading.Plan(), Values(item["plan"]), onMap, valid));
		worst["features"] = std::max(worst["features"], Difference(reading.Features(), Values(item["features"]), valid));
		const Json::Value& first = pairs[2 * index];
		const Json::Value& distant = pairs[2 * index + 1];
		if (first["reading"].asString() != "first_choice" || distant["reading"].asString() != "distant"
			|| first["plan_cell"]["values"] == distant["plan_cell"]["values"]) {
			Fail(folder + ": the destination vectors of a moment are not its first choice and a distant target");
			continue;
		}
		std::vector<float> atFirst;
		for (const Json::Value* target : {&first, &distant}) {
			std::vector<std::int64_t> cells;
			for (const Json::Value& cell : (*target)["plan_cell"]["values"]) {
				cells.push_back(cell.asInt64());
			}
			std::vector<float> logShares;
			started = std::chrono::steady_clock::now();
			if (!network.Destinations(reading, cells, onMap, logShares, error)) {
				Fail("the destinations did not run: " + error);
				break;
			}
			slowestDestinations = std::max(slowestDestinations,
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
			const std::vector<float> expected = Values((*target)["destinations"]);
			worst["destinations"] = std::max(worst["destinations"], Difference(logShares, expected, onMap, valid));
			if (target == &first) {
				atFirst = logShares;
				continue;
			}
			// a library that answered at the first choice where the distant target was asked
			bool unused = true;
			ignored = std::min(ignored, Difference(atFirst, expected, onMap, unused));
			++comparedTargets;
		}
	}
	EXPECT(valid);
	EXPECT(comparedTargets == static_cast<int>(vectors["body"].size()));
	for (const auto& [answer, difference] : worst) {
		if (!(difference <= tolerance)) {
			Fail(folder + ": ONNX Runtime's " + answer + " differs from PyTorch by " + std::to_string(difference));
		}
	}
	if (!(ignored > tolerance)) {
		Fail(folder + ": the vectors cannot tell a library that ignores the main target");
	}
	std::printf("test_army_general: %s: largest differences when %.2g, plan %.2g, features %.2g, destinations %.2g; "
				"slowest body %.2f ms, destinations %.2f ms\n",
		folder.c_str(), worst["when"], worst["plan"], worst["features"], worst["destinations"], slowestBody,
		slowestDestinations);
}

/* What the loader refuses: another format or classes, malformed entries, a graph
 * that is not its manifest's, and graphs named with other inputs or outputs. */
void TestOrdersRefusals(const std::string& folder, const Json::Value& manifest)
{
	const auto refused = [&](const auto& change) {
		Json::Value changed = manifest;
		change(changed);
		reason8::ArmyOrders network;
		std::string error;
		return !network.Load(folder, changed, error) && !error.empty();
	};
	EXPECT(!refused([](Json::Value&) {}));
	EXPECT(refused([](Json::Value& changed) { changed["format"] = "reason8.army-general/3"; }));
	EXPECT(refused([](Json::Value& changed) { changed.removeMember("answers"); }));
	EXPECT(refused([](Json::Value& changed) { changed["classes"][0] = "fighter"; }));
	EXPECT(refused([](Json::Value& changed) { changed["channels"]["global"] = 3; }));
	EXPECT(refused([](Json::Value& changed) { changed["headed"] = "yes"; }));
	EXPECT(refused([](Json::Value& changed) { changed["networks"] = Json::Value(Json::arrayValue); }));
	EXPECT(refused([](Json::Value& changed) { changed["networks"]["body"]["file"] = Json::Value(Json::objectValue); }));
	for (const char* graph : {"body", "destinations"}) {
		EXPECT(refused([&](Json::Value& changed) { changed["networks"][graph]["sha256"] = std::string(64, '0'); }));
		EXPECT(refused([&](Json::Value& changed) { changed["networks"][graph]["inputs"].append("tick"); }));
		EXPECT(refused([&](Json::Value& changed) { changed["networks"][graph]["outputs"][0] = "log_shares"; }));
	}
	EXPECT(refused([](Json::Value& changed) {
		changed["networks"]["destinations"]["inputs"][1] = "on_map";
		changed["networks"]["destinations"]["inputs"][2] = "plan_cell";
	}));
	// the destinations graph, named and hashed as the body: its own inputs give it away
	EXPECT(refused([](Json::Value& changed) {
		changed["networks"]["body"]["file"] = changed["networks"]["destinations"]["file"];
		changed["networks"]["body"]["sha256"] = changed["networks"]["destinations"]["sha256"];
	}));
}

/* What reading and the destinations refuse: inputs that are not whole moments, and
 * main targets off their moment's map; and that each row keeps its own map. */
void TestOrdersCalls(const std::string& folder, const Json::Value& manifest, const Json::Value& vectors)
{
	reason8::ArmyOrders network;
	std::string error;
	if (!network.Load(folder, manifest, error)) {
		Fail("cannot load the army orders network: " + error);
		return;
	}
	const Json::Value& item = vectors["body"][0];
	const std::vector<float> inputs = Values(item["inputs"]);
	std::vector<std::uint8_t> onMap = Mask(item["on_map"]);
	const auto batch = item["inputs"]["shape"][0].asInt64();
	EXPECT(batch == 2);
	reason8::ArmyOrders::Reading reading;
	std::vector<float> longer = inputs;
	longer.push_back(0.f);
	EXPECT(!network.Read(inputs, onMap, 0, reading, error));
	EXPECT(!network.Read(inputs, onMap, std::numeric_limits<std::int64_t>::max(), reading, error));
	EXPECT(!network.Read(longer, onMap, batch, reading, error));
	EXPECT(!network.Read(inputs, std::span(onMap).first(onMap.size() - 1), batch, reading, error));
	// the planes of where the army is headed come after the channels: a network that
	// does not read them takes fewer inputs a moment
	EXPECT(network.Headed() == manifest["headed"].asBool());
	Json::Value other = manifest;
	other["headed"] = !manifest["headed"].asBool();
	reason8::ArmyOrders otherNetwork;
	EXPECT(otherNetwork.Load(folder, other, error) && otherNetwork.Headed() == !network.Headed());
	EXPECT(!otherNetwork.Read(inputs, onMap, batch, reading, error));
	// the second moment's map loses a cell the first keeps
	int dropped = -1;
	for (int cell = 0; cell < CELLS; ++cell) {
		if (onMap[cell] && onMap[CELLS + cell]) {
			dropped = cell;
		}
	}
	if (dropped < 0) {
		Fail(folder + ": the first vectors' two moments share no cell of their maps");
		return;
	}
	onMap[CELLS + dropped] = 0;
	if (!network.Read(inputs, onMap, batch, reading, error)) {
		Fail("the body did not read moments of two maps: " + error);
		return;
	}
	EXPECT(std::isfinite(reading.Plan()[dropped]) && std::isinf(reading.Plan()[CELLS + dropped]));
	std::vector<float> logShares;
	std::int64_t inside = 0;
	while (inside < CELLS && !(onMap[inside] && onMap[CELLS + inside])) {
		++inside;
	}
	EXPECT(inside < CELLS);
	const std::vector<std::int64_t> valid{inside, inside};
	EXPECT(network.Destinations(reading, valid, onMap, logShares, error));
	for (const std::int64_t wrong : {std::int64_t{-1}, std::int64_t{CELLS}, std::int64_t{dropped}}) {
		const std::vector<std::int64_t> cells{inside, wrong};
		EXPECT(!network.Destinations(reading, cells, onMap, logShares, error));
	}
	const std::vector<std::int64_t> one{inside};
	EXPECT(!network.Destinations(reading, one, onMap, logShares, error));
	reason8::ArmyOrders::Reading none;
	EXPECT(!network.Destinations(none, {}, {}, logShares, error));
}

void TestFolder(const std::string& folder)
{
	Json::Value manifest, vectors;
	if (!ReadJson(folder + "/manifest.json", manifest) || !ReadJson(folder + "/vectors.json", vectors)) {
		return;
	}
	if (manifest["format"].asString() != reason8::ArmyOrders::FORMAT) {
		TestExport(folder);
		return;
	}
	TestOrdersRefusals(folder, manifest);
	TestOrdersCalls(folder, manifest, vectors);
	TestOrdersExport(folder, manifest, vectors);
}

void TestHalf()
{
	EXPECT(RoundToHalf(1.f) == 1.f);
	EXPECT(RoundToHalf(0.1f) == 0.0999755859375f);
	EXPECT(RoundToHalf(1.f + 1.f / 2048.f) == 1.f);  // a tie goes to even
	EXPECT(RoundToHalf(1.f + 3.f / 2048.f) == 1.f + 2.f / 1024.f);
	EXPECT(RoundToHalf(70000.f) == std::numeric_limits<float>::infinity());
	EXPECT(RoundToHalf(1e-6f) == std::nearbyint(1e-6f * 16777216.f) / 16777216.f);
	EXPECT(HalfBits(1.f) == 0x3c00);
	EXPECT(HalfBits(-2.f) == 0xc000);
	EXPECT(HalfBits(RoundToHalf(0.1f)) == 0x2e66);
	EXPECT(HalfBits(0.f) == 0);
}

void TestLayout()
{
	// a 6 x 10 map (All That Glitters) with the player in the high corner
	const Layout layout = Layout::Of(6144.f, 10240.f, 5000.f, 9000.f);
	EXPECT(layout.columns == 6 && layout.rows == 10 && layout.flipX && layout.flipZ);
	EXPECT(layout.CellOf(5000.f, 9000.f) == 1 * SIDE + 1);
	EXPECT(layout.CellOf(100.f, 100.f) == 9 * SIDE + 5);
	EXPECT(layout.CellOf(-5.f, 99999.f) == 0 * SIDE + 5);
	float x = 0.f, z = 0.f;
	layout.Centre(1 * SIDE + 1, x, z);
	EXPECT(x == 4608.f && z == 8704.f);
	EXPECT(layout.OnMap(9 * SIDE + 5) && !layout.OnMap(10 * SIDE) && !layout.OnMap(6));
}

void TestMirroredStart()
{
	const Start start{.x = 1000.f, .z = 2000.f};
	const auto glitters = Mirrored("All That Glitters v2.2.3", 6144.f, 10240.f, start);
	EXPECT(glitters && glitters->x == 1000.f && glitters->z == 8240.f);
	const auto rosetta = Mirrored("Rosetta", 6144.f, 10240.f, start);
	EXPECT(rosetta && rosetta->x == 5144.f && rosetta->z == 2000.f);
	const auto isthmus = Mirrored("Supreme Isthmus v2.1", 6144.f, 10240.f, start);
	EXPECT(isthmus && isthmus->x == 2000.f && isthmus->z == 1000.f);
	EXPECT(!Mirrored("Unknown Rosetta", 6144.f, 10240.f, start));
}

void TestStarts()
{
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 0, 5000.f, 1000.f}, {2, 1, 5100.f, 9100.f}, {3, 1, 900.f, 9300.f}};
	const std::map<int, int> across = AcrossFront("All That Glitters v2.2.3", starts, 6144.f, 10240.f);
	EXPECT(across.at(0) == 3 && across.at(3) == 0 && across.at(1) == 2 && across.at(2) == 1);
	EXPECT(AcrossFront("Some Other Map", starts, 6144.f, 10240.f).empty());
	// uneven sides, either one first: the smaller side is matched in full
	for (const int largerAllyTeam : {0, 1}) {
		const int smaller = 1 - largerAllyTeam;
		const std::vector<Start> uneven = {{0, largerAllyTeam, 1000.f, 1000.f}, {1, largerAllyTeam, 5000.f, 1000.f},
			{4, largerAllyTeam, 3000.f, 1000.f}, {2, smaller, 5100.f, 9100.f}, {3, smaller, 900.f, 9300.f}};
		const std::map<int, int> pairs = AcrossFront("All That Glitters v2.2.3", uneven, 6144.f, 10240.f);
		EXPECT(pairs.size() == 4 && pairs.at(0) == 3 && pairs.at(3) == 0 && pairs.at(1) == 2 && pairs.at(2) == 1);
	}
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 3, {{1500.f, 1500.f}, {1600.f, 1400.f}});
	EXPECT(map[ON_MAP * CELLS + 0] == 1.f && map[ON_MAP * CELLS + 6] == 0.f);
	EXPECT(map[X * CELLS + 5] == RoundToHalf(5.f / 12.f));
	EXPECT(map[OWN_START * CELLS + 0] == 1.f);
	EXPECT(map[ALLY_STARTS * CELLS + 4] == 1.f);
	EXPECT(map[ACROSS_START * CELLS + 9 * SIDE + 0] == 1.f);
	EXPECT(map[ENEMY_STARTS * CELLS + 8 * SIDE + 4] == 1.f);
	EXPECT(map[METAL_SPOTS * CELLS + 1 * SIDE + 1] == RoundToHalf(std::log1p(2.f)));
	EXPECT(map[FRONT * CELLS + 0] < 0.1f && map[FRONT * CELLS + 9 * SIDE] > 0.9f);
	EXPECT(Near(WayForward(starts, 0, 1000.f, 1000.f), 0.) && Near(WayForward(starts, 0, 900.f, 9300.f), 1.));
}

// The values reason8.army.general's across_front and _static give for the same starts
// and spots, with 02_army.sql's held side.
void TestStartSpots()
{
	const std::vector<Start> starts = {{0, 0, 1100.f, 1050.f}, {1, 0, 4900.f, 1100.f}, {2, 1, 4000.f, 7500.f}, {3, 1, 1000.f, 9200.f}};
	const std::vector<StartLayout> layouts = {
		{.playersPerSide = 3, .sides = {{{{0.f, 0.f}}, {{9000.f, 9000.f}}}}},
		{.playersPerSide = 2, .sides = {{{{1000.f, 1000.f}, {5000.f, 1000.f}}, {{5100.f, 9100.f}, {900.f, 9300.f}}}}},
	};
	const std::vector<Start> enemies = EnemySpots(layouts, starts, 0);
	EXPECT(enemies.size() == 2 && enemies[0].team == 2 && enemies[0].x == 5100.f && enemies[1].team == 3 && enemies[1].z == 9300.f);
	const std::vector<Start> others = EnemySpots(layouts, starts, 1);
	EXPECT(others.size() == 2 && others[0].team == 0 && others[1].team == 1);
	EXPECT(AcrossSpot("All That Glitters v2.2.3", starts, starts[0], enemies, 6144.f, 10240.f) == 3);
	EXPECT(AcrossSpot("All That Glitters v2.2.3", starts, starts[1], enemies, 6144.f, 10240.f) == 2);
	EXPECT(AcrossSpot("All That Glitters v2.2.3", starts, starts[3], others, 6144.f, 10240.f) == 0);
	EXPECT(AcrossSpot("Some Other Map", starts, starts[0], enemies, 6144.f, 10240.f) == -1);
	// the layout is the one for the most players of one ally team; none for one of four
	const std::vector<Start> bigger = {{0, 0, 1100.f, 1050.f}, {1, 0, 4900.f, 1100.f}, {4, 0, 3000.f, 1000.f}, {2, 1, 5000.f, 9000.f}};
	EXPECT(EnemySpots(layouts, bigger, 0).size() == 1 && EnemySpots(layouts, bigger, 0)[0].team == 1);
	EXPECT(EnemySpots(layouts, bigger, 1).size() == 1 && EnemySpots(layouts, bigger, 1)[0].team == 0);
	// both players' mirrored starts are nearest spot 5: the least total gives it to team 1, which is
	// nearer, and team 0 its second choice, where pairing in team order would not
	const std::vector<Start> crowded = {{0, 0, 1400.f, 1000.f}, {1, 0, 1000.f, 1000.f}, {2, 1, 9.f, 9.f}};
	const std::vector<Start> spotsAcross = {{5, -1, 1100.f, 9240.f}, {6, -1, 4000.f, 9240.f}};
	EXPECT(AcrossSpot("All That Glitters v2.2.3", crowded, crowded[0], spotsAcross, 6144.f, 10240.f) == 6);
	EXPECT(AcrossSpot("All That Glitters v2.2.3", crowded, crowded[1], spotsAcross, 6144.f, 10240.f) == 5);
	const std::vector<Start> fours = {{0, 0, 0.f, 0.f}, {1, 0, 1.f, 0.f}, {2, 0, 2.f, 0.f}, {3, 0, 3.f, 0.f}, {4, 1, 9.f, 9.f}};
	EXPECT(EnemySpots(layouts, fours, 0).empty());
	// equally near both sides: the lower side is held
	const std::vector<StartLayout> even = {{.playersPerSide = 1, .sides = {{{{0.f, 100.f}}, {{0.f, -100.f}}}}}};
	const std::vector<Start> middle = {{0, 0, 0.f, 0.f}, {1, 1, 9.f, 9.f}};
	EXPECT(EnemySpots(even, middle, 0).size() == 1 && EnemySpots(even, middle, 0)[0].team == 1);

	const Layout layout = Layout::Of(6144.f, 10240.f, 1100.f, 1050.f);
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], enemies, 3, {});
	EXPECT(map[OWN_START * CELLS + 1 * SIDE + 1] == 1.f && map[ALLY_STARTS * CELLS + 1 * SIDE + 4] == 1.f);
	EXPECT(map[ACROSS_START * CELLS + 9 * SIDE + 0] == 1.f && map[ENEMY_STARTS * CELLS + 8 * SIDE + 4] == 1.f);
	float across = 0.f, enemy = 0.f;
	for (int cell = 0; cell < CELLS; ++cell) {
		across += map[ACROSS_START * CELLS + cell];
		enemy += map[ENEMY_STARTS * CELLS + cell];
	}
	// the enemy teams' own starts are not read: team 2 started away from every spot
	EXPECT(across == 1.f && enemy == 1.f);
	EXPECT(map[FRONT * CELLS + 0] == 0.08306884765625f && map[FRONT * CELLS + 4] == 0.0709228515625f);
	EXPECT(map[FRONT * CELLS + 2 * SIDE + 3] == 0.2264404296875f && map[FRONT * CELLS + 5 * SIDE + 2] == 0.54443359375f);
	EXPECT(map[FRONT * CELLS + 9 * SIDE + 5] == 0.9130859375f);
}

void TestInputs()
{
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	View view;
	view.frame = 3000;
	view.timeFrame = 3000;
	view.tick = false;
	view.kinds = 1u << 2;  // threat
	view.armyMetal = 300.f;
	view.armyUnits = 3;
	const int artillery = 2, antiair = 3;
	EXPECT(std::string(CLASS_NAMES[artillery]) == "artillery" && std::string(CLASS_NAMES[antiair]) == "antiair");
	view.friends.push_back({500.f, 500.f, true, 100.f, true});
	view.friends.back().armyClass = artillery;
	view.friends.push_back({1500.f, 500.f, true, 200.f, true});
	view.friends.back().armyClass = antiair;
	view.friends.push_back({1500.f, 500.f, false, 50.f, false, true});  // an ally's scout: no class
	view.friends.push_back({1500.f, 500.f, false, 300.f, true});
	view.friends.back().armyClass = antiair;
	Friendly extractor;
	extractor.x = 300.f;
	extractor.z = 300.f;
	extractor.own = true;
	extractor.metal = 50.f;
	extractor.extractor = true;
	extractor.structure = true;
	view.friends.push_back(extractor);
	view.enemies.push_back({5000.f, 9000.f, true, 1, 120.f, true, true, artillery});
	view.enemies.push_back({5000.f, 9000.f, true, 2, 80.f, true, true});
	view.enemies.push_back({5000.f, 9000.f, false});
	view.hurt.push_back({2900, 500.f, 500.f, true, 100.f});
	view.hurt.push_back({2900, 500.f, 500.f, false, 0.f});
	view.hurt.push_back({1000, 500.f, 500.f, false, 0.f});  // too old to count
	view.happenings.push_back({3000 - EVENT_HALF_LIFE_FRAMES, THREAT, 500.f, 500.f});
	view.happenings.push_back({3000 - EVENT_FRAMES, PING, 500.f, 500.f});  // too old
	view.friends.push_back({500.f, 500.f, true, 20.f, false, true});
	view.scoutMetal = 20.f;
	const Grid grid = Inputs(view, layout, map);
	view.friends.back().armyClass = CLASSES;
	const Grid withScoutPlacement = Inputs(view, layout, map);
	EXPECT(std::memcmp(grid.data(), withScoutPlacement.data(), grid.size() * sizeof(float)) == 0);
	EXPECT(grid[OWN_SCOUTS * CELLS] == RoundToHalf(std::log1p(0.2f)));
	const auto at = [&grid](int channel, int cell) { return grid[static_cast<std::size_t>(channel) * CELLS + cell]; };
	EXPECT(at(OWN_ARMY, 0) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(OWN_ARMY, 1) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(OWN_SHARE, 1) == RoundToHalf(200.f / 300.f));
	EXPECT(at(ALLY_ARMY, 1) == RoundToHalf(std::log1p(3.5f)));
	EXPECT(at(OWN_CLASS_CHANNEL + artillery, 0) == RoundToHalf(std::log1p(1.f)) && at(OWN_CLASS_CHANNEL + artillery, 1) == 0.f);
	EXPECT(at(OWN_CLASS_CHANNEL + antiair, 1) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(ALLY_CLASS_CHANNEL + antiair, 1) == RoundToHalf(std::log1p(3.f)));
	EXPECT(at(OWN_EXTRACTORS, 0) == RoundToHalf(std::log1p(1.f)) && at(OWN_STRUCTURES, 0) == 0.f);
	const int enemyCell = layout.CellOf(5000.f, 9000.f);
	EXPECT(at(ENEMY_ARMY, enemyCell) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(ENEMY_PLAYERS, enemyCell) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(ENEMY_CLASS_CHANNEL + artillery, enemyCell) == RoundToHalf(std::log1p(1.2f)));
	EXPECT(at(ENEMY_RADAR, enemyCell) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(LOST_METAL, 0) == RoundToHalf(std::log1p(1.f)) && at(DAMAGED, 0) == RoundToHalf(std::log1p(1.f)));
	const int events = FIRST_EVENT_CHANNEL;
	EXPECT(at(events + THREAT, 0) == 0.5f && at(events + PING, 0) == 0.f);
	const int globals = CELL_CHANNELS + STATIC_CHANNELS;
	EXPECT(at(globals + 0, 77) == RoundToHalf(3000.f / 36000.f));
	EXPECT(at(globals + 1, 0) == RoundToHalf(std::log1p(0.3f)));
	EXPECT(at(globals + 3, 0) == RoundToHalf(std::log1p(0.2f)));
	EXPECT(at(globals + 4, 0) == 0.f && at(globals + 7, 0) == 1.f && at(globals + 5, 0) == 0.f);
	EXPECT(at(CELL_CHANNELS + OWN_START, 0) == 1.f);
}

void TestKnowledge()
{
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	View view;
	view.frame = 3000;
	view.timeFrame = 3000;
	Friendly hurtTank;
	hurtTank.x = 500.f;
	hurtTank.z = 500.f;
	hurtTank.own = true;
	hurtTank.army = true;
	hurtTank.moves = true;
	hurtTank.metal = 200.f;
	hurtTank.tech = 2;
	hurtTank.health = 0.5f;
	view.friends.push_back(hurtTank);
	Friendly solar;
	solar.x = 1500.f;
	solar.z = 500.f;
	solar.own = true;
	solar.structure = true;
	solar.metal = 100.f;
	solar.building = ENERGY;
	view.friends.push_back(solar);
	Friendly movingWithKind = solar;  // only buildings that stand count as buildings
	movingWithKind.moves = true;
	view.friends.push_back(movingWithKind);
	Enemy tower;
	tower.x = 2560.f;
	tower.z = 512.f;
	tower.moves = false;
	tower.metal = 300.f;
	tower.building = TOWERS;
	tower.range = 600.f;
	view.enemies.push_back(tower);
	RememberedEnemy blip;
	blip.x = 500.f;
	blip.z = 500.f;
	view.remembered.push_back(blip);
	RememberedEnemy older;
	older.x = 5500.f;
	older.z = 500.f;
	older.typeKnown = true;
	older.mobileArmy = true;
	older.metal = 100.f;
	older.ageFrames = 1800;
	view.remembered.push_back(older);
	RememberedEnemy fresh = older;
	fresh.metal = 300.f;
	fresh.ageFrames = 0;
	view.remembered.push_back(fresh);
	view.commanders.push_back({.x = 500.f, .z = 1500.f, .ageFrames = 1800});
	view.wrecks.push_back({.x = 500.f, .z = 500.f, .metal = 150.f});
	view.unclearedStarts.push_back({5000.f, 9000.f});
	view.enemyArmyBefore.push_back({.x = 1500.f, .z = 1500.f, .metal = 400.f});
	view.sight.known = true;
	view.sight.covered[0] = true;
	view.sight.inSight[0] = 0.5;
	view.sight.unseenAge[0] = 0.25;
	view.sight.inSight[1] = 1.;  // a cell with no square of the coverage grid reads none
	view.economy = {.ownMetal = 10.f, .ownEnergy = 100.f, .teamMetal = 30.f, .teamEnergy = 0.f, .largestEnemyArmy = 1000.f};
	const Grid grid = Inputs(view, layout, map);
	const auto at = [&grid](int channel, int cell) { return grid[static_cast<std::size_t>(channel) * CELLS + cell]; };
	const auto metal = [](float value) { return RoundToHalf(std::log1p(value / 100.f)); };
	EXPECT(at(OWN_ARMY_DAMAGE, 0) == 0.5f && at(OWN_ARMY_TECH2, 0) == metal(200.f));
	EXPECT(at(OWN_BUILDINGS + ENERGY, 1) == metal(100.f) && at(OWN_BUILDINGS + EXTRACTORS, 1) == 0.f);
	EXPECT(at(ENEMY_SEEN_BUILDINGS + TOWERS, 2) == metal(300.f) && at(ENEMY_STRUCTURES, 2) == metal(300.f));
	// the tower's 600 reach the squares beside its own, 512 away, and not the corner, 724 away
	for (const int cell : {1, 2, 3, SIDE + 2}) {
		EXPECT(at(ENEMY_TOWER_REACH, cell) == metal(300.f));
	}
	EXPECT(at(ENEMY_TOWER_REACH, SIDE + 1) == 0.f && at(ENEMY_TOWER_REACH, 0) == 0.f && at(ENEMY_ANTIAIR_REACH, 2) == 0.f);
	EXPECT(at(ENEMY_REMEMBERED_BLIPS, 0) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(ENEMY_REMEMBERED_ARMY, 5) == metal(400.f));
	EXPECT(at(ENEMY_REMEMBERED_AGE, 5) == RoundToHalf(100.f * 1800.f / 400.f / REMEMBER_MOBILE_FRAMES));
	EXPECT(at(ENEMY_COMMANDERS, SIDE) == 0.5f);
	EXPECT(at(WRECK_METAL, 0) == metal(150.f));
	EXPECT(at(ENEMY_STARTS_UNCLEARED, layout.CellOf(5000.f, 9000.f)) == 1.f);
	EXPECT(at(ENEMY_ARMY_BEFORE, SIDE + 1) == metal(400.f));
	EXPECT(at(IN_SIGHT, 0) == 0.5f && at(UNSEEN_AGE, 0) == 0.25f && at(IN_SIGHT, 1) == 0.f);
	EXPECT(at(OWN_HEADING, 0) == 0.f);
	const int globals = CELL_CHANNELS + STATIC_CHANNELS;
	EXPECT(at(globals + OWN_METAL_INCOME, 7) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(globals + OWN_ENERGY_INCOME, 7) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(globals + TEAM_METAL_INCOME, 7) == RoundToHalf(std::log1p(3.f)));
	EXPECT(at(globals + LARGEST_ENEMY_ARMY, 7) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(globals + HIDDEN, 7) == 0.f);
}

void TestMapWeaponReach()
{
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	View view;
	view.frame = 3000;
	view.timeFrame = 3000;
	Enemy tower;
	tower.x = 2560.f;
	tower.z = 512.f;
	tower.moves = false;
	tower.metal = 300.f;
	tower.building = TOWERS;
	tower.range = 600.f;
	view.enemies.push_back(tower);
	RememberedEnemy silo;  // remembered, as a silo seen once at the back of a base is
	silo.x = 5500.f;
	silo.z = 9500.f;
	silo.typeKnown = true;
	silo.moves = false;
	silo.metal = 8000.f;
	silo.building = TOWERS;
	silo.range = 72000.f;
	silo.mapWeapon = true;
	view.remembered.push_back(silo);
	const Grid grid = Inputs(view, layout, map);
	const auto at = [&grid](int channel, int cell) { return grid[static_cast<std::size_t>(channel) * CELLS + cell]; };
	const auto metal = [](float value) { return RoundToHalf(std::log1p(value / 100.f)); };
	EXPECT(at(ENEMY_LOCAL_TOWER_REACH, 2) == metal(300.f) && at(ENEMY_MAP_WEAPON_REACH, 2) == metal(8000.f));
	EXPECT(at(ENEMY_TOWER_REACH, 2) == metal(8300.f));
	const int acrossTheMap = layout.CellOf(500.f, 9500.f);
	EXPECT(at(ENEMY_LOCAL_TOWER_REACH, acrossTheMap) == 0.f && at(ENEMY_MAP_WEAPON_REACH, acrossTheMap) == metal(8000.f));
	EXPECT(at(ENEMY_TOWER_REACH, acrossTheMap) == metal(8000.f) && at(ENEMY_ANTIAIR_REACH, acrossTheMap) == 0.f);
}

void TestGround()
{
	const std::vector<Start> starts = {{0, 0, 5000.f, 9000.f}, {1, 1, 1000.f, 1000.f}};
	const Layout layout = Layout::Of(6144.f, 10240.f, 5000.f, 9000.f);
	Ground ground(10, std::vector<std::array<float, TERRAIN>>(6, {0.f, 0.f, 1.f}));
	ground[2][1] = {0.3f, 1.f, 0.f};
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {}, ground);
	const int flipped = (6 - 1 - 1) + (10 - 1 - 2) * SIDE;
	EXPECT(map[HEIGHT * CELLS + flipped] == RoundToHalf(0.3f));
	EXPECT(map[(HEIGHT + 1) * CELLS + flipped] == 1.f && map[(HEIGHT + 2) * CELLS + flipped] == 0.f);
	EXPECT(map[(HEIGHT + 2) * CELLS + 0] == 1.f && map[(HEIGHT + 2) * CELLS + 6] == 0.f);  // off the map: none
	const StaticPlanes flat = MapInputs(layout, starts, &starts[0], 1, {});
	EXPECT(flat[(HEIGHT + 2) * CELLS + 0] == 0.f);
}

void TestChannelIndex()
{
	const std::vector<std::string> cells = {"own_army", "enemy_army", "wreck_metal"};
	const std::vector<std::string> statics = {"on_map", "passable"};
	const std::vector<std::string> globals = {"minute", "largest_enemy_army"};
	const std::vector<int> index = ChannelIndex(cells, statics, globals);
	EXPECT((index
		== std::vector<int>{OWN_ARMY, ENEMY_ARMY, WRECK_METAL, CELL_CHANNELS + ON_MAP, CELL_CHANNELS + HEIGHT + 2,
			CELL_CHANNELS + STATIC_CHANNELS + MINUTE, CELL_CHANNELS + STATIC_CHANNELS + LARGEST_ENEMY_ARMY}));
	const std::vector<std::string> swapped = {"enemy_army", "own_army"};
	const std::vector<std::string> unknown = {"own_army", "own_pizza"};
	EXPECT(ChannelIndex(swapped, statics, globals).empty() && ChannelIndex(unknown, statics, globals).empty());
	Grid grid(static_cast<std::size_t>(CHANNELS) * CELLS);
	for (std::size_t value = 0; value < grid.size(); ++value) {
		grid[value] = static_cast<float>(value / CELLS);
	}
	const Grid kept = Selected(grid, index);
	EXPECT(kept.size() == index.size() * CELLS);
	EXPECT(kept[2 * CELLS + 5] == static_cast<float>(WRECK_METAL) && kept[6 * CELLS] == static_cast<float>(index[6]));
}

void TestCoverage()
{
	const Layout layout = Layout::Of(2048.f, 2048.f, 100.f, 100.f);
	Coverage coverage;
	coverage.Size(2048.f, 2048.f);  // squares of 32
	EXPECT(coverage.Squares() == 64 * 64 && !coverage.Cells(layout).known);
	std::vector<bool> leftQuarter(coverage.Squares(), false);
	for (int index = 0; index < coverage.Squares(); ++index) {
		leftQuarter[static_cast<std::size_t>(index)] = index % 64 < 16;
	}
	coverage.Sample(150, leftQuarter);
	SightCells cells = coverage.Cells(layout);
	EXPECT(cells.known && cells.covered[0] && cells.covered[SIDE + 1] && !cells.covered[2]);
	EXPECT(Near(cells.inSight[0], 0.5) && Near(cells.unseenAge[0], 0.5) && Near(cells.inSight[1], 0.) && Near(cells.unseenAge[1], 1.));
	EXPECT(Near(coverage.SeenNear(layout, 256.f, 256.f, 100.f, CLEAR_FRAMES), 1.));
	EXPECT(Near(coverage.SeenNear(layout, 768.f, 256.f, 100.f, CLEAR_FRAMES), 0.));
	EXPECT(coverage.SeenNear(layout, 5000.f, 5000.f, 100.f, CLEAR_FRAMES) < 0.);
	const std::vector<bool> none(coverage.Squares(), false);
	coverage.Sample(150 + CLEAR_FRAMES, none);
	cells = coverage.Cells(layout);
	EXPECT(Near(cells.inSight[0], 0.) && Near(cells.unseenAge[0], 0.5 + 0.5 * CLEAR_FRAMES / UNSEEN_FRAMES));
	EXPECT(Near(coverage.SeenNear(layout, 256.f, 256.f, 100.f, CLEAR_FRAMES), 1.));
	coverage.Sample(300 + CLEAR_FRAMES, none);
	EXPECT(Near(coverage.SeenNear(layout, 256.f, 256.f, 100.f, CLEAR_FRAMES), 0.));
	// a map taller than its cells: the squares below the grid's last row are left out
	Coverage tall;
	tall.Size(1024.f, 1500.f);
	const Layout one = Layout::Of(1024.f, 1500.f, 100.f, 100.f);
	tall.Sample(150, std::vector<bool>(tall.Squares(), true));
	EXPECT(tall.SeenNear(one, 512.f, 1450.f, 40.f, CLEAR_FRAMES) < 0. && Near(tall.Cells(one).inSight[0], 1.));
}

void TestStructuresGoneBySquare()
{
	Coverage coverage;
	coverage.Size(2048.f, 2048.f);  // squares of 32
	EXPECT(!coverage.InSight(40.f, 40.f));  // before the first sample
	std::vector<bool> oneSquare(coverage.Squares(), false);
	oneSquare[64 + 2] = true;  // x from 64 to 96, z from 32 to 64
	const std::vector<bool> none(coverage.Squares(), false);
	coverage.Sample(150, oneSquare);
	EXPECT(coverage.InSight(64.f, 32.f) && coverage.InSight(95.9f, 63.9f));
	EXPECT(!coverage.InSight(63.9f, 40.f) && !coverage.InSight(96.f, 40.f) && !coverage.InSight(40.f, 70.f));
	EXPECT(!coverage.InSight(-1.f, 40.f) && !coverage.InSight(40.f, 2048.f));
	// the army's memory forgets at each whole snapshot, a coverage sample, what left
	// sight before it and stands in a square in sight, on ground in sight
	// (ArmyAnswers::Snapshot)
	const auto sample = [&](reason8::EnemyMemory& memory, int frame, const std::vector<bool>& seen,
							bool placeSeen = true) {
		coverage.Sample(frame, seen);
		reason8::ForgetGoneInSight(memory, coverage, [placeSeen](float, float, int, bool) { return placeSeen; });
	};
	const auto standing = [](reason8::EnemyMemory& memory, int unitId, int frame) {
		return std::ranges::any_of(memory.At(frame), [unitId](const auto& enemy) { return enemy.unitId == unitId; });
	};
	// destroyed out of sight: forgotten at the first sample with its square in sight,
	// as the tables forget it, and not one that left sight at that very frame
	reason8::EnemyMemory memory;
	memory.Seen(1, 100, 70.f, 40.f, 9, false);
	memory.Seen(2, 100, 80.f, 50.f, 9, false);
	memory.Present(std::set<int>{1, 2}, 100);
	memory.Present(std::set<int>{2}, 200);
	sample(memory, 300, none);
	EXPECT(standing(memory, 1, 310));  // 2 is still in sight
	memory.Present(std::set<int>{}, 450);
	sample(memory, 450, oneSquare);
	EXPECT(!standing(memory, 1, 460) && standing(memory, 2, 460));
	sample(memory, 600, oneSquare);
	EXPECT(!standing(memory, 2, 610));
	// one that left sight a frame before a sample is looked for at that sample
	reason8::EnemyMemory late;
	late.Seen(4, 100, 70.f, 40.f, 9, false);
	late.Present(std::set<int>{4}, 100);
	late.Present(std::set<int>{}, 749);
	sample(late, 750, oneSquare);
	EXPECT(!standing(late, 4, 760));
	// out of sight in a square not in sight, beside one that is: kept, as the tables
	// keep a structure that still stands
	reason8::EnemyMemory beside;
	beside.Seen(3, 100, 40.f, 70.f, 9, false);
	beside.Present(std::set<int>{3}, 100);
	beside.Present(std::set<int>{}, 200);
	sample(beside, 450, oneSquare);
	EXPECT(standing(beside, 3, 460));
	// in a square in sight, on ground out of sight: kept, as the tables keep one
	// that stands, until the team sees the ground
	reason8::EnemyMemory hidden;
	hidden.Seen(5, 100, 90.f, 40.f, 9, false);
	hidden.Present(std::set<int>{5}, 100);
	hidden.Present(std::set<int>{}, 200);
	sample(hidden, 450, oneSquare, false);
	EXPECT(standing(hidden, 5, 460));
	sample(hidden, 600, oneSquare);
	EXPECT(!standing(hidden, 5, 610));
	// the ground is the type's: the rule is given the type the team saw
	reason8::EnemyMemory typed;
	typed.Seen(6, 100, 90.f, 40.f, 9, false);
	typed.Present(std::set<int>{6}, 100);
	typed.Present(std::set<int>{}, 200);
	coverage.Sample(450, oneSquare);
	reason8::ForgetGoneInSight(typed, coverage, [](float, float, int defId, bool) { return defId != 9; });
	EXPECT(standing(typed, 6, 460));
	reason8::ForgetGoneInSight(typed, coverage, [](float, float, int defId, bool) { return defId == 9; });
	EXPECT(!standing(typed, 6, 460));
	// and whether the team saw it under water, kept with the type when its place is
	// forgotten and it is found again on radar only
	reason8::EnemyMemory wet;
	wet.Seen(7, 100, 90.f, 40.f, 9, false);
	wet.SeenUnderWater(7, true);
	wet.Seen(8, 100, 90.f, 40.f, 9, false);
	wet.Present(std::set<int>{7, 8}, 100);
	wet.Present(std::set<int>{}, 200);
	const auto dry = [](float, float, int, bool underWater) { return !underWater; };
	reason8::ForgetGoneInSight(wet, coverage, dry);
	EXPECT(standing(wet, 7, 460) && !standing(wet, 8, 460));
	reason8::ForgetGoneInSight(wet, coverage, [](float, float, int, bool) { return true; });
	wet.Seen(7, 500, 90.f, 40.f, -1, true);
	wet.Present(std::set<int>{7}, 500);
	wet.Present(std::set<int>{}, 530);
	coverage.Sample(600, oneSquare);
	reason8::ForgetGoneInSight(wet, coverage, dry);
	EXPECT(standing(wet, 7, 610));
	// the id of one that died unseen, given to a structure on land: seen dry, it is dry
	wet.Seen(7, 700, 90.f, 40.f, 9, false);
	wet.SeenUnderWater(7, false);
	wet.Present(std::set<int>{7}, 700);
	wet.Present(std::set<int>{}, 730);
	coverage.Sample(750, oneSquare);
	reason8::ForgetGoneInSight(wet, coverage, dry);
	EXPECT(!standing(wet, 7, 760));
	// and found again on radar only, it is still the dry one the team saw last
	wet.Seen(7, 800, 90.f, 40.f, -1, true);
	wet.Present(std::set<int>{7}, 800);
	wet.Present(std::set<int>{}, 830);
	coverage.Sample(900, oneSquare);
	reason8::ForgetGoneInSight(wet, coverage, dry);
	EXPECT(!standing(wet, 7, 910));
}

void TestSightMap()
{
	reason8::SightMap sight;
	EXPECT(!sight.InSight(4.f, 4.f) && !sight.AllInSight(4.f, 4.f, 0.f));  // before a read
	const std::span<int> cells = sight.Reset(4, 3, 16.f);  // 64 by 48 map units
	std::ranges::fill(cells, 0);
	cells[1 * 4 + 1] = 2;  // x from 16 to 32, z from 16 to 32
	cells[1 * 4 + 2] = 1;
	EXPECT(sight.InSight(16.f, 16.f) && sight.InSight(47.9f, 31.9f));
	EXPECT(!sight.InSight(15.9f, 20.f) && !sight.InSight(20.f, 32.f));
	// the whole ground, not its middle: one cell out of sight under it is enough
	EXPECT(sight.AllInSight(32.f, 24.f, 7.9f));
	EXPECT(!sight.AllInSight(32.f, 24.f, 8.f));
	EXPECT(!sight.AllInSight(20.f, 31.f, 2.f));
	// past the map's edge the edge is read, as the engine reads it
	cells[2 * 4 + 3] = 1;
	EXPECT(sight.InSight(100.f, 100.f) && sight.AllInSight(70.f, 50.f, 4.f));
	// a 3 by 3 block in sight with one cell out under it: on each side, and inside
	reason8::SightMap block;
	const std::span<int> blockCells = block.Reset(5, 5, 16.f);  // 80 by 80 map units
	const auto only = [&](int hiddenColumn, int hiddenRow) {
		std::ranges::fill(blockCells, 0);
		for (int row = 1; row <= 3; ++row) {
			for (int column = 1; column <= 3; ++column) {
				blockCells[row * 5 + column] = column == hiddenColumn && row == hiddenRow ? 0 : 1;
			}
		}
		return block.AllInSight(40.f, 40.f, 20.f);  // cells 1 to 3 both ways
	};
	EXPECT(only(-1, -1));
	EXPECT(!only(1, 2) && !only(3, 2) && !only(2, 1) && !only(2, 3) && !only(2, 2));
	// across the map's edge: the edge cells are read for the part beyond it
	std::ranges::fill(blockCells, 0);
	blockCells[0] = blockCells[1] = blockCells[5] = blockCells[6] = 1;
	EXPECT(block.AllInSight(4.f, 4.f, 20.f) && !block.AllInSight(4.f, 4.f, 29.f));
	// under water: the unit's top below the water at 0, as the engine decides it
	EXPECT(reason8::UnderWater(-30.5f, 30.f) && !reason8::UnderWater(-30.f, 30.f) && !reason8::UnderWater(-29.5f, 30.f));
	EXPECT(!reason8::UnderWater(5.f, 30.f) && reason8::UnderWater(-80.f, 0.f));
	// under water the ground must be in sonar too, unless the game shows it by sight
	reason8::SightMap sonar;
	EXPECT(!reason8::GroundSeen(sight, &sonar, 32.f, 24.f, 7.9f, true));  // no sonar read
	std::ranges::fill(sonar.Reset(4, 3, 16.f), 0);
	EXPECT(reason8::GroundSeen(sight, &sonar, 32.f, 24.f, 7.9f, false));
	EXPECT(!reason8::GroundSeen(sight, &sonar, 32.f, 24.f, 7.9f, true));
	EXPECT(reason8::GroundSeen(sight, nullptr, 32.f, 24.f, 7.9f, true));
	std::ranges::fill(sonar.Reset(4, 3, 16.f), 1);
	EXPECT(reason8::GroundSeen(sight, &sonar, 32.f, 24.f, 7.9f, true));
	EXPECT(!reason8::GroundSeen(sight, &sonar, 32.f, 24.f, 8.f, true));  // sonar alone is not sight
	// the ground of a structure 2 by 6 engine squares, turned either way: 24 map units
	EXPECT(Near(reason8::FootprintHalf(2, 6), 24.) && Near(reason8::FootprintHalf(6, 2), 24.));
}

void TestForgetGoneFromTheSightMap()
{
	// the army's memory as ArmyAnswers::Snapshot drives it: the engine's sight map gives
	// the coverage squares and the ground, on a map wider than deep
	Coverage coverage;
	coverage.Size(2048.f, 1024.f);  // squares of 32: 64 columns, 32 rows
	reason8::SightMap sight;
	const std::span<int> cells = sight.Reset(256, 128, 8.f);
	std::ranges::fill(cells, 0);
	for (int row = 8; row < 16; ++row) {  // z from 64 to 128
		for (int column = 6; column < 9; ++column) {  // x from 48 to 72: a square's middle, not its corner
			cells[row * 256 + column] = 1;
		}
	}
	// sonar on a coarser grid, x from 32 to 64 only: short of the far edge of 1's ground
	reason8::SightMap sonar;
	const std::span<int> sonarCells = sonar.Reset(64, 32, 32.f);
	std::ranges::fill(sonarCells, 0);
	for (int row = 0; row < 32; ++row) {
		sonarCells[row * 64 + 1] = 1;
	}
	const auto forget = [&](reason8::EnemyMemory& memory, int frame) {
		coverage.Sample(frame, reason8::SquaresInSight(sight, coverage));
		reason8::ForgetGoneInSight(memory, coverage, [&](float x, float z, int defId, bool underWater) {
			return reason8::GroundSeen(sight, &sonar, x, z, reason8::FootprintHalf(defId, defId), underWater);  // type 2: 2 by 2
		});
	};
	const auto standing = [](reason8::EnemyMemory& memory, int unitId, int frame) {
		return std::ranges::any_of(memory.At(frame), [unitId](const auto& enemy) { return enemy.unitId == unitId; });
	};
	reason8::EnemyMemory memory;
	memory.Seen(1, 100, 56.f, 96.f, 2, false);   // 8 map units each way, all in sight
	memory.Seen(2, 100, 56.f, 68.f, 2, false);   // its square is in sight, its ground not all
	memory.Seen(3, 100, 96.f, 48.f, 2, false);   // x and z swapped: out of sight
	memory.Present(std::set<int>{1, 2, 3}, 100);
	memory.Present(std::set<int>{}, 200);
	forget(memory, 300);
	EXPECT(!standing(memory, 1, 310));
	EXPECT(standing(memory, 2, 310) && standing(memory, 3, 310));
	// the same place under water: forgotten once sonar covers its whole ground
	reason8::EnemyMemory wet;
	wet.Seen(4, 100, 56.f, 96.f, 2, false);
	wet.SeenUnderWater(4, true);
	wet.Present(std::set<int>{4}, 100);
	wet.Present(std::set<int>{}, 200);
	forget(wet, 300);
	EXPECT(standing(wet, 4, 310));
	for (int row = 0; row < 32; ++row) {
		sonarCells[row * 64 + 2] = 1;
	}
	forget(wet, 450);
	EXPECT(!standing(wet, 4, 460));
	// what was forgotten is handed back, for the input log
	reason8::EnemyMemory logged;
	logged.Seen(5, 100, 56.f, 96.f, 2, false);
	logged.SeenUnderWater(5, true);
	logged.Seen(6, 100, 56.f, 68.f, 2, false);
	logged.Present(std::set<int>{5, 6}, 100);
	logged.Present(std::set<int>{}, 200);
	std::vector<reason8::EnemyMemory::Remembered> forgotten;
	coverage.Sample(600, reason8::SquaresInSight(sight, coverage));
	reason8::ForgetGoneInSight(
		logged,
		coverage,
		[&](float x, float z, int defId, bool underWater) {
			return reason8::GroundSeen(sight, &sonar, x, z, reason8::FootprintHalf(defId, defId), underWater);
		},
		&forgotten);
	EXPECT(forgotten.size() == 1 && forgotten[0].unitId == 5 && forgotten[0].defId == 2 && forgotten[0].underWater
		&& forgotten[0].until == 200 && Near(forgotten[0].x, 56.) && Near(forgotten[0].z, 96.));
	EXPECT(standing(logged, 6, 610) && !standing(logged, 5, 610));
	// the cells the rule reads, by the footprint around the place
	const std::array<int, 4> under = sight.CellsUnder(56.f, 96.f, 8.f);
	EXPECT(under == (std::array<int, 4>{6, 11, 8, 13}) && Near(sight.Cell(), 8.));
}

void TestEnemyStarts()
{
	const Layout layout = Layout::Of(4096.f, 4096.f, 100.f, 100.f);
	Coverage coverage;
	coverage.Size(4096.f, 4096.f);
	EnemyStarts starts;
	starts.Add(500.f, 500.f);    // seen and walked through at once
	starts.Add(3500.f, 500.f);   // walked through first, seen later
	starts.Add(3500.f, 3500.f);  // its commander is there
	std::vector<bool> westHalf(coverage.Squares(), false);
	for (int index = 0; index < coverage.Squares(); ++index) {
		westHalf[static_cast<std::size_t>(index)] = index % 64 < 32;
	}
	const std::vector<bool> all(coverage.Squares(), true);
	using Places = std::vector<std::array<float, 2>>;
	coverage.Sample(150, westHalf);
	starts.Sample(coverage, layout, Places{{600.f, 600.f}, {3400.f, 600.f}}, Places{{3000.f, 3500.f}});
	EXPECT((starts.Uncleared() == Places{{3500.f, 500.f}, {3500.f, 3500.f}}));
	coverage.Sample(300, all);
	starts.Sample(coverage, layout, Places{{3500.f, 3400.f}}, Places{});
	EXPECT((starts.Uncleared() == Places{{3500.f, 3500.f}}));
	coverage.Sample(150 + CLEAR_FRAMES, all);
	starts.Sample(coverage, layout, Places{{3500.f, 3400.f}}, Places{});
	EXPECT((starts.Uncleared() == Places{{3500.f, 3500.f}}));  // the commander was seen CLEAR_FRAMES ago
	coverage.Sample(450 + CLEAR_FRAMES, all);
	starts.Sample(coverage, layout, Places{{3500.f, 3400.f}}, Places{{3500.f, 3500.f}});
	EXPECT((starts.Uncleared() == Places{{3500.f, 3500.f}}));
	coverage.Sample(600 + 2 * CLEAR_FRAMES, all);
	starts.Sample(coverage, layout, Places{{3500.f, 3400.f}}, Places{});
	EXPECT(starts.Uncleared().empty());
}

void TestMoments()
{
	MomentClock clock;
	bool tick = false;
	unsigned kinds = 0;
	EXPECT(!clock.Due(899, tick, kinds));
	EXPECT(clock.Due(900, tick, kinds) && tick && kinds == 0);
	clock.Heard(2, 905, 905);  // in the tick's stretch: joins the tick
	EXPECT(!clock.Due(906, tick, kinds));
	clock.Heard(2, 1060, 1060);
	clock.Heard(5, 1070, 1075);
	EXPECT(clock.Due(1060, tick, kinds) && !tick && kinds == (1u << 2));
	EXPECT(!clock.Due(1075, tick, kinds));  // the stretch had its moment
	clock.Heard(4, 1210, 1212);
	EXPECT(!clock.Due(1211, tick, kinds));
	EXPECT(clock.Due(1212, tick, kinds) && kinds == (1u << 4));
	clock.Heard(-1, 1400, 1400);
	EXPECT(!clock.Due(1400, tick, kinds));
	clock.Heard(0, 1530, 1529);
	EXPECT(!clock.Due(1529, tick, kinds));
	EXPECT(clock.Due(1530, tick, kinds) && kinds == 1u);
	// a big fight that joined a tick, heard again at its threat's earlier first event in
	// the stretch before, makes that stretch's moment once it is known
	clock.Heard(3, 1800, 1800);
	EXPECT(clock.Due(1800, tick, kinds) && tick && kinds == 0);
	clock.Heard(3, 1770, 1805);
	EXPECT(!clock.Due(1804, tick, kinds));
	EXPECT(clock.Due(1805, tick, kinds) && !tick && kinds == (1u << 3));
}

void TestArrivals()
{
	Arrivals arrivals;
	EXPECT(arrivals.Snapshot(0, {{0, 0, 500.f, 0}}).empty());
	EXPECT(arrivals.Snapshot(150, {{0, 0, 500.f, 0}}).empty());
	EXPECT(arrivals.Snapshot(300, {{0, 0, 500.f, 0}}).empty());
	// 400 metal finished long before moves in: gains over 300 and 15%
	const std::vector<Arrivals::Placed> moved = {{0, 0, 100.f, 0}, {1, 0, 400.f, 0}};
	const auto found = arrivals.Snapshot(450, moved);
	EXPECT(found.size() == 1 && found[0].x == 1536.f && found[0].z == 512.f);
	EXPECT(arrivals.Snapshot(600, moved).empty());  // the run goes on
	// units just finished do not arrive
	Arrivals fresh;
	fresh.Snapshot(0, {});
	EXPECT(fresh.Snapshot(450, {{2, 2, 900.f, 400}}).empty());
}

void TestInvalidPredictions()
{
	std::vector<std::uint8_t> onMap(CELLS, 1);
	onMap.back() = 0;
	std::vector<float> predictions(2 * CELLS, -1.f);
	predictions[CELLS - 1] = predictions.back() = -std::numeric_limits<float>::infinity();
	EXPECT(ValidLogShares(predictions, onMap));
	predictions[CELLS] = std::numeric_limits<float>::quiet_NaN();
	EXPECT(!ValidLogShares(predictions, onMap));
	predictions[CELLS] = -std::numeric_limits<float>::infinity();
	EXPECT(!ValidLogShares(predictions, onMap));
	predictions[CELLS] = -1.f;
	predictions.back() = 0.f;
	EXPECT(!ValidLogShares(predictions, onMap));
}

void TestShares()
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	std::vector<float> logShares(CELLS, std::log(1.f / 60.f));
	const auto plain = Shares(logShares.data(), map);
	double sum = 0.;
	for (int cell = 0; cell < CELLS; ++cell) {
		sum += plain[cell];
		EXPECT(layout.OnMap(cell) || plain[cell] == 0.f);
	}
	EXPECT(Near(sum, 1., 1e-5));
}

void TestHeadedShares()
{
	const Layout layout = Layout::Of(12288.f, 12288.f, 1000.f, 1000.f);
	const int home = layout.CellOf(500.f, 500.f), forward = layout.CellOf(5500.f, 500.f);
	std::vector<ArmyUnit> units = {{1, 500.f, 500.f, 100.f, 1}, {2, 600.f, 500.f, 300.f, 1}, {3, 700.f, 500.f, 50.f, 0},
		{4, 700.f, 500.f, 50.f, -1}};
	units[1].destination = std::array<float, 2>{5500.f, 600.f};
	const std::vector<float> shares = HeadedShares(units, 3, layout);
	EXPECT(shares.size() == 3u * CELLS);
	// the assault's metal a quarter at home, where the unit without orders stands, and
	// three quarters where the other is sent; the raider all at home; no artillery
	EXPECT(Near(shares[CELLS + home], 0.25) && Near(shares[CELLS + forward], 0.75));
	EXPECT(Near(shares[home], 1.) && Near(shares[forward], 0.));
	EXPECT(std::ranges::all_of(std::span(shares).subspan(2 * CELLS, CELLS), [](float share) { return share == 0.f; }));
	// a class past the ones the network places counts nowhere
	EXPECT(Near(std::accumulate(shares.begin(), shares.end(), 0.), 2.));
}

void TestPlaces()
{
	std::array<float, CELLS> shares{};
	shares[0] = 0.5f;
	shares[1] = 0.3f;
	shares[2] = 0.2f;
	Places none{};
	// 0.5, 0.3, 0.2 of three units: one each to the largest remainders, none off the map
	Places places = PlacesOf(shares, 3, none);
	EXPECT(places[0] == 1 && places[1] == 1 && places[2] == 1);
	places = PlacesOf(shares, 10, none);
	EXPECT(places[0] == 5 && places[1] == 3 && places[2] == 2);
	// equal remainders: the cell that held the units before keeps them
	shares = {};
	shares[4] = 0.5f;
	shares[7] = 0.5f;
	Places before{};
	before[7] = 1;
	places = PlacesOf(shares, 1, before);
	EXPECT(places[7] == 1 && places[4] == 0);
	EXPECT(PlacesOf(std::array<float, CELLS>{}, 2, none) == none);
	// 1.35, 1.05 and 0.6 of three units: the leftover goes to the largest remainder,
	// unless two units are headed for the first cell, which holds one rounded down
	shares = {};
	shares[0] = 0.45f;
	shares[1] = 0.35f;
	shares[2] = 0.2f;
	places = PlacesOf(shares, 3, none);
	EXPECT(places[0] == 1 && places[1] == 1 && places[2] == 1);
	Places headed{};
	headed[0] = 2;
	places = PlacesOf(shares, 3, none, headed);
	EXPECT(places[0] == 2 && places[1] == 1 && places[2] == 0);
	// as many headed there as it holds rounded down: the rounding is the plain one
	headed[0] = 1;
	EXPECT(PlacesOf(shares, 3, none, headed) == PlacesOf(shares, 3, none));
	// a cell with no remainder is not raised for the units headed there: 1, 0.5
	// and 0.5 of two units leave the leftover to the next cell
	headed = {};
	headed[0] = 2;
	shares = {};
	shares[0] = 0.5f;
	shares[1] = 0.25f;
	shares[2] = 0.25f;
	places = PlacesOf(shares, 2, none, headed);
	EXPECT(places[0] == 1 && places[1] == 1 && places[2] == 0);
	// a cell raised for its headed units gets no second leftover: 0.8, 0.7 and 0.5
	headed = {};
	headed[0] = 1;
	shares = {};
	shares[0] = 0.4f;
	shares[1] = 0.35f;
	shares[2] = 0.25f;
	places = PlacesOf(shares, 2, none, headed);
	EXPECT(places[0] == 1 && places[1] == 1 && places[2] == 0);
	// 30, 7 and 7 of 22 units: the first cell holds exactly 15, though the division
	// gives a hair under it, so the units headed for the others do not take one
	headed = {};
	headed[1] = 4;
	headed[2] = 4;
	shares = {};
	shares[0] = 30.f;
	shares[1] = 7.f;
	shares[2] = 7.f;
	places = PlacesOf(shares, 22, none, headed);
	EXPECT(places[0] == 15 && places[1] == 4 && places[2] == 3);
}

void TestMatch()
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	// two units, one in cell 0 and one in cell 2, places in cells 0 and 2: each stays
	const std::vector<ArmyUnit> units = {{1, 500.f, 500.f, 100.f, 1}, {2, 2500.f, 500.f, 100.f, 1}};
	Places places{};
	places[0] = 1;
	places[2] = 1;
	std::vector<const ArmyUnit*> members = {&units[0], &units[1]};
	EXPECT((Match(members, places, {}, layout) == std::vector<int>{0, 2}));
	// least total travel, not the nearest unit first: the far place takes the unit that
	// loses least by going there
	const std::vector<ArmyUnit> line = {{1, 500.f, 500.f, 100.f, 1}, {2, 1500.f, 500.f, 100.f, 1}};
	members = {&line[0], &line[1]};
	places = {};
	places[1] = 1;
	places[3] = 1;
	EXPECT((Match(members, places, {}, layout) == std::vector<int>{1, 3}));
	// two units in one cell as far from the next one, and one place in each: the one
	// placed there before stays
	const std::vector<ArmyUnit> pair = {{1, 500.f, 500.f, 100.f, 1}, {2, 500.f, 600.f, 100.f, 1}};
	members = {&pair[0], &pair[1]};
	places = {};
	places[0] = 1;
	places[1] = 1;
	EXPECT((Match(members, places, {{2, 0}}, layout)[1] == 0));
	EXPECT((Match(members, places, {{1, 0}}, layout)[0] == 0));
	EXPECT(Match(members, Places{}, {}, layout).empty());  // places for none of them
	EXPECT(Near(TravelInto(layout, 0, 500.f, 500.f), 0.) && Near(TravelInto(layout, 2, 1000.f, 500.f), 1048.));

	// each class to its own map
	std::array<std::array<float, CELLS>, CLASSES> shares{};
	shares[1][0] = 1.f;  // assault at home
	shares[2][5 * SIDE] = 1.f;  // artillery forward
	const std::vector<ArmyUnit> army = {{1, 500.f, 500.f, 100.f, 1}, {2, 600.f, 500.f, 300.f, 2}, {3, 700.f, 500.f, 20.f, -1}};
	const std::unordered_map<int, int> assigned = Assign(army, shares, {}, layout);
	EXPECT(assigned.size() == 2 && assigned.at(1) == 0 && assigned.at(2) == 5 * SIDE);

	// two of three assault units headed for the place the answer holds 1.35 of them
	// at keep it through the rounding; without orders one of them goes to the third
	const int first = layout.CellOf(1500.f, 500.f), second = layout.CellOf(2500.f, 500.f),
			  third = layout.CellOf(3500.f, 500.f);
	std::array<std::array<float, CELLS>, CLASSES> spread{};
	spread[1][static_cast<std::size_t>(first)] = 0.45f;
	spread[1][static_cast<std::size_t>(second)] = 0.35f;
	spread[1][static_cast<std::size_t>(third)] = 0.2f;
	std::vector<ArmyUnit> marching = {
		{1, 500.f, 500.f, 100.f, 1}, {2, 500.f, 600.f, 100.f, 1}, {3, 2500.f, 700.f, 100.f, 1}};
	const std::unordered_map<int, int> standing = Assign(marching, spread, {}, layout);
	EXPECT(std::ranges::count(standing | std::views::values, third) == 1);
	marching[0].destination = std::array<float, 2>{1500.f, 500.f};
	marching[1].destination = std::array<float, 2>{1500.f, 600.f};
	const std::unordered_map<int, int> headedFor = Assign(marching, spread, {}, layout);
	EXPECT(headedFor.at(1) == first && headedFor.at(2) == first && headedFor.at(3) == second);

	std::array<std::array<float, CELLS>, PLACED_CLASS_NAMES.size()> withScouts{};
	withScouts[CLASSES][4 * SIDE] = 1.f;
	const std::vector<ArmyUnit> scouts = {{3, 700.f, 500.f, 20.f, CLASSES}};
	EXPECT(Assign(scouts, shares, {}, layout).empty());
	EXPECT(Assign(scouts, withScouts, {}, layout).at(3) == 4 * SIDE);

	// the time a large army of one class takes, spread over the map or all in one cell
	for (const bool bunched : {false, true}) {
		for (const int size : {300, 1000}) {
			std::vector<ArmyUnit> large;
			for (int id = 0; id < size; ++id) {
				const float x = bunched ? 100.f + 0.5f * id : 100.f + 6000.f * (id % 61) / 61.f;
				const float z = bunched ? 300.f : 300.f + 9000.f * (id % 37) / 37.f;
				large.push_back({id, x, z, 100.f, 1});
			}
			shares = {};
			for (int cell = 0; cell < 10 * SIDE; ++cell) {
				shares[1][static_cast<std::size_t>(cell)] = cell % SIDE < 6 ? 1.f / 60.f : 0.f;
			}
			const auto started = std::chrono::steady_clock::now();
			EXPECT(Assign(large, shares, {}, layout).size() == large.size());
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
			std::printf("test_army_general: %d units of one class %s matched in %.1f ms\n", size,
				bunched ? "in one cell" : "spread out", ms);
		}
	}
}

double TotalTravel(const std::vector<const ArmyUnit*>& units, const std::vector<int>& cells, const Layout& layout)
{
	double total = 0.;
	for (std::size_t index = 0; index < units.size(); ++index) {
		total += TravelInto(layout, cells[index], units[index]->x, units[index]->z);
	}
	return total;
}

/* The matching against every way to fill the places, on small random armies. */
void TestMatchIsLeast()
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	std::mt19937 stream(7);
	std::uniform_real_distribution<float> along(0.f, 6000.f);
	for (int round = 0; round < 500; ++round) {
		const int count = 1 + static_cast<int>(stream() % 6);
		std::vector<ArmyUnit> units;
		for (int id = 0; id < count; ++id) {
			units.push_back({id, along(stream), along(stream), 100.f, 1});
		}
		std::vector<const ArmyUnit*> members;
		for (const ArmyUnit& unit : units) {
			members.push_back(&unit);
		}
		Places places{};
		std::vector<int> slots;
		for (int unit = 0; unit < count; ++unit) {
			const int cell = static_cast<int>(stream() % 4) * 7 + static_cast<int>(stream() % 3);
			++places[static_cast<std::size_t>(cell)];
			slots.push_back(cell);
		}
		const std::vector<int> matched = Match(members, places, {}, layout);
		Places filled{};
		for (int cell : matched) {
			++filled[static_cast<std::size_t>(cell)];
		}
		EXPECT(filled == places);
		std::ranges::sort(slots);
		double least = std::numeric_limits<double>::infinity();
		do {
			least = std::min(least, TotalTravel(members, slots, layout));
		} while (std::next_permutation(slots.begin(), slots.end()));
		EXPECT(TotalTravel(members, matched, layout) <= least + 1e-3);
	}
}

/* Whatever the map, a class's places add up to its units, all on the map. */
void TestPlacesAddUp()
{
	std::mt19937 stream(11);
	std::uniform_real_distribution<float> logit(-8.f, 8.f);
	for (int round = 0; round < 500; ++round) {
		std::array<float, CELLS> shares{};
		double sum = 0.;
		for (int cell = 0; cell < CELLS; ++cell) {
			const bool onMap = cell % SIDE < 6;
			shares[static_cast<std::size_t>(cell)] = onMap ? std::exp(logit(stream)) : 0.f;
			sum += shares[static_cast<std::size_t>(cell)];
		}
		for (float& share : shares) {
			share = static_cast<float>(share / sum);
		}
		const int count = 1 + static_cast<int>(stream() % 700);
		const Places places = PlacesOf(shares, count, Places{});
		int given = 0;
		for (int cell = 0; cell < CELLS; ++cell) {
			given += places[static_cast<std::size_t>(cell)];
			EXPECT(places[static_cast<std::size_t>(cell)] == 0 || shares[static_cast<std::size_t>(cell)] > 0.f);
		}
		EXPECT(given == count);
	}
}

void TestPlacing()
{
	const SentTo here{3, 3};
	const SentTo elsewhere{5, 5};
	const SentTo shortOfIt{3, 4};  // the centre of cell 3 out of reach, the nearest point in cell 4
	EXPECT(PlacingOf(3, 3, true, nullptr) == Placing::KEPT);
	EXPECT(PlacingOf(3, 3, false, &here) == Placing::KEPT);
	// crossing its new cell on the way to its old one: sent back
	EXPECT(PlacingOf(3, 3, false, &elsewhere) == Placing::ORDER);
	EXPECT(PlacingOf(3, 3, false, nullptr) == Placing::ORDER);
	EXPECT(PlacingOf(3, 2, false, &here) == Placing::ON_THE_WAY);
	// stopped short of the cell, by a fight say: sent again
	EXPECT(PlacingOf(3, 2, true, &here) == Placing::ORDER);
	// stopped as near as it can get: left there
	EXPECT(PlacingOf(3, 4, true, &shortOfIt) == Placing::KEPT);
	EXPECT(PlacingOf(3, 2, true, &elsewhere) == Placing::ORDER);
}

/* A share network's units keep today's placing: no destination, so a unit
 * crossing its new cell on the way elsewhere is sent back and the matching
 * measures from where the units stand, whatever their queues say. */
void TestShareNetworkPlacing()
{
	const SentTo elsewhere{5, 5};
	EXPECT(PlacingOf(3, 3, false, &elsewhere) == Placing::ORDER);
	EXPECT(PlacingOf(3, 3, false, &elsewhere, std::nullopt) == Placing::ORDER);
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const std::vector<ArmyUnit> units = {{1, 500.f, 500.f, 100.f, 1}, {2, 2500.f, 500.f, 100.f, 1}};
	Places places{};
	places[0] = 1;
	places[2] = 1;
	EXPECT((Match({&units[0], &units[1]}, places, {}, layout) == std::vector<int>{0, 2}));
}

/* An orders network's units are placed where their orders send them, as its
 * answers count them: a unit marching to cell 2 keeps its order when cell 2 is
 * its place, even while it crosses cell 0, and the place in cell 0 goes to the
 * unit standing there. */
void TestOrdersNetworkPlacing()
{
	const SentTo toTwo{2, 2}, toThree{3, 3}, elsewhere{5, 5}, reachingTwo{5, 2};
	// headed for its cell by the order sent there, or by its factory's: on its way
	EXPECT(PlacingOf(2, 0, false, &toTwo, 2) == Placing::ON_THE_WAY);
	EXPECT(PlacingOf(2, 0, false, nullptr, 2) == Placing::ON_THE_WAY);
	// headed for the reachable place of the order sent elsewhere: on its way
	EXPECT(PlacingOf(2, 0, false, &reachingTwo, 2) == Placing::ON_THE_WAY);
	// held in its cell: kept, idle or not
	EXPECT(PlacingOf(3, 3, false, &toThree, 3) == Placing::KEPT);
	EXPECT(PlacingOf(3, 3, true, nullptr, 3) == Placing::KEPT);
	// headed elsewhere and placed in the cell it crosses: sent there
	EXPECT(PlacingOf(3, 3, false, &elsewhere, 2) == Placing::ORDER);
	// its queue still heads for the cell, but the last order sent, perhaps still
	// held, goes elsewhere: sent again
	EXPECT(PlacingOf(2, 0, false, &elsewhere, 2) == Placing::ORDER);
	EXPECT(PlacingOf(3, 3, false, &elsewhere, 3) == Placing::ORDER);

	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	// both stand in cell 0; the first marches to cell 2, the second, nearer it, stands
	std::vector<ArmyUnit> units = {{1, 500.f, 500.f, 100.f, 1}, {2, 600.f, 500.f, 100.f, 1}};
	units[0].destination = std::array<float, 2>{2500.f, 500.f};
	units[1].destination = std::array<float, 2>{600.f, 500.f};
	Places places{};
	places[0] = 1;
	places[2] = 1;
	EXPECT((Match({&units[0], &units[1]}, places, {}, layout) == std::vector<int>{2, 0}));
	// measured from where they stand, the standing one is sent and the march stopped
	units[0].destination = std::nullopt;
	units[1].destination = std::nullopt;
	EXPECT((Match({&units[0], &units[1]}, places, {}, layout) == std::vector<int>{0, 2}));
}

/* tests/models/army_destinations.json: where each example unit is headed, as
 * the answers' queries give it too
 * (tests/models/test_army_general_knowledge.py). */
void TestDestinationExamples(const std::string& path)
{
	Json::Value document;
	if (!ReadJson(path, document)) {
		return;
	}
	EXPECT(Near(document["arrived_distance"].asDouble(), ARRIVED_DISTANCE));
	EXPECT(document["examples"].size() > 0);
	for (const Json::Value& example : document["examples"]) {
		std::vector<QueuedOrder> queue;
		for (const Json::Value& order : example["queue"]) {
			const Json::Value& params = order["params"];
			QueuedOrder queued;
			queued.command = order["command"].asInt();
			queued.params = std::min(static_cast<int>(params.size()), 3);
			queued.x = params.size() >= 3 ? params[0].asFloat() : 0.f;
			queued.z = params.size() >= 3 ? params[2].asFloat() : 0.f;
			queue.push_back(queued);
		}
		const float x = example["position"][0].asFloat(), z = example["position"][1].asFloat();
		const std::array<float, 2> destination = Destination(x, z, LastPlace(queue));
		const bool same = Near(destination[0], example["destination"][0].asDouble())
			&& Near(destination[1], example["destination"][1].asDouble());
		Expect(same, "destination of: " + example["name"].asString(), __LINE__);
	}
}

/* tests/models/army_threat_steps.json: the step at which the player sizes each
 * example threat and the step its big fight is dated by, as the training's queries
 * date it. The controller moves a threat as it reads the news, before the step's
 * sizing on the same frame, and dates a sized one by its first event's step. */
void TestThreatStepExamples(const std::string& path)
{
	Json::Value document;
	if (!ReadJson(path, document)) {
		return;
	}
	EXPECT(document["step_frames"].asInt() == STEP_FRAMES);
	EXPECT(document["examples"].size() > 0);
	for (const Json::Value& example : document["examples"]) {
		const Json::Value& opened = example["opened"];
		const Json::Value& moved = example["moved"];
		StepSizes sizes;
		int measured = -1, dated = -1;
		for (int frame = 0; frame <= 3 * opened["known"].asInt(); ++frame) {
			if (frame == opened["known"].asInt()) {
				sizes.Opened({.news = 7, .frame = opened["frame"].asInt()});
			}
			if (!moved.isNull() && frame == moved["known"].asInt()) {
				const bool waits = sizes.Moved(7, moved["frame"].asInt(), 0.f, 0.f);
				dated = waits ? dated : StepAt(moved["frame"].asInt());
			}
			for (const StepSizes::Due& threat : sizes.Take(frame)) {
				measured = frame;
				dated = StepAt(threat.frame);
			}
		}
		const bool same = measured == example["measured"].asInt() && dated == example["dated"].asInt();
		Expect(same, "threat step of: " + example["name"].asString(), __LINE__);
	}
}

/* The orders network's steps: when the player decides, whether it reorders, which
 * main target it draws and when that target changes. */
void TestOrdersSteps()
{
	StepClock clock;
	unsigned kinds = 0;
	EXPECT(!clock.Due(0, kinds) && !clock.Due(140, kinds) && clock.Due(STEP_FRAMES, kinds) && kinds == 0);
	clock.Heard(0, 160, 160);              // in the step that ends at 300
	clock.Heard(1, 300, 300);              // on the step's own frame: that step
	clock.Heard(2, 100, 400);              // heard late: the step it is known by
	EXPECT(!clock.Due(301, kinds));
	EXPECT(clock.Due(300, kinds) && kinds == 0b011u);
	EXPECT(clock.Due(450, kinds) && kinds == 0b100u);
	EXPECT(clock.Due(600, kinds) && kinds == 0);
	StepClock first;
	first.Heard(0, 0, 0);  // on frame 0: before the first step, as the training has it
	first.Heard(1, 1, 1);
	EXPECT(first.Due(STEP_FRAMES, kinds) && kinds == 0b10u);

	const float off = -std::numeric_limits<float>::infinity();
	std::array<float, CELLS> plan;
	plan.fill(off);
	plan[3 * SIDE + 3] = std::log(0.25f);
	plan[3 * SIDE + 5] = std::log(0.75f);
	EXPECT(DrawnCell(plan, 0.2) == 3 * SIDE + 3);
	EXPECT(DrawnCell(plan, 0.3) == 3 * SIDE + 5);
	EXPECT(DrawnCell(plan, 0.9999999999) == 3 * SIDE + 5);
	std::array<float, CELLS> nowhere;
	nowhere.fill(off);
	EXPECT(DrawnCell(nowhere, 0.5) == -1);
	EXPECT(UnitInterval(0) == 0. && UnitInterval(~std::uint64_t{0}) < 1.);

	const float reorders = 1.f, holds = -1.f;
	// no reorder: no target is drawn and the current one stays
	OrdersStep step = ChooseStep(holds, plan, 3 * SIDE + 4, 0.9);
	EXPECT(!step.reorder && step.mainTarget == 3 * SIDE + 4 && !step.targetChange);
	EXPECT(Near(step.reorderChance, 1. / (1. + std::exp(1.)), 1e-6));
	// even odds hold; a chance just over them reorders, though it logs as one half
	EXPECT(!ChooseStep(0.f, plan, -1, 0.9).reorder);
	step = ChooseStep(1e-8f, plan, -1, 0.9);
	EXPECT(step.reorder && step.reorderChance == 0.5f);
	EXPECT(!ChooseStep(-1e-8f, plan, -1, 0.9).reorder);
	// the first main target is a change
	step = ChooseStep(reorders, plan, -1, 0.9);
	EXPECT(step.reorder && step.mainTarget == 3 * SIDE + 5 && step.targetChange);
	// 1,024 and 1,448 map units from the current target: the same target, which moves
	EXPECT(Near(CellDistance(3 * SIDE + 5, 3 * SIDE + 4), 1024.) && Near(CellDistance(3 * SIDE + 5, 4 * SIDE + 4), 1448.15, 0.01));
	step = ChooseStep(reorders, plan, 3 * SIDE + 4, 0.9);
	EXPECT(step.mainTarget == 3 * SIDE + 5 && !step.targetChange);
	step = ChooseStep(reorders, plan, 4 * SIDE + 4, 0.9);
	EXPECT(step.mainTarget == 3 * SIDE + 5 && !step.targetChange);
	// 2,048: a change
	step = ChooseStep(reorders, plan, 3 * SIDE + 3, 0.9);
	EXPECT(step.mainTarget == 3 * SIDE + 5 && step.targetChange);
	// a reorder with a plan of no cell gives no orders
	step = ChooseStep(reorders, nowhere, 7, 0.5);
	EXPECT(!step.reorder && step.mainTarget == 7);
}

void TestGuards()
{
	const Layout empty{};
	EXPECT(empty.Column(100.f) == 0 && empty.Row(100.f) == 0);
	const Layout layout = Layout::Of(8192.f, 8192.f, 100.f, 100.f);
	const float nan = std::numeric_limits<float>::quiet_NaN();
	const float inf = std::numeric_limits<float>::infinity();
	EXPECT(layout.Column(nan) == 0 && layout.Row(inf) == 0);
	EXPECT(!layout.OnMap(-1) && layout.OnMap(0));

	// AcrossFront must reject non-finite coordinates and scale beyond small team counts.
	std::vector<Start> badStarts{{0, 0, nan, 100.f}, {1, 1, 100.f, 100.f}};
	EXPECT(AcrossFront("All That Glitters v2.2", badStarts, 8192.f, 8192.f).empty());
	std::vector<Start> bigStarts;
	for (int team = 0; team < 12; ++team) {
		bigStarts.push_back({team, 0, 500.f + team * 400.f, 1000.f});
		bigStarts.push_back({12 + team, 1, 500.f + team * 400.f, 7192.f});
	}
	const std::map<int, int> paired = AcrossFront("All That Glitters v2.2", bigStarts, 8192.f, 8192.f);
	EXPECT(paired.size() == 24);
	for (int team = 0; team < 12; ++team) {
		EXPECT(paired.at(team) == 12 + team && paired.at(12 + team) == team);
	}

	// MapInputs with own not in starts (empty friends) must not write NaN to FRONT.
	const Start own{0, 0, 100.f, 100.f};
	const StaticPlanes mapPlanes = MapInputs(layout, {{1, 1, 7000.f, 7000.f}}, &own, 1, {});
	for (float value : mapPlanes) {
		EXPECT(std::isfinite(value));
	}

	// Out-of-range armyClass / happening.kind / moment kind must be ignored safely.
	View view;
	view.frame = TICK_FRAMES;
	view.timeFrame = TICK_FRAMES;
	Friendly badFriend;
	badFriend.own = true;
	badFriend.army = true;
	badFriend.armyClass = CLASSES + 3;
	badFriend.metal = 100.f;
	view.friends.push_back(badFriend);
	Enemy badEnemy;
	badEnemy.inSight = true;
	badEnemy.armyClass = CLASSES + 2;
	badEnemy.metal = 100.f;
	view.enemies.push_back(badEnemy);
	view.happenings.push_back({TICK_FRAMES, EVENT_KINDS + 4, 100.f, 100.f});
	view.happenings.push_back({TICK_FRAMES, -1, 100.f, 100.f});
	const Grid grid = Inputs(view, layout, mapPlanes);
	EXPECT(grid.size() == static_cast<std::size_t>(CHANNELS) * CELLS);

	MomentClock clock;
	clock.Heard(static_cast<int>(MOMENT_KIND_NAMES.size()), TICK_FRAMES + 1, TICK_FRAMES + 1);
	clock.Heard(32, TICK_FRAMES + 1, TICK_FRAMES + 1);
	bool tick = false;
	unsigned kinds = 0;
	EXPECT(!clock.Due(TICK_FRAMES + 1, tick, kinds));

	// Unnormalized shares must still sum to count in PlacesOf.
	std::array<float, CELLS> unnormalized{};
	unnormalized[0] = 2.f;
	unnormalized[1] = 2.f;
	const Places places = PlacesOf(unnormalized, 5, {});
	EXPECT(places[0] + places[1] == 5);
}

}  // namespace

void TestMoveThreat()
{
	// the threat of news 5 and its big fight, an ally's of news 7 and its big fight, a
	// ping without news
	std::vector<Happening> happenings{
		{900, THREAT, 100.f, 200.f, 5},
		{900, BIG, 100.f, 200.f, 5},
		{910, ALLY_THREAT, 300.f, 300.f, 7},
		{910, BIG, 300.f, 300.f, 7},
		{920, PING, 400.f, 400.f},
	};
	const auto same = [](const Happening& happening, int frame, int kind, float x, float z, long news) {
		return happening.frame == frame && happening.kind == kind && happening.x == x && happening.z == z
			&& happening.news == news;
	};
	// the threat and its big fight move together, the others stay
	EXPECT(MoveThreat(happenings, 5, 870, 90.f, 180.f));
	EXPECT(happenings.size() == 5);
	EXPECT(same(happenings[0], 870, THREAT, 90.f, 180.f, 5));
	EXPECT(same(happenings[1], 870, BIG, 90.f, 180.f, 5));
	EXPECT(same(happenings[2], 910, ALLY_THREAT, 300.f, 300.f, 7));
	EXPECT(same(happenings[3], 910, BIG, 300.f, 300.f, 7));
	EXPECT(same(happenings[4], 920, PING, 400.f, 400.f, -1));
	// moved again, earlier still
	EXPECT(MoveThreat(happenings, 5, 860, 80.f, 170.f) && happenings.size() == 5);
	EXPECT(same(happenings[0], 860, THREAT, 80.f, 170.f, 5));
	EXPECT(same(happenings[1], 860, BIG, 80.f, 170.f, 5));
	// an ally's threat moves as the player's does
	EXPECT(MoveThreat(happenings, 7, 880, 290.f, 310.f) && happenings.size() == 5);
	EXPECT(same(happenings[2], 880, ALLY_THREAT, 290.f, 310.f, 7));
	EXPECT(same(happenings[3], 880, BIG, 290.f, 310.f, 7));
	// news of a threat already forgotten moves nothing
	EXPECT(!MoveThreat(happenings, 6, 800, 0.f, 0.f) && happenings.size() == 5);
	EXPECT(same(happenings[0], 860, THREAT, 80.f, 170.f, 5));
	// a big fight left without its threat is not the threat
	std::vector<Happening> bigOnly{{900, BIG, 100.f, 200.f, 5}};
	EXPECT(!MoveThreat(bigOnly, 5, 870, 90.f, 180.f));
}

int main(int argc, char** argv)
{
	TestHalf();
	TestLayout();
	TestMirroredStart();
	TestStarts();
	TestStartSpots();
	TestInputs();
	TestKnowledge();
	TestMapWeaponReach();
	TestGround();
	TestChannelIndex();
	TestCoverage();
	TestStructuresGoneBySquare();
	TestSightMap();
	TestForgetGoneFromTheSightMap();
	TestEnemyStarts();
	TestMoments();
	TestArrivals();
	TestInvalidPredictions();
	TestShares();
	TestHeadedShares();
	TestPlaces();
	TestMatch();
	TestMatchIsLeast();
	TestPlacesAddUp();
	TestPlacing();
	TestShareNetworkPlacing();
	TestOrdersNetworkPlacing();
	TestOrdersSteps();
	TestGuards();
	TestMoveThreat();
	for (int index = 1; index < argc; ++index) {
		const std::string argument = argv[index];
		if (argument.ends_with("army_threat_steps.json")) {
			TestThreatStepExamples(argument);
		} else if (argument.ends_with(".json")) {
			TestDestinationExamples(argument);
		} else {
			TestFolder(argument);
		}
	}
	if (failures > 0) {
		std::fprintf(stderr, "test_army_general: %d failures\n", failures);
		return 1;
	}
	std::printf("test_army_general: ok\n");
	return 0;
}
