/* Tests of the army's general (tools/export_army_general.py,
 * docs/reference/army-general-model.md): its network against the test vectors
 * through ONNX Runtime (OnnxModel.h), and its inputs, moments, tilt and
 * dispatcher (GeneralInputs.h). ai/native/test.sh compiles and runs it on
 * tests/models/army_general, a small random network; give it the folder of a
 * real export to check that one too:
 *
 *   ./test_army_general tests/models/army_general <data dir>/models/army_general_v1
 *
 * ONNX Runtime must give PyTorch's log-shares within the manifest's
 * tolerance, relative to values above one. It reports what one decision of
 * the network takes.
 *
 * GPL-2.0-or-later. */

#include "GeneralInputs.h"
#include "OnnxModel.h"
#include "Sha256.h"

#include "json/json.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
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
	EXPECT(manifest["format"].asString() == "reason8.army-general/1");
	EXPECT(SameNames(manifest["channels"]["cells"], CELL_CHANNEL_NAMES));
	EXPECT(SameNames(manifest["channels"]["static"], STATIC_NAMES));
	EXPECT(SameNames(manifest["channels"]["global"], GLOBAL_NAMES));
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
		std::vector<std::uint8_t> onMap;
		for (const Json::Value& value : item["on_map"]["values"]) {
			onMap.push_back(static_cast<std::uint8_t>(value.asInt()));
		}
		std::vector<std::vector<float>> outputs;
		const auto started = std::chrono::steady_clock::now();
		const bool ran = network.Run({OnnxModel::Tensor("inputs", inputs, {batch, CHANNELS, SIDE, SIDE}),
										 OnnxModel::Bools("on_map", onMap, {batch, CELLS})},
			{"log_shares"}, outputs, error);
		slowest = std::max(slowest, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
		if (!ran || outputs[0].size() != expected.size()) {
			Fail("the general did not run: " + error);
			continue;
		}
		for (std::size_t index = 0; index < expected.size(); ++index) {
			if (std::isnan(expected[index])) {
				EXPECT(std::isinf(outputs[0][index]) && outputs[0][index] < 0.f);  // off the map
				continue;
			}
			const double difference = std::fabs(outputs[0][index] - expected[index]) / std::max(1., std::fabs(double(expected[index])));
			worst = std::max(worst, difference);
		}
	}
	if (!(worst <= tolerance)) {
		Fail(folder + ": ONNX Runtime differs from PyTorch by " + std::to_string(worst));
	}
	std::printf("test_army_general: %s: largest difference %.2g, slowest run %.2f ms\n", folder.c_str(), worst, slowest);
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
	view.friends.push_back({500.f, 500.f, true, 100.f, true});
	view.friends.push_back({1500.f, 500.f, true, 200.f, true});
	view.friends.push_back({1500.f, 500.f, false, 50.f, false, true});
	Friendly extractor;
	extractor.x = 300.f;
	extractor.z = 300.f;
	extractor.own = true;
	extractor.metal = 50.f;
	extractor.extractor = true;
	extractor.structure = true;
	view.friends.push_back(extractor);
	view.enemies.push_back({5000.f, 9000.f, true, 1, 120.f, true, true});
	view.enemies.push_back({5000.f, 9000.f, true, 2, 80.f, true, true});
	view.enemies.push_back({5000.f, 9000.f, false});
	view.hurt.push_back({2900, 500.f, 500.f, true, 100.f});
	view.hurt.push_back({2900, 500.f, 500.f, false, 0.f});
	view.hurt.push_back({1000, 500.f, 500.f, false, 0.f});  // too old to count
	view.happenings.push_back({3000 - EVENT_HALF_LIFE_FRAMES, THREAT, 500.f, 500.f});
	view.happenings.push_back({3000 - EVENT_FRAMES, PING, 500.f, 500.f});  // too old
	const Grid grid = Inputs(view, layout, map);
	const auto at = [&grid](int channel, int cell) { return grid[static_cast<std::size_t>(channel) * CELLS + cell]; };
	EXPECT(at(OWN_ARMY, 0) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(OWN_ARMY, 1) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(OWN_SHARE, 1) == RoundToHalf(200.f / 300.f));
	EXPECT(at(ALLY_ARMY, 1) == RoundToHalf(std::log1p(0.5f)));
	EXPECT(at(OWN_EXTRACTORS, 0) == RoundToHalf(std::log1p(1.f)) && at(OWN_STRUCTURES, 0) == 0.f);
	const int enemyCell = layout.CellOf(5000.f, 9000.f);
	EXPECT(at(ENEMY_ARMY, enemyCell) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(ENEMY_PLAYERS, enemyCell) == RoundToHalf(std::log1p(2.f)));
	EXPECT(at(ENEMY_RADAR, enemyCell) == RoundToHalf(std::log1p(1.f)));
	EXPECT(at(LOST_METAL, 0) == RoundToHalf(std::log1p(1.f)) && at(DAMAGED, 0) == RoundToHalf(std::log1p(1.f)));
	const int events = FIRST_EVENT_CHANNEL;
	EXPECT(at(events + THREAT, 0) == 0.5f && at(events + PING, 0) == 0.f);
	const int globals = CELL_CHANNELS + STATIC_CHANNELS;
	EXPECT(at(globals + 0, 77) == RoundToHalf(3000.f / 36000.f));
	EXPECT(at(globals + 1, 0) == RoundToHalf(std::log1p(0.3f)));
	EXPECT(at(globals + 4, 0) == 0.f && at(globals + 7, 0) == 1.f && at(globals + 5, 0) == 0.f);
	EXPECT(at(CELL_CHANNELS + OWN_START, 0) == 1.f);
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

void TestTilt()
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	std::vector<float> logShares(CELLS, std::log(1.f / 60.f));
	const auto plain = Shares(logShares.data(), map, 0.);
	const auto tilted = Shares(logShares.data(), map, 3.);
	double forwardPlain = 0., forwardTilted = 0., sum = 0.;
	for (int cell = 0; cell < CELLS; ++cell) {
		forwardPlain += plain[cell] * map[FRONT * CELLS + cell];
		forwardTilted += tilted[cell] * map[FRONT * CELLS + cell];
		sum += tilted[cell];
		EXPECT(layout.OnMap(cell) || tilted[cell] == 0.f);
	}
	EXPECT(Near(sum, 1., 1e-5) && forwardTilted > forwardPlain + 0.1);
	Tilt none, fixed, explore, again, four;
	EXPECT(none.Parse(nullptr) && fixed.Parse("2.5") && explore.Parse("explore") && again.Parse("explore"));
	EXPECT(!Tilt().Parse("forward") && !Tilt().ParseLevels("0,,3") && !Tilt().ParseLevels("0,x"));
	EXPECT(explore.ParseLevels(nullptr) && explore.Levels() == std::vector<double>({0., 3.}));
	EXPECT(again.ParseLevels("0,3") && four.Parse("explore") && four.ParseLevels("0,1,2,3"));
	explore.Seed(42);
	again.Seed(42);
	four.Seed(42);
	double probability = 0.;
	int block = 0;
	EXPECT(none.Beta(9000, probability, block) == 0. && probability == 1. && block == -1);
	EXPECT(fixed.Beta(9000, probability, block) == 2.5);
	EXPECT(explore.Beta(2000, probability, block) == 0. && block == -1 && probability == 1.);
	std::set<double> seen, seenOfFour;
	for (int frame = Tilt::EXPLORE_FROM; frame < Tilt::EXPLORE_FROM + 40 * Tilt::BLOCK_FRAMES; frame += Tilt::BLOCK_FRAMES / 2) {
		const double beta = explore.Beta(frame, probability, block);
		EXPECT(block == (frame - Tilt::EXPLORE_FROM) / Tilt::BLOCK_FRAMES && probability == 0.5);
		EXPECT(beta == again.Beta(frame, probability, block));
		seen.insert(beta);
		seenOfFour.insert(four.Beta(frame, probability, block));
		EXPECT(probability == 0.25);
	}
	EXPECT(seen == std::set<double>({0., 3.}));
	EXPECT(seenOfFour == std::set<double>({0., 1., 2., 3.}));
	Tilt twice;
	EXPECT(twice.Parse("explore") && twice.ParseLevels("0,0,3"));
	twice.Seed(5);
	for (int frame = Tilt::EXPLORE_FROM; frame < Tilt::EXPLORE_FROM + 20 * Tilt::BLOCK_FRAMES; frame += Tilt::BLOCK_FRAMES) {
		const double beta = twice.Beta(frame, probability, block);
		EXPECT(probability == (beta == 0. ? 2. / 3. : 1. / 3.));
	}
}

void TestDispatch()
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	std::array<float, CELLS> shares{};
	shares[0] = 0.5f;
	shares[2] = 0.5f;
	std::vector<ArmyUnit> units;
	for (int id = 0; id < 4; ++id) {
		units.push_back({id, 500.f + 10.f * id, 500.f, 150.f, id == 3});
	}
	std::unordered_map<int, Sent> sent;
	auto moves = Dispatch(units, shares, sent, 1000, layout);
	// cell 0 holds 600 against a target of 300: the idle unit goes first, then the nearest
	EXPECT(moves.size() == 1 && moves[0].from == 0 && moves[0].to == 2);
	EXPECT(moves[0].units.size() == 2 && moves[0].units[0] == 3 && moves[0].units[1] == 2);
	// just sent: they count where they go, and stay put
	for (const int id : moves[0].units) {
		sent[id] = {1000, 2, 0.5f};
	}
	EXPECT(Dispatch(units, shares, sent, 1100, layout).empty());
	// a surplus under 10% of the army and 200 metal sends nothing
	shares[0] = 0.4f;
	shares[2] = 0.6f;
	EXPECT(Dispatch(units, shares, {}, 1000, layout).size() == 1);
	shares[0] = 0.75f;
	shares[2] = 0.25f;
	std::vector<ArmyUnit> pair = {{0, 500.f, 500.f, 300.f, false}, {1, 2500.f, 500.f, 300.f, false}};
	EXPECT(Dispatch(pair, shares, {}, 1000, layout).empty());
	// the destination's share halving frees a locked unit
	shares = {};
	shares[0] = 1.f;
	std::unordered_map<int, Sent> locked = {{1, {990, 2, 0.6f}}};
	moves = Dispatch(pair, shares, locked, 1000, layout);
	EXPECT(moves.size() == 1 && moves[0].from == 2 && moves[0].to == 0 && moves[0].units == std::vector<int>({1}));
	// at most three gestures
	std::vector<ArmyUnit> spread;
	for (int id = 0; id < 5; ++id) {
		spread.push_back({id, 500.f + 1024.f * id, 9000.f, 300.f, false});
	}
	shares = {};
	shares[0] = 1.f;
	EXPECT(Dispatch(spread, shares, {}, 1000, layout).size() == MAX_GESTURES);
	// the cell furthest under its target is the destination, not the nearest one under it
	shares = {};
	shares[0] = 0.5f;
	shares[1] = 0.1f;
	shares[5 * SIDE + 5] = 0.4f;
	moves = Dispatch(units, shares, {}, 1000, layout);
	EXPECT(!moves.empty() && moves[0].from == 0 && moves[0].to == 5 * SIDE + 5);
}

}  // namespace

int main(int argc, char** argv)
{
	TestHalf();
	TestLayout();
	TestStarts();
	TestInputs();
	TestMoments();
	TestArrivals();
	TestTilt();
	TestDispatch();
	for (int index = 1; index < argc; ++index) {
		TestExport(argv[index]);
	}
	if (failures > 0) {
		std::fprintf(stderr, "test_army_general: %d failures\n", failures);
		return 1;
	}
	std::printf("test_army_general: ok\n");
	return 0;
}
