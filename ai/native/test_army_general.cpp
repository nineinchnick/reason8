/* Tests of the army's general (tools/export_army_general.py,
 * tools/export_army_general_push.py, tools/export_army_orders.py,
 * docs/reference/army-general-file.md): its networks against the test vectors
 * through ONNX Runtime (OnnxModel.h, GeneralNetwork.h, ArmyOrders.h), and its
 * inputs, moments and matching (GeneralInputs.h). ai/native/test.sh compiles
 * and runs it on tests/models/army_general, army_general_push and army_orders,
 * small random networks: a plain and a pushing one of format 3 and one of
 * format 4; give it the folder of a real export to check that one too:
 *
 *   ./test_army_general tests/models/army_general <data dir>/models/army_general_v4
 *
 * ONNX Runtime must give PyTorch's log-shares within the manifest's
 * tolerance, relative to values above one. It reports what one decision of
 * the network takes.
 *
 * GPL-2.0-or-later. */

#include "ArmyControl.h"
#include "ArmyOrders.h"
#include "ArmyState.h"
#include "ControlSetup.h"
#include "GeneralInputs.h"
#include "GeneralNetwork.h"
#include "GeneralPings.h"
#include "SightMap.h"
#include "TeamNews.h"
#include "OnnxModel.h"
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
#include <optional>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using reason8::ArmyControlMode;
using reason8::GeneralNetwork;
using reason8::OnnxModel;
using reason8::PlayedArmyControl;
using reason8::PushMemory;
using namespace reason8::general;

namespace {

int failures = 0;
bool quiet = false;

void Fail(const std::string& what)
{
	if (failures < 20 && !quiet) {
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

struct MarkerEngine {
	int frame = 2378;

	int Game_getPlayerTeam(int, int player) const
	{
		switch (player) {
			case 0: return 8;
			case 1: return 13;
			case 2: return 15;
			case 250: return 13;  // highest valid Recoil player slot (MAX_PLAYERS - 1)
			default: return -1;   // spectator or invalid
		}
	}
	int Game_getTeamAllyTeam(int, int team) const { return team == 15 ? 1 : 0; }
	int Game_getMyAllyTeam(int) const { return 0; }
	int Game_getCurrentFrame(int) const { return frame; }
	int Map_getWidth(int) const { return 768; }
	int Map_getHeight(int) const { return 1280; }
};

void TestMarkers()
{
	using reason8::news::MalformedReason;
	using reason8::news::ReceiveStatus;
	reason8::news::Board board;
	const MarkerEngine engine;
	// Unrelated messages and non-allied/spectator points (even truncated or with malformed coords) are ignored.
	for (const auto message : {"R8POINT1 2 1 2 help", "R8POINT1 3 1 2 help", "R8POINT1 2", "R8POINT1 3",
			 "R8POINT1 2 nan 2 ", "R8POINT1 2 6144 0 ", "R8POINT1 3 nan 2 ", "R8POINT1 3 bad", "plan 1 2 3"}) {
		MalformedReason reason = MalformedReason::INVALID_PLAYER;
		EXPECT(board.Receive(engine, 0, message, &reason) == ReceiveStatus::IGNORED);
		EXPECT(reason == MalformedReason::NONE);
	}
	for (const auto message : {"R8POINT1 1", "R8POINT1 1 nan 2 ", "R8POINT1 1 inf 0 ", "R8POINT1 1 0 -inf ",
			 "R8POINT1 1 6144 0 ", "R8POINT1 1 0 -1 ", "R8POINT1 1 20"}) {
		MalformedReason reason = MalformedReason::NONE;
		EXPECT(board.Receive(engine, 0, message, &reason) == ReceiveStatus::MALFORMED);
		EXPECT(reason == MalformedReason::INVALID_COORDINATES);
	}
	for (const auto message : {"R8POINT1 -1 0 0 ", "R8POINT1 251", "R8POINT1 251 0 0 ", "R8POINT1 255 0 0 ",
			 "R8POINT1 256 0 0 ", "R8POINT1 2abc 0 0 ", "R8RELAY1 251", "R8RELAY1 255", "R8RELAY1 0 extra",
			 "R8RELAY1 0 "}) {
		MalformedReason reason = MalformedReason::NONE;
		EXPECT(board.Receive(engine, 0, message, &reason) == ReceiveStatus::MALFORMED);
		EXPECT(reason == MalformedReason::INVALID_PLAYER);
	}
	for (const auto message : {"R8POINT1", "R8RELAY1"}) {
		MalformedReason reason = MalformedReason::NONE;
		EXPECT(board.Receive(engine, 0, message, &reason) == ReceiveStatus::MALFORMED);
		EXPECT(reason == MalformedReason::MISSING_ARGUMENTS);
	}
	EXPECT(board.Next() == 0);
	for (const auto message : {"R8RELAY1 2", "R8RELAY1 3"}) {
		reason8::news::Board direct;
		EXPECT(direct.Receive(engine, 0, message) == ReceiveStatus::IGNORED);
		direct.Sent({.team = 9, .frame = 2375, .x = 0, .z = 0, .label = ""});
		EXPECT(direct.pings.size() == 1);
	}
	for (const auto message : {"R8RELAY1 0 extra", "R8RELAY1 0 "}) {
		reason8::news::Board direct;
		EXPECT(direct.Receive(engine, 0, message) == ReceiveStatus::MALFORMED);
		direct.Sent({.team = 9, .frame = 2375, .x = 0, .z = 0, .label = ""});
		EXPECT(direct.pings.size() == 1);
	}
	// Player 250 (MAX_RELAY_PLAYERS - 1) is valid for both R8RELAY1 and R8POINT1.
	{
		reason8::news::Board maxPlayerBoard;
		EXPECT(maxPlayerBoard.Receive(engine, 0, "R8RELAY1 250") == ReceiveStatus::ACCEPTED);
		EXPECT(maxPlayerBoard.Receive(engine, 0, "R8POINT1 250 1 2 help") == ReceiveStatus::ACCEPTED);
		EXPECT(maxPlayerBoard.pings.size() == 1 && maxPlayerBoard.pings.back().team == 13);
	}
	// Malformed notice budget caps at MAX_MALFORMED_NOTICES, flags suppression on the 10th, and resets on Clear().
	reason8::news::Clear();
	auto& sharedBoard = reason8::news::Of(0);
	for (int count = 1; count <= reason8::news::MAX_MALFORMED_NOTICES; ++count) {
		bool suppressed = false;
		EXPECT(sharedBoard.TakeMalformedNotice(suppressed));
		EXPECT(suppressed == (count == reason8::news::MAX_MALFORMED_NOTICES));
	}
	{
		bool suppressed = false;
		EXPECT(!sharedBoard.TakeMalformedNotice(suppressed));
		EXPECT(suppressed);
	}
	reason8::news::Clear();
	{
		bool suppressed = true;
		EXPECT(reason8::news::Of(0).TakeMalformedNotice(suppressed));
		EXPECT(!suppressed);
	}
	reason8::news::Clear();

	EXPECT(board.Receive(engine, 0, "R8RELAY1 0") == ReceiveStatus::ACCEPTED);
	board.Sent({.team = 9, .frame = 2376, .x = 3405.5f, .z = 8380.75f, .label = "Bot: Need help"});
	EXPECT(board.pings.empty());
	EXPECT(board.Receive(engine, 0, "R8POINT1 1 3405 8380 Bot: Need help") == ReceiveStatus::ACCEPTED);
	EXPECT(board.Receive(engine, 0, "R8POINT1 0 3405 8380 Bot: Need help") == ReceiveStatus::ACCEPTED);
	EXPECT(board.Receive(engine, 0, "R8POINT1 0 3405 8380 Bot: Need help") == ReceiveStatus::ACCEPTED);
	EXPECT(board.pings.size() == 3);
	EXPECT(board.pings.at(0).team == 13 && board.pings.at(1).team == 9 && board.pings.at(2).team == 8);
	EXPECT(board.pings.at(1).frame == 2378 && board.pings.at(1).help);
	EXPECT(board.Receive(engine, 0, "R8POINT1 1 1.25 2.5 ") == ReceiveStatus::ACCEPTED);
	EXPECT(!board.pings.back().help && board.pings.back().x == 1.25f && board.pings.back().z == 2.5f);
	EXPECT(board.Receive(engine, 0, "R8POINT1 1 1 2 unhelpful") == ReceiveStatus::ACCEPTED);
	EXPECT(!board.pings.back().help);
	EXPECT(board.Receive(engine, 0, "R8POINT1 1 1 2 I NEED air") == ReceiveStatus::ACCEPTED);
	EXPECT(board.pings.back().help);
	EXPECT(board.Receive(engine, 0, "R8RELAY1 off") == ReceiveStatus::ACCEPTED);
	board.Sent({.team = 9, .frame = 2380, .x = 1.25f, .z = 2.5f, .label = ""});
	EXPECT(board.pings.back().frame == 2380 && board.pings.back().x == 1.f && board.pings.back().z == 2.f);
}

void TestMarkerEchoes()
{
	const MarkerEngine engine{.frame = reason8::news::KEPT_FRAMES + 2};
	reason8::news::Board board;
	board.Receive(engine, 0, "R8RELAY1 0");
	reason8::news::Point point{.team = 7, .frame = 0, .x = -42, .z = 10400, .label = "help"};
	EXPECT(point.ClampToMap(engine.Map_getWidth(0), engine.Map_getHeight(0)));
	EXPECT(point.x == 0 && point.z == 10239);
	board.Sent(point);
	for (int team : {9, 10}) {
		point.team = team;
		point.frame = reason8::news::KEPT_FRAMES + 1;
		board.Sent(point);
	}
	for (int team : {9, 10, 8}) {
		board.Receive(engine, 0, "R8POINT1 0 0 10239 help");
		EXPECT(board.pings.back().team == team);
	}
	point.x = 7000;
	point.z = -3;
	EXPECT(point.ClampToMap(engine.Map_getWidth(0), engine.Map_getHeight(0)));
	EXPECT(point.x == 6143 && point.z == 0);
	point.x = std::numeric_limits<float>::infinity();
	EXPECT(!point.ClampToMap(engine.Map_getWidth(0), engine.Map_getHeight(0)));
	point.x = 1;
	point.z = std::numeric_limits<float>::quiet_NaN();
	EXPECT(!point.ClampToMap(engine.Map_getWidth(0), engine.Map_getHeight(0)));
}

void TestMarkerDecisions(OnnxModel& network, const std::vector<int>& channels)
{
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const StaticPlanes map = MapInputs(layout, starts, &starts[0], 1, {});
	std::vector<std::uint8_t> onMap(CELLS);
	for (int cell = 0; cell < CELLS; ++cell) {
		onMap[cell] = layout.OnMap(cell);
	}
	std::mt19937 random(200);
	std::vector<ArmyUnit> army;
	for (int id = 0; id < 12; ++id) {
		army.push_back({id, float(random() % 6144), float(random() % 10240), 100.f, 0});
	}
	const auto decide = [&](const reason8::news::Ping& ping) {
		View view;
		view.frame = 2379;
		const int kind = ping.help ? HELP : PING;
		MomentClock clock;
		clock.Heard(MomentKindOf(kind), ping.frame, view.frame);
		EXPECT(clock.Due(view.frame, view.tick, view.kinds));
		view.happenings.push_back({ping.frame, kind, ping.x, ping.z});
		const Grid inputs = Selected(Inputs(view, layout, map), channels);
		std::vector<std::vector<float>> outputs;
		std::string error;
		const auto count = static_cast<std::int64_t>(channels.size());
		EXPECT(network.Run({OnnxModel::Tensor("inputs", inputs, {1, count, SIDE, SIDE}),
							   OnnxModel::Bools("on_map", onMap, {1, CELLS})},
			{"log_shares"}, outputs, error));
		const auto shares = Shares(outputs.at(0).data() + CELLS, map);
		const auto orders = Assign(army, std::span(&shares, 1), {}, layout);
		EXPECT(orders.size() == army.size());
		return std::make_tuple(inputs, outputs, orders);
	};
	for (const char* label : {"", "Need help"}) {
		reason8::news::Board direct, relayed;
		direct.Sent({.team = 13, .frame = 2378, .x = 3405, .z = 8380, .label = label});
		relayed.Receive(MarkerEngine{}, 0, std::string("R8POINT1 1 3405 8380 ") + label);
		const auto& point = relayed.pings.at(0);
		EXPECT(point.team == 13 && point.frame == 2378 && point.x == 3405 && point.z == 8380);
		EXPECT(point.help == (label[0] != '\0'));
		EXPECT(decide(direct.pings.at(0)) == decide(point));
	}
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
	TestMarkerDecisions(network, channels);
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
		bool hasPings = false;
		for (const Json::Value& outputName : manifest["general"]["outputs"]) {
			if (outputName.asString() == "ping_logits") {
				hasPings = true;
			}
		}
		const std::vector<std::string> requestedOutputs =
			hasPings ? std::vector<std::string>{"log_shares", "ping_logits"} : std::vector<std::string>{"log_shares"};
		const auto started = std::chrono::steady_clock::now();
		EXPECT(inputs.size() == static_cast<std::size_t>(batch * read) * CELLS);
		const bool ran = network.Run({OnnxModel::Tensor("inputs", inputs, {batch, read, SIDE, SIDE}),
										 OnnxModel::Bools("on_map", onMap, {batch, CELLS})},
			requestedOutputs, outputs, error, &outputShapes);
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
		if (hasPings) {
			EXPECT(manifest.isMember("pings"));
			EXPECT(SameNames(manifest["pings"]["kinds"], learned_pings::KIND_NAMES));
			EXPECT(SameNames(manifest["pings"]["labels"], learned_pings::LABELS));
			const std::vector<float> expectedPings = Values(item["ping_logits"]);
			const std::vector<std::int64_t> expectedPingShape = {batch, learned_pings::KINDS, CELLS};
			if (outputShapes.size() < 2 || outputShapes[1] != expectedPingShape
				|| outputs[1].size() != expectedPings.size()) {
				Fail("unexpected ping_logits output shape or size");
				continue;
			}
			for (std::size_t index = 0; index < expectedPings.size(); ++index) {
				const auto row = index / (expectedPings.size() / batch);
				if (!onMap[row * CELLS + index % CELLS]) {
					continue;
				}
				EXPECT(std::isfinite(expectedPings[index]) && std::isfinite(outputs[1][index]));
				const double difference =
					std::fabs(outputs[1][index] - expectedPings[index]) / std::max(1., std::fabs(double(expectedPings[index])));
				worst = std::max(worst, difference);
			}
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

/* One moment of vectors.json, as the controller gives it to the network. */
struct GeneralMoment {
	Grid inputs;
	std::vector<std::uint8_t> onMap;
	int lastTarget = PushMemory::NONE;
	std::vector<float> logShares;
	std::vector<float> pingLogits;
	std::optional<GeneralNetwork::Push> push;
};

/* The moments of every row of the vectors, plain or pushing. */
std::vector<GeneralMoment> GeneralMoments(const Json::Value& vectors)
{
	std::vector<GeneralMoment> moments;
	for (const Json::Value& item : vectors["general"]) {
		const bool pushing = item.isMember("push_chance");
		const std::vector<float> inputs = Values(item["inputs"]);
		const std::vector<std::uint8_t> onMap = Mask(item["on_map"]);
		std::vector<float> logShares = Values(item[pushing ? "shares" : "log_shares"]);
		const std::vector<float> pings = item.isMember("ping_logits") ? Values(item["ping_logits"]) : std::vector<float>{};
		if (pushing) {
			std::ranges::transform(logShares, logShares.begin(), [](float share) { return std::log(share); });
		}
		const std::size_t batch = onMap.size() / CELLS;
		const auto row = [batch](const auto& values, std::size_t index) {
			const std::size_t size = values.size() / batch;
			return std::remove_cvref_t<decltype(values)>(values.begin() + index * size, values.begin() + (index + 1) * size);
		};
		for (std::size_t index = 0; index < batch; ++index) {
			GeneralMoment& moment = moments.emplace_back();
			moment.inputs = row(inputs, index);
			moment.onMap = row(onMap, index);
			moment.logShares = row(logShares, index);
			moment.pingLogits = row(pings, index);
			if (pushing) {
				const auto at = static_cast<Json::ArrayIndex>(index);
				moment.lastTarget = item["last_target"]["values"][at].asInt();
				moment.push = GeneralNetwork::Push{
					.target = item["push_target"]["values"][at].asInt(),
					.chance = item["push_chance"]["values"][at].asFloat(),
				};
			}
		}
	}
	return moments;
}

/* The network as the controller runs it, one moment at a time, against the vectors. */
void TestGeneralNetwork(const std::string& folder, const Json::Value& manifest, const std::vector<GeneralMoment>& moments)
{
	GeneralNetwork network;
	std::string error;
	if (!network.Load(folder, manifest, error)) {
		Fail(folder + ": cannot load the general: " + error);
		return;
	}
	EXPECT(network.Pushes() == manifest.isMember("push"));
	EXPECT(!moments.empty());
	const double tolerance = manifest["vectors"]["tolerance"].asDouble();
	double shares = 0., chances = 0., pings = 0., slowest = 0., total = 0.;
	int pushed = 0;
	for (const GeneralMoment& moment : moments) {
		GeneralNetwork::Answer answer;
		const auto started = std::chrono::steady_clock::now();
		if (!network.Run(moment.inputs, moment.onMap, moment.lastTarget, answer, error)) {
			Fail(folder + ": the general did not run: " + error);
			continue;
		}
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
		slowest = std::max(slowest, ms);
		total += ms;
		EXPECT(answer.logShares.size() == moment.logShares.size());
		for (std::size_t index = 0; index < std::min(answer.logShares.size(), moment.logShares.size()); ++index) {
			const float expected = moment.logShares[index];
			shares = std::max(shares,
				std::fabs(std::exp(double(answer.logShares[index])) - (std::isnan(expected) ? 0. : std::exp(double(expected)))));
		}
		EXPECT(answer.pingsValid == manifest.isMember("pings"));
		if (answer.pingsValid) {
			bool valid = true;
			pings = std::max(pings, Difference(answer.pingLogits, moment.pingLogits, valid));
			EXPECT(valid);
		}
		EXPECT(answer.push.has_value() == moment.push.has_value());
		if (answer.push && moment.push) {
			EXPECT(answer.push->target == moment.push->target);
			chances = std::max(chances, std::fabs(double(answer.push->chance) - moment.push->chance));
			pushed += answer.push->target != PushMemory::NONE;
		}
	}
	if (!(std::max({shares, chances, pings}) <= tolerance)) {
		Fail(folder + ": the general's answers differ from PyTorch's");
	}
	std::printf("test_army_general: %s: as the controller runs it, %zu moments, %d pushes: largest differences shares %.2g, "
				"push chance %.2g, pings %.2g; mean %.2f ms, slowest %.2f ms\n",
		folder.c_str(), moments.size(), pushed, shares, chances, pings, total / static_cast<double>(moments.size()), slowest);
}

/* The random networks of tests/models were made for these tests: their vectors and
 * weights are chosen to show certain answers, which nothing promises of a trained one. */
bool Synthetic(const Json::Value& manifest)
{
	return !manifest["general"].isMember("source");
}

/* A map with no unit on it, on which the controller tries the network at the start of a
 * game, makes every number a number, and the synthetic network holds on it. */
void TestEmptyMap(const std::string& folder, const Json::Value& manifest)
{
	GeneralNetwork network;
	std::string error;
	EXPECT(network.Load(folder, manifest, error));
	const Layout layout = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);
	const std::vector<Start> starts = {{0, 0, 1000.f, 1000.f}, {1, 1, 5000.f, 9000.f}};
	const Grid every = Inputs(View{}, layout, MapInputs(layout, starts, &starts[0], 1, {}));
	std::vector<int> channels;
	for (const char* group : {"cells", "static", "global"}) {
		for (const Json::Value& name : manifest["channels"][group]) {
			const auto find = [&](const auto& names, int offset) {
				const auto at = std::ranges::find(names, name.asString());
				if (at != names.end()) {
					channels.push_back(offset + static_cast<int>(at - names.begin()));
				}
			};
			find(CELL_CHANNEL_NAMES, 0);
			find(STATIC_NAMES, CELL_CHANNELS);
			find(GLOBAL_NAMES, CELL_CHANNELS + STATIC_CHANNELS);
		}
	}
	std::vector<std::uint8_t> onMap(CELLS);
	for (int cell = 0; cell < CELLS; ++cell) {
		onMap[cell] = layout.OnMap(cell);
	}
	GeneralNetwork::Answer answer;
	if (!network.Run(Selected(every, channels), onMap, PushMemory::NONE, answer, error)) {
		Fail(folder + ": the general does not answer an empty map: " + error);
	}
	EXPECT(!Synthetic(manifest) || !answer.push || answer.push->target == PushMemory::NONE);
}

/* A file and a manifest of two kinds are refused when loaded, both ways round: played as
 * what the manifest says, the general would never push, or stop at its first decision. */
void TestGeneralRefusals(const std::string& folder, const Json::Value& manifest)
{
	const auto refusal = [&](const auto& change) {
		Json::Value changed = manifest;
		change(changed);
		GeneralNetwork network;
		std::string error;
		return network.Load(folder, changed, error) ? std::string() : error;
	};
	EXPECT(refusal([](Json::Value&) {}).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed["general"]["file"] = "none.onnx"; }).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed["classes"].append("shield"); }).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed["channels"]["global"].append("weather"); }).empty());
	if (!manifest.isMember("push")) {
		EXPECT(!refusal([](Json::Value& changed) {
			changed["push"]["cut"] = 0.8;
			changed["general"]["inputs"].append("last_target");
			Json::Value outputs(Json::arrayValue);
			for (const char* name : {"shares", "push_chance", "push_target", "ping_logits"}) {
				outputs.append(name);
			}
			changed["general"]["outputs"] = outputs;
		}).empty());
		return;
	}
	EXPECT(!refusal([](Json::Value& changed) { changed.removeMember("push"); }).empty());
	EXPECT(!refusal([](Json::Value& changed) {
		changed.removeMember("push");
		changed["general"]["inputs"].resize(2);
	}).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed.removeMember("pings"); }).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed["push"] = true; }).empty());
	EXPECT(!refusal([](Json::Value& changed) { changed["push"] = Json::Value(Json::objectValue); }).empty());
	for (const Json::Value& cut : {Json::Value(true), Json::Value("0.8"), Json::Value(0), Json::Value(1), Json::Value(-0.5),
			 Json::Value(1.5), Json::Value(Json::nullValue)}) {
		EXPECT(!refusal([&cut](Json::Value& changed) { changed["push"]["cut"] = cut; }).empty());
	}
	for (const char* list : {"inputs", "outputs"}) {
		EXPECT(!refusal([list](Json::Value& changed) { changed["general"][list][0] = "grid"; }).empty());
		EXPECT(!refusal([list](Json::Value& changed) { changed["general"][list].append("extra"); }).empty());
		EXPECT(!refusal([list](Json::Value& changed) { changed["general"].removeMember(list); }).empty());
	}
	EXPECT(!refusal([](Json::Value& changed) {
		for (Json::Value& name : changed["channels"]["cells"]) {
			if (name.asString() == "enemy_starts_uncleared") {
				name = "unknown";
			}
		}
	}).empty());
}

bool Refused(const GeneralNetwork& network, const Grid& inputs, const std::vector<std::uint8_t>& onMap, int lastTarget,
	std::string& error)
{
	error.clear();
	GeneralNetwork::Answer answer;
	return !network.Run(inputs, onMap, lastTarget, answer, error) && !error.empty() && !answer.push && answer.logShares.empty();
}

/* What is no moment is refused before any network reads it. */
void TestMomentRefusals(const std::string& folder, const Json::Value& manifest, const GeneralMoment& moment)
{
	GeneralNetwork network;
	std::string error;
	EXPECT(network.Load(folder, manifest, error));
	EXPECT(!Refused(network, moment.inputs, moment.onMap, moment.lastTarget, error));
	EXPECT(Refused(network, Grid(moment.inputs.begin(), moment.inputs.end() - 1), moment.onMap, PushMemory::NONE, error));
	EXPECT(Refused(network, moment.inputs, std::vector<std::uint8_t>(CELLS - 1, 1), PushMemory::NONE, error));
	if (network.Pushes()) {
		EXPECT(Refused(network, moment.inputs, moment.onMap, -2, error));
		EXPECT(Refused(network, moment.inputs, moment.onMap, CELLS, error));
	}
}

/* What the synthetic network answers is refused when it is no answer, and nothing is
 * left of it. */
void TestAnswerRefusals(const std::string& folder, const Json::Value& manifest, const std::vector<GeneralMoment>& moments)
{
	GeneralNetwork network;
	std::string error;
	EXPECT(network.Load(folder, manifest, error));
	const GeneralMoment& moment = moments.front();
	Grid broken = moment.inputs;
	std::fill(broken.begin(), broken.begin() + CELLS, std::numeric_limits<float>::quiet_NaN());
	EXPECT(Refused(network, broken, moment.onMap, PushMemory::NONE, error));
	// without the map's channel the chance is no number, which the graph itself reads as "hold"
	EXPECT(Refused(network, Grid(moment.inputs.size(), 0.f), moment.onMap, PushMemory::NONE, error));
	EXPECT(error.find("chance") != std::string::npos);

	// a manifest with another cut than the graph's shows at the first chance between the two
	const auto between = std::ranges::find_if(moments, [&manifest](const GeneralMoment& candidate) {
		return candidate.push && candidate.push->target == PushMemory::NONE && candidate.push->chance > 0.01f
			&& candidate.push->chance < manifest["push"]["cut"].asFloat()
			&& std::ranges::any_of(std::span(candidate.inputs).subspan(ENEMY_STARTS_UNCLEARED * CELLS, CELLS),
				[](float open) { return open > 0.f; });
	});
	if (between == moments.end()) {
		Fail(folder + ": no vector holds with a start open");
		return;
	}
	Json::Value lower = manifest;
	lower["push"]["cut"] = between->push->chance / 2.f;
	GeneralNetwork mistaken;
	EXPECT(mistaken.Load(folder, lower, error));
	EXPECT(Refused(mistaken, between->inputs, between->onMap, between->lastTarget, error));
	EXPECT(error.find("cut") != std::string::npos);
}

/* The synthetic vectors hold one moment twice, before and after the player pushed: only
 * a library that passes on the last tick's target answers both. */
void TestLastTargetIsRead(const std::string& folder, const Json::Value& manifest, const std::vector<GeneralMoment>& moments)
{
	GeneralNetwork network;
	std::string error;
	EXPECT(network.Load(folder, manifest, error));
	int told = 0;
	for (const GeneralMoment& moment : moments) {
		if (moment.lastTarget == PushMemory::NONE) {
			continue;
		}
		GeneralNetwork::Answer with, without;
		const bool ran = network.Run(moment.inputs, moment.onMap, moment.lastTarget, with, error)
			&& network.Run(moment.inputs, moment.onMap, PushMemory::NONE, without, error);
		if (!ran || !with.push || !without.push) {
			Fail(folder + ": the general did not decide a push: " + error);
			continue;
		}
		told += with.push->chance != without.push->chance;
	}
	EXPECT(told > 0);
}

void TestPushMemory()
{
	PushMemory memory;
	EXPECT(memory.Last() == PushMemory::NONE);
	memory.Answered(false, 40);  // before the first tick
	EXPECT(memory.Last() == PushMemory::NONE);
	memory.Answered(true, 40);
	EXPECT(memory.Last() == 40);
	memory.Answered(false, 77);
	memory.Answered(false, PushMemory::NONE);
	EXPECT(memory.Last() == 40);
	memory.Answered(true, 77);
	EXPECT(memory.Last() == 77);
	memory.Answered(true, PushMemory::NONE);  // the player holds: the push is over
	EXPECT(memory.Last() == PushMemory::NONE);
}

void TestGeneral(const std::string& folder, const Json::Value& manifest, const Json::Value& vectors)
{
	const std::vector<GeneralMoment> moments = GeneralMoments(vectors);
	if (moments.empty()) {
		Fail(folder + ": no vectors to check the general against");
		return;
	}
	TestGeneralNetwork(folder, manifest, moments);
	TestEmptyMap(folder, manifest);
	TestGeneralRefusals(folder, manifest);
	TestMomentRefusals(folder, manifest, moments.front());
	if (manifest.isMember("push") && Synthetic(manifest)) {
		TestAnswerRefusals(folder, manifest, moments);
		TestLastTargetIsRead(folder, manifest, moments);
	}
}

/* A trained general need not hold with a start open, nor be told of a push, in any of its
 * vectors; one without vectors is a failure and nothing worse. */
void TestAnyVectorsWillDo(const std::string& folder, Json::Value manifest, const Json::Value& vectors)
{
	manifest["general"]["source"]["name"] = "trained.onnx";
	const auto failuresWith = [&](const auto& wanted) {
		Json::Value chosen;
		chosen["general"] = Json::Value(Json::arrayValue);
		for (const Json::Value& moment : vectors["general"]) {
			if (wanted(moment)) {
				chosen["general"].append(moment);
			}
		}
		const int before = std::exchange(failures, 0);
		quiet = true;
		TestGeneral(folder, manifest, chosen);
		quiet = false;
		return std::exchange(failures, before);
	};
	const auto value = [](const Json::Value& moment, const char* name) { return moment[name]["values"][0].asInt(); };
	EXPECT(failuresWith([&value](const Json::Value& moment) {
		return value(moment, "last_target") == PushMemory::NONE && value(moment, "push_target") != PushMemory::NONE;
	}) == 0);
	EXPECT(failuresWith([](const Json::Value&) { return false; }) == 1);
}

void TestFolder(const std::string& folder)
{
	Json::Value manifest, vectors;
	if (!ReadJson(folder + "/manifest.json", manifest) || !ReadJson(folder + "/vectors.json", vectors)) {
		return;
	}
	if (manifest["format"].asString() != reason8::ArmyOrders::FORMAT) {
		if (!manifest.isMember("push")) {
			TestExport(folder);
		}
		TestGeneral(folder, manifest, vectors);
		if (manifest.isMember("push") && Synthetic(manifest)) {
			TestAnyVectorsWillDo(folder, manifest, vectors);
		}
		return;
	}
	TestOrdersRefusals(folder, manifest);
	TestOrdersCalls(folder, manifest, vectors);
	TestOrdersExport(folder, manifest, vectors);
}

void TestTrainedOnWholeGames()
{
	Json::Value settings(Json::objectValue);
	EXPECT(!reason8::TrainedOnWholeGames(Json::Value()));
	EXPECT(!reason8::TrainedOnWholeGames(settings));  // the member is missing
	settings["last_frame"] = 32400;
	EXPECT(!reason8::TrainedOnWholeGames(settings));
	settings["last_frame"] = Json::Value();
	EXPECT(reason8::TrainedOnWholeGames(settings));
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

// A general with no start spots for a game's players or map cannot play it, and BARb
// then commands the army: taken units would stand where their factories send them.
void TestWhoCommandsTheArmy()
{
	const std::vector<StartLayout> pairs = {{.playersPerSide = 2, .sides = {{{{0.f, 0.f}, {9.f, 0.f}}, {{0.f, 99.f}, {9.f, 99.f}}}}}};
	const std::vector<Start> twoEach = {{0, 0, 0.f, 0.f}, {1, 0, 9.f, 0.f}, {2, 1, 0.f, 99.f}, {3, 1, 9.f, 99.f}};
	const std::vector<Start> oneEach = {{0, 0, 0.f, 0.f}, {1, 1, 0.f, 99.f}};
	const auto played = [](std::span<const StartLayout> layouts, std::span<const Start> starts) {
		return PlayedArmyControl(ArmyControlMode::GENERAL, !EnemySpots(layouts, starts, 0).empty());
	};
	EXPECT(played(pairs, twoEach) == ArmyControlMode::GENERAL);
	EXPECT(played(pairs, oneEach) == ArmyControlMode::BARB);
	EXPECT(played({}, twoEach) == ArmyControlMode::BARB);
	for (const ArmyControlMode mode : {ArmyControlMode::BARB, ArmyControlMode::THREATS}) {
		EXPECT(PlayedArmyControl(mode, false) == mode && PlayedArmyControl(mode, true) == mode);
	}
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

using ClassShares = std::array<float, CELLS>;
using Cells = std::unordered_map<int, int>;

// for the matching over successive decisions: 6 by 10 cells, the player's start in
// the low corner, so that cell 1 is x 1024 to 2048
const Layout SUCCESSIVE_MAP = Layout::Of(6144.f, 10240.f, 1000.f, 1000.f);

ArmyUnit UnitAt(int id, float x, float z = 500.f)
{
	return {.id = id, .x = x, .z = z, .metal = 100.f, .armyClass = 0};
}

ClassShares SharesOf(const std::map<int, float>& byCell)
{
	ClassShares shares{};
	for (const auto& [cell, share] : byCell) {
		shares[static_cast<std::size_t>(cell)] = share;
	}
	return shares;
}

Cells AssignOneClass(const std::vector<ArmyUnit>& army, const ClassShares& shares, const Cells& previous)
{
	return Assign(army, std::span(&shares, 1), previous, SUCCESSIVE_MAP);
}

Places CountsOf(const Cells& cells)
{
	Places counts{};
	for (const auto& [unit, cell] : cells) {
		++counts[static_cast<std::size_t>(cell)];
	}
	return counts;
}

int KeptOf(const Cells& previous, const Cells& cells)
{
	int kept = 0;
	for (const auto& [unit, cell] : cells) {
		const auto held = previous.find(unit);
		kept += held != previous.end() && held->second == cell;
	}
	return kept;
}

double TravelOf(const std::vector<ArmyUnit>& army, const Cells& cells)
{
	double travel = 0.;
	for (const ArmyUnit& unit : army) {
		travel += TravelInto(SUCCESSIVE_MAP, cells.at(unit.id), unit.x, unit.z);
	}
	return travel;
}

/* A place at the front opens as a unit leaves the factory. Were every unit to
 * move one cell up, each would cross a border close by; the new unit walks. */
void TestNewUnitDoesNotMoveTheColumn()
{
	const std::vector<ArmyUnit> army = {UnitAt(1, 1000.f), UnitAt(2, 2000.f), UnitAt(3, 3000.f), UnitAt(4, 100.f)};
	const Cells previous = {{1, 0}, {2, 1}, {3, 2}};
	const ClassShares shares = SharesOf({{0, 0.25f}, {1, 0.25f}, {2, 0.25f}, {3, 0.25f}});
	EXPECT((AssignOneClass(army, shares, previous) == Cells{{1, 0}, {2, 1}, {3, 2}, {4, 3}}));
	// without the last decision the column moves: the least travel
	EXPECT((AssignOneClass(army, shares, {}) == Cells{{1, 1}, {2, 2}, {3, 3}, {4, 0}}));
}

void TestSmallShareShifts()
{
	std::vector<ArmyUnit> army;
	Cells previous;
	for (int id = 0; id < 10; ++id) {
		const int cell = id < 5 ? 0 : id < 8 ? 1 : 2;
		army.push_back(UnitAt(id, 1024.f * cell + 100.f + 90.f * id));
		previous[id] = cell;
	}
	EXPECT(AssignOneClass(army, SharesOf({{0, 0.5f}, {1, 0.3f}, {2, 0.2f}}), previous) == previous);
	// too little to change a count: nobody moves
	EXPECT(AssignOneClass(army, SharesOf({{0, 0.48f}, {1, 0.31f}, {2, 0.21f}}), previous) == previous);
	// one place moves from cell 0 to cell 2: one unit goes, the closest to cell 2
	Cells moved = previous;
	moved[4] = 2;
	EXPECT(AssignOneClass(army, SharesOf({{0, 0.4f}, {1, 0.3f}, {2, 0.3f}}), previous) == moved);
}

/* Two units on their way to each other's place go on, though each now stands
 * where the other goes: turning them back changes no count. */
void TestCrossingUnitsGoOn()
{
	const std::vector<ArmyUnit> army = {UnitAt(1, 500.f), UnitAt(2, 2500.f)};
	const Cells previous = {{1, 2}, {2, 0}};
	EXPECT(AssignOneClass(army, SharesOf({{0, 0.5f}, {2, 0.5f}}), previous) == previous);
}

void TestEqualDistances()
{
	// three units on one spot and places for two: the last of the army leaves
	const std::vector<ArmyUnit> together = {UnitAt(1, 1500.f), UnitAt(2, 1500.f), UnitAt(3, 1500.f)};
	const Cells previous = {{1, 1}, {2, 1}, {3, 1}};
	const ClassShares oneLeaves = SharesOf({{1, 0.67f}, {2, 0.33f}});
	const Cells left = AssignOneClass(together, oneLeaves, previous);
	EXPECT((left == Cells{{1, 1}, {2, 1}, {3, 2}}));
	EXPECT(AssignOneClass(together, oneLeaves, left) == left);
	// one unit between two cells of equal shares: the lower cell, or the one it was sent to
	const std::vector<ArmyUnit> between = {UnitAt(1, 1536.f)};
	const ClassShares tied = SharesOf({{0, 0.5f}, {2, 0.5f}});
	EXPECT((AssignOneClass(between, tied, {}) == Cells{{1, 0}}));
	EXPECT((AssignOneClass(between, tied, {{1, 2}}) == Cells{{1, 2}}));
}

void TestRebalancingSeveralCells()
{
	// 4, 3, 1 and 0 units become 1, 3, 2 and 2: three leave cell 0, the other cells keep theirs
	const std::vector<ArmyUnit> army = {
		UnitAt(1, 100.f), UnitAt(2, 300.f), UnitAt(3, 600.f), UnitAt(4, 900.f),
		UnitAt(5, 1100.f), UnitAt(6, 1500.f), UnitAt(7, 2000.f),
		UnitAt(8, 2500.f)};
	const Cells previous = {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 1}, {6, 1}, {7, 1}, {8, 2}};
	const Cells cells = AssignOneClass(army, SharesOf({{0, 0.125f}, {1, 0.375f}, {2, 0.25f}, {3, 0.25f}}), previous);
	EXPECT(cells.at(1) == 0);
	for (const int stays : {5, 6, 7, 8}) {
		EXPECT(cells.at(stays) == previous.at(stays));
	}
	EXPECT((CountsOf(cells) == CountsOf({{1, 0}, {2, 1}, {3, 1}, {4, 1}, {5, 2}, {6, 2}, {7, 3}, {8, 3}})));
	// a cell the general gives up empties, whatever it held
	const Cells emptied = AssignOneClass(army, SharesOf({{1, 1.f}}), previous);
	EXPECT(CountsOf(emptied)[1] == 8);
}

/* Each class keeps its own places: a place of one class holds no unit of another. */
void TestClassesApart()
{
	std::vector<ArmyUnit> army = {UnitAt(1, 500.f), UnitAt(2, 500.f)};
	army[1].armyClass = 1;
	const std::array<ClassShares, 2> shares = {SharesOf({{2, 1.f}}), SharesOf({{0, 1.f}})};
	EXPECT((Assign(army, shares, {{1, 0}, {2, 0}}, SUCCESSIVE_MAP) == Cells{{1, 2}, {2, 0}}));
}

/* On small random armies over successive decisions, against every way to fill the
 * places: the counts are PlacesOf's, no way keeps more units, and none of those
 * that keep as many has less travel. */
void TestKeepsMostThenLeastTravel()
{
	std::mt19937 stream(573);
	std::uniform_real_distribution<float> along(0.f, 6000.f);
	std::uniform_real_distribution<float> share(0.f, 1.f);
	for (int round = 0; round < 200; ++round) {
		const int count = 2 + static_cast<int>(stream() % 5);
		Cells previous;
		for (int decision = 0; decision < 4; ++decision) {
			std::vector<ArmyUnit> army;
			for (int id = 0; id < count; ++id) {
				const float x = along(stream);
				const float z = along(stream);
				army.push_back(UnitAt(id, x, z));
			}
			ClassShares shares{};
			for (const int cell : {0, 1, 2, SIDE, SIDE + 1, 3 * SIDE}) {
				shares[static_cast<std::size_t>(cell)] = share(stream);
			}
			const Places places = PlacesOf(shares, count, CountsOf(previous));
			const Cells cells = AssignOneClass(army, shares, previous);
			EXPECT(CountsOf(cells) == places);

			std::vector<int> slots;
			for (int cell = 0; cell < CELLS; ++cell) {
				slots.insert(slots.end(), static_cast<std::size_t>(places[static_cast<std::size_t>(cell)]), cell);
			}
			int mostKept = 0;
			double leastTravel = std::numeric_limits<double>::infinity();
			do {
				Cells other;
				for (int id = 0; id < count; ++id) {
					other[id] = slots[static_cast<std::size_t>(id)];
				}
				const int kept = KeptOf(previous, other);
				const double travel = TravelOf(army, other);
				if (kept > mostKept) {
					mostKept = kept;
					leastTravel = travel;
				} else if (kept == mostKept) {
					leastTravel = std::min(leastTravel, travel);
				}
			} while (std::next_permutation(slots.begin(), slots.end()));
			EXPECT(KeptOf(previous, cells) == mostKept);
			EXPECT(TravelOf(army, cells) <= leastTravel + 1e-2);
			previous = cells;
			// one unit is new at the next decision
			previous.erase(static_cast<int>(stream() % static_cast<unsigned>(count)));
		}
	}
}

/* A large army that walks across the map while its shares drift: a cell loses no
 * more units than its count fell by, and the same decision gives the same cells. */
void TestLargeArmyMovesOnlyWhatTheCountsNeed()
{
	std::mt19937 stream(11);
	std::uniform_real_distribution<float> along(0.f, 6100.f);
	std::uniform_real_distribution<float> drift(0.95f, 1.05f);
	std::vector<ArmyUnit> army;
	for (int id = 0; id < 600; ++id) {
		const float x = along(stream);
		const float z = along(stream);
		army.push_back(UnitAt(id, x, z));
	}
	ClassShares shares{};
	for (int cell = 0; cell < 10 * SIDE; ++cell) {
		shares[static_cast<std::size_t>(cell)] = SUCCESSIVE_MAP.OnMap(cell) ? along(stream) : 0.f;
	}
	Cells previous = AssignOneClass(army, shares, {});
	for (int decision = 0; decision < 10; ++decision) {
		for (float& cellShare : shares) {
			cellShare *= drift(stream);
		}
		for (ArmyUnit& unit : army) {
			unit.x = along(stream);
		}
		const Places before = CountsOf(previous);
		const Places places = PlacesOf(shares, static_cast<int>(army.size()), before);
		int keepable = 0;
		for (int cell = 0; cell < CELLS; ++cell) {
			keepable += std::min(before[static_cast<std::size_t>(cell)], places[static_cast<std::size_t>(cell)]);
		}
		const Cells cells = AssignOneClass(army, shares, previous);
		EXPECT(CountsOf(cells) == places);
		EXPECT(KeptOf(previous, cells) == keepable);
		EXPECT(AssignOneClass(army, shares, previous) == cells);
		previous = cells;
	}
}

/* The time a thousand units of one class take when most of them have to leave
 * the cells they had, spread over the map or all in one cell. */
void TestLargeRedistributionTime()
{
	for (const bool bunched : {false, true}) {
		std::vector<ArmyUnit> army;
		Cells previous;
		ClassShares shares{};
		for (int cell = 0; cell < 10 * SIDE; ++cell) {
			// the half of the map that held no unit is to hold nine in ten
			const int row = cell / SIDE;
			shares[static_cast<std::size_t>(cell)] = !SUCCESSIVE_MAP.OnMap(cell) ? 0.f : row < 5 ? 1.f : 9.f;
		}
		for (int id = 0; id < 1000; ++id) {
			const float x = bunched ? 100.f + 0.5f * id : 100.f + 5900.f * (id % 61) / 61.f;
			const float z = bunched ? 300.f : 100.f + 4900.f * (id % 37) / 37.f;
			army.push_back(UnitAt(id, x, z));
			previous[id] = SUCCESSIVE_MAP.CellOf(x, z);
		}
		const Places places = PlacesOf(shares, static_cast<int>(army.size()), CountsOf(previous));
		const auto started = std::chrono::steady_clock::now();
		const Cells cells = AssignOneClass(army, shares, previous);
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
		EXPECT(CountsOf(cells) == places);
		EXPECT(KeptOf(previous, cells) < 150);
		std::printf("test_army_general: 1000 units with cells before, %s, %d of them moved, matched in %.1f ms (a decision may take 50)\n",
			bunched ? "from one cell" : "from half the map", 1000 - KeptOf(previous, cells), ms);
	}
}

/* A new unit without a finite position gets no cell and takes no place, and the
 * others are matched as if it were not there. */
void TestInvalidPositions()
{
	const ClassShares shares = SharesOf({{0, 0.5f}, {2, 0.5f}});
	const Cells previous = {{1, 0}, {2, 2}};
	const float infinity = std::numeric_limits<float>::infinity();
	const float nan = std::numeric_limits<float>::quiet_NaN();
	for (const auto& [x, z] : {std::pair{infinity, 500.f}, {500.f, -infinity}, {nan, 500.f}, {500.f, nan}}) {
		const std::vector<ArmyUnit> invalidFirst = {UnitAt(0, x, z), UnitAt(1, 2500.f), UnitAt(2, 500.f)};
		const std::vector<ArmyUnit> invalidLast = {UnitAt(1, 2500.f), UnitAt(2, 500.f), UnitAt(3, x, z)};
		EXPECT(AssignOneClass(invalidFirst, shares, previous) == previous);
		EXPECT(AssignOneClass(invalidLast, shares, previous) == previous);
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

void TestGeneralPings()
{
	using namespace learned_pings;
	Config config;
	EXPECT(config.Valid());
	Config bad = config;
	bad.thresholds[0] = 0.49f;
	EXPECT(!bad.Valid());

	// Evaluate: off-map logits are ignored, margin above threshold picks the kind.
	std::vector<float> logits(static_cast<std::size_t>(KINDS * CELLS), -5.f);
	std::vector<std::uint8_t> onMap(CELLS, 0);
	onMap[10] = 1;
	onMap[20] = 1;
	// Huge logit off the map must be ignored.
	logits[0 * CELLS + 5] = 20.f;
	// need_help at cell 10: sigmoid(0.4) ~ 0.5987 -> margin ~ +0.0987 above 0.50.
	// enemy_coming at cell 20: sigmoid(1.7) ~ 0.8455 -> margin ~ +0.0455 above 0.80.
	logits[0 * CELLS + 10] = 0.4f;
	logits[2 * CELLS + 20] = 1.7f;
	const Evaluation chosen = Evaluate(logits, onMap, config);
	EXPECT(chosen.maxCell[0] == 10 && Near(chosen.maxProb[0], Sigmoid(0.4f), 1e-5));
	EXPECT(chosen.maxCell[2] == 20 && Near(chosen.maxProb[2], Sigmoid(1.7f), 1e-5));
	EXPECT(chosen.chosenKind == 0 && chosen.chosenCell == 10);

	// Non-finite on-map logit fails validation.
	logits[1 * CELLS + 10] = std::numeric_limits<float>::quiet_NaN();
	EXPECT(!ValidLogits(logits, onMap));

	// BotLimiter: burst of 3 allowed immediately, 4th held by bot_bucket, refills after 100 s.
	BotLimiter bot;
	EXPECT(bot.Check(0, config) == Limit::allowed);
	bot.Consume(0, config);
	EXPECT(bot.Check(0, config) == Limit::allowed);
	bot.Consume(0, config);
	EXPECT(bot.Check(0, config) == Limit::allowed);
	bot.Consume(0, config);
	EXPECT(bot.Check(0, config) == Limit::bot_bucket);
	EXPECT(bot.Check(99 * SECOND, config) == Limit::bot_bucket);
	EXPECT(bot.Check(100 * SECOND, config) == Limit::allowed);
	// Check alone does not consume a token if team bucket refuses.
	EXPECT(bot.Check(100 * SECOND, config) == Limit::allowed);
	bot.Consume(100 * SECOND, config);
	EXPECT(bot.Check(100 * SECOND, config) == Limit::bot_bucket);

	// Fragmented refill regression: sends at 900, 1050, 1200 with checks at
	// 1800, 2700, 3600 must allow an exact refill at 3900 (900 + 3000 frames).
	BotLimiter fragmented;
	fragmented.Consume(900, config);
	fragmented.Consume(1050, config);
	fragmented.Consume(1200, config);
	EXPECT(fragmented.Check(1800, config) == Limit::bot_bucket);
	EXPECT(fragmented.Check(2700, config) == Limit::bot_bucket);
	EXPECT(fragmented.Check(3600, config) == Limit::bot_bucket);
	EXPECT(fragmented.Check(3899, config) == Limit::bot_bucket);
	EXPECT(fragmented.Check(3900, config) == Limit::allowed);

	// Rolling 20-minute cap of 12 blocks 13th ping even with tokens available,
	// then allows again once the first ping ages out after 20 minutes.
	BotLimiter capped;
	for (int index = 0; index < 12; ++index) {
		const int frame = index * 95 * SECOND;  // 12 pings in 17.4 min, steady enough to have tokens
		EXPECT(capped.Check(frame, config) == Limit::allowed);
		capped.Consume(frame, config);
	}
	EXPECT(capped.Check(19 * 60 * SECOND, config) == Limit::bot_cap);
	EXPECT(capped.Check(20 * 60 * SECOND, config) == Limit::allowed);

	// TeamLimiter: shared burst of 6, 7th blocked, refills after 15 s, resets on new game.
	TeamLimiter team;
	for (int cell = 0; cell < 6; ++cell) {
		EXPECT(team.TryConsume(300, Kind::need_help, cell, config) == Limit::allowed);
	}
	EXPECT(team.TryConsume(300, Kind::need_help, 6, config) == Limit::team_bucket);
	EXPECT(team.TryConsume(300 + 14 * SECOND, Kind::need_help, 6, config) == Limit::team_bucket);
	EXPECT(team.TryConsume(300 + 15 * SECOND, Kind::need_help, 6, config) == Limit::allowed);
	EXPECT(team.TryConsume(300 + 15 * SECOND, Kind::need_help, 7, config) == Limit::team_bucket);
	// New game at frame 0 resets tokens to full burst, and what the team said.
	for (int cell = 0; cell < 6; ++cell) {
		EXPECT(team.TryConsume(0, Kind::need_help, cell, config) == Limit::allowed);
	}
}

/* A ping speaks for the next minute, so the team says the same of the same place once
 * in that time, whichever of its bots would say it. */
void TestTheTeamDoesNotRepeatAPing()
{
	using namespace learned_pings;
	const Config config;
	constexpr int SAID = 27000;
	const auto after = [&config](int frames, Kind kind, int mapCell) {
		TeamLimiter team;
		EXPECT(team.TryConsume(SAID, Kind::enemy_weak, 88, config) == Limit::allowed);
		return team.TryConsume(SAID + frames, kind, mapCell, config);
	};
	EXPECT(after(0, Kind::enemy_weak, 88) == Limit::repeats_ping);
	EXPECT(after(SAID_FRAMES - 1, Kind::enemy_weak, 88) == Limit::repeats_ping);
	EXPECT(after(SAID_FRAMES, Kind::enemy_weak, 88) == Limit::allowed);
	EXPECT(after(0, Kind::enemy_weak, 89) == Limit::allowed);
	EXPECT(after(0, Kind::need_help, 88) == Limit::allowed);

	// a repeat held back neither starts the minute again nor spends the team's credit
	TeamLimiter team;
	EXPECT(team.TryConsume(SAID, Kind::enemy_weak, 88, config) == Limit::allowed);
	for (int second = 0; second < 59; ++second) {
		EXPECT(team.TryConsume(SAID + second * SECOND, Kind::enemy_weak, 88, config) == Limit::repeats_ping);
	}
	for (int cell = 0; cell < config.teamBucketCap; ++cell) {
		EXPECT(team.TryConsume(SAID + SAID_FRAMES, Kind::enemy_weak, 88 + cell, config) == Limit::allowed);
	}
}

/* Teammates whose grids are turned to starts in opposite corners name one place by
 * one cell of the map. */
void TestTeammatesNameAPlaceByOneMapCell()
{
	const Layout first = Layout::Of(10240.f, 12288.f, 500.f, 500.f);
	const Layout second = Layout::Of(10240.f, 12288.f, 9000.f, 11000.f);
	float firstX = 0.f, firstZ = 0.f;
	first.Centre(first.CellOf(4608.f, 7680.f), firstX, firstZ);
	float secondX = 0.f, secondZ = 0.f;
	second.Centre(second.CellOf(4608.f, 7680.f), secondX, secondZ);
	EXPECT(first.CellOf(4608.f, 7680.f) != second.CellOf(4608.f, 7680.f));
	EXPECT(firstX == secondX && firstZ == secondZ);
	EXPECT(first.Row(firstZ) * SIDE + first.Column(firstX) == second.Row(secondZ) * SIDE + second.Column(secondX));
}

/* Only a moment that teammates' pings alone made answers them: a tick and one with
 * news of the player's own do not. */
void TestAMomentThatAnswersAPing()
{
	using learned_pings::AnswersPing;
	const auto bits = [](std::initializer_list<int> events) {
		unsigned kinds = 0;
		for (const int event : events) {
			kinds |= 1u << MomentKindOf(event);
		}
		return kinds;
	};
	EXPECT(AnswersPing(bits({PING})));
	EXPECT(AnswersPing(bits({HELP})));
	EXPECT(AnswersPing(bits({PING, HELP})));
	EXPECT(!AnswersPing(0));
	for (const int news : {THREAT, BIG, LOSS, SIGHTING, ARRIVAL}) {
		EXPECT(!AnswersPing(bits({news})));
		EXPECT(!AnswersPing(bits({PING, HELP, news})));
	}
}

int main(int argc, char** argv)
{
	TestTrainedOnWholeGames();
	TestHalf();
	TestLayout();
	TestMirroredStart();
	TestStarts();
	TestWhoCommandsTheArmy();
	TestStartSpots();
	TestMarkers();
	TestMarkerEchoes();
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
	TestPlaces();
	TestMatch();
	TestMatchIsLeast();
	TestNewUnitDoesNotMoveTheColumn();
	TestSmallShareShifts();
	TestCrossingUnitsGoOn();
	TestEqualDistances();
	TestRebalancingSeveralCells();
	TestClassesApart();
	TestKeepsMostThenLeastTravel();
	TestLargeArmyMovesOnlyWhatTheCountsNeed();
	TestLargeRedistributionTime();
	TestInvalidPositions();
	TestPlacesAddUp();
	TestPlacing();
	TestGuards();
	TestMoveThreat();
	TestGeneralPings();
	TestTheTeamDoesNotRepeatAPing();
	TestTeammatesNameAPlaceByOneMapCell();
	TestAMomentThatAnswersAPing();
	TestPushMemory();
	for (int index = 1; index < argc; ++index) {
		TestFolder(argv[index]);
	}
	if (failures > 0) {
		std::fprintf(stderr, "test_army_general: %d failures\n", failures);
		return 1;
	}
	std::printf("test_army_general: ok\n");
	return 0;
}
