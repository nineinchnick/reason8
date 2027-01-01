/* Tests of the unified player's parts that need no engine: the manifest and the graph
 * (UnifiedModel.h) against vectors PyTorch gave for the same graph, what the player knows
 * and the network's inputs made of it (UnifiedState.h), and its answers read as a gesture
 * (UnifiedDecision.h). test_unified_orders.cpp has the orders, test_unified_controller.cpp
 * the player in the engine. ai/native/test.sh compiles and runs it:
 *
 *   test_unified_player NETWORK
 *
 * NETWORK is a path without its ending: NETWORK.json is the manifest and
 * NETWORK_vectors.json holds the inputs and answers. tests/models/unified_player/small is
 * the player network with narrow layers and random weights. TEST_UNIFIED_NETWORK makes
 * test.sh run the test on another one too.
 *
 * GPL-2.0-or-later. */

#include "UnifiedDecision.h"
#include "UnifiedModel.h"
#include "UnifiedState.h"

#include "json/json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace reason8;
using namespace reason8::unified;
namespace fs = std::filesystem;

int failures = 0;

bool Expect(bool condition, const char* what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_unified_player.cpp:%d: %s\n", line, what);
		++failures;
	}
	return condition;
}
#define EXPECT(condition) Expect((condition), #condition, __LINE__)

void ExpectNear(double found, double expected, double tolerance, const std::string& what, int line)
{
	if (!(std::abs(found - expected) <= tolerance)) {
		std::fprintf(stderr, "test_unified_player.cpp:%d: %s is %g, not %g\n", line, what.c_str(), found, expected);
		++failures;
	}
}
#define EXPECT_NEAR(found, expected) ExpectNear((found), (expected), 1e-5, #found, __LINE__)

bool Mentions(const std::string& error, const char* text) { return error.find(text) != std::string::npos; }

// ---- the manifest and the graph ------------------------------------------------------

Json::Value ReadDocument(const std::string& path)
{
	Json::Value document;
	std::string error;
	EXPECT(ReadJson(path, document, error));
	return document;
}

void WriteDocument(const fs::path& path, const Json::Value& document) { std::ofstream(path) << document; }

void TestManifest(const std::string& network)
{
	const Json::Value document = ReadDocument(network + ".json");
	Manifest manifest;
	std::string error;
	if (!EXPECT(ManifestReader(document, manifest, error).Read())) {
		std::fprintf(stderr, "%s\n", error.c_str());
		return;
	}
	EXPECT(manifest.UnitDefId("armcom") > 0 && manifest.unitDefs[manifest.UnitDefId("armcom")] == "armcom");
	EXPECT(manifest.UnitDefId("nosuchunit") == 0);
	EXPECT(manifest.MapId(manifest.maps[2]) == 2 && manifest.MapId("another map") == 0);
	EXPECT(manifest.delayEdges.front() == 3 && manifest.distanceEdges.front() == 1200.f);
	EXPECT(manifest.difficulty == DEFAULT_DIFFICULTY);

	const std::pair<const char*, std::function<void(Json::Value&)>> refused[] = {
		{"schema_version", [](Json::Value& changed) { changed["schema_version"] = 5; }},
		{"schema_version", [](Json::Value& changed) { changed["schema_version"] = true; }},
		{"schema_version", [](Json::Value& changed) { changed.removeMember("schema_version"); }},
		{"onnx_sha256", [](Json::Value& changed) { changed.removeMember("onnx_sha256"); }},
		{"onnx_file", [](Json::Value& changed) { changed["onnx_file"] = "../another.onnx"; }},
		{"dims.global_f", [](Json::Value& changed) { changed["dims"]["global_f"] = 39; }},
		{"dims.n_tgt", [](Json::Value& changed) { changed["dims"].removeMember("n_tgt"); }},
		{"action_kinds", [](Json::Value& changed) { std::swap(changed["action_kinds"][0], changed["action_kinds"][1]); }},
		{"action_kinds", [](Json::Value& changed) { changed["action_kinds"].append("DANCE"); }},
		{"delay_edges_frames", [](Json::Value& changed) { changed["delay_edges_frames"][1] = 3; }},
		{"dist_edges_elmos", [](Json::Value& changed) { changed["dist_edges_elmos"][0] = "1200"; }},
		{"maps", [](Json::Value& changed) { changed["maps"] = "Rosetta 1.4.4"; }},
		{"twice", [](Json::Value& changed) { changed["unit_defs"][2] = changed["unit_defs"][1]; }},
		{"delay_edges_frames", [](Json::Value& changed) { changed["delay_edges_frames"].append(2000000000); }},
		{"dist_edges_elmos", [](Json::Value& changed) { changed["dist_edges_elmos"].append(1e39); }},
		{"dist_edges_elmos", [](Json::Value& changed) { changed["dist_edges_elmos"].append(200000.0); }},
		{"dist_edges_elmos", [](Json::Value& changed) { changed["dist_edges_elmos"].append(true); }},
		{"cap_1s", [](Json::Value& changed) { changed["difficulty_default"]["cap_1s"] = 9; }},
		{"cap_1s", [](Json::Value& changed) { changed["difficulty_default"]["cap_1s"] = 0; }},
		{"cap_1s", [](Json::Value& changed) { changed["difficulty_default"]["cap_1s"] = true; }},
		{"cap_5m", [](Json::Value& changed) { changed["difficulty_default"]["cap_5m"] = 319; }},
		{"name", [](Json::Value& changed) { changed["difficulty_default"]["name"] = "calm"; }},
		{"name", [](Json::Value& changed) { changed["difficulty_default"]["name"] = 30; }},
		{"skill_input", [](Json::Value& changed) { changed["difficulty_default"]["skill_input"] = 1e39; }},
		{"cap_60s", [](Json::Value& changed) { changed["difficulty_default"]["cap_60s"] = 68.5; }},
		{"sampling_temperature", [](Json::Value& changed) { changed["difficulty_default"]["sampling_temperature"] = 0; }},
		{"routine_attention_cost", [](Json::Value& changed) { changed["difficulty_default"]["routine_attention_cost"] = 0.5; }},
	};
	for (const auto& [named, change] : refused) {
		Json::Value changed = document;
		change(changed);
		error.clear();
		if (!EXPECT(!ManifestReader(changed, manifest, error).Read()) || !EXPECT(Mentions(error, named))) {
			std::fprintf(stderr, "  %s: %s\n", named, error.c_str());
		}
	}
}

/* A manifest names one of ADR 0004's bands and can ask for less than it allows. */
void TestDifficulty(const std::string& network)
{
	const Json::Value document = ReadDocument(network + ".json");
	const auto read = [&document](const Json::Value& asked) {
		Json::Value changed = document;
		changed["difficulty_default"] = asked;
		Manifest manifest;
		std::string error;
		EXPECT(ManifestReader(changed, manifest, error).Read());
		return manifest.difficulty;
	};
	EXPECT(read(Json::Value()) == DEFAULT_DIFFICULTY);
	EXPECT(DEFAULT_DIFFICULTY.band == "30-40" && FindDifficulty("30-40") == nullptr);
	for (const Difficulty& band : DIFFICULTIES) {
		Json::Value asked;
		asked["name"] = std::string(band.name);
		EXPECT(read(asked) == band);
		const ActionCounter counter(WindowsOf(band));
		EXPECT(counter.Fits(0) && FramesPerClick(band) * band.capPerSecond >= FRAMES_PER_SECOND);
	}

	Json::Value slower;
	slower["name"] = "band_10_20";
	slower["skill_input"] = 12.0;
	slower["cap_60s"] = 40;
	Difficulty expected = *FindDifficulty("band_10_20");
	expected.skillInput = 12.f;
	expected.capPerMinute = 40;
	EXPECT(read(slower) == expected);
}

/* A graph other than the one the manifest was written for is refused. */
void TestGraphHash(const std::string& network)
{
	const fs::path folder = fs::temp_directory_path() / ("test_unified_player_" + std::to_string(std::random_device{}()));
	fs::create_directories(folder);
	Json::Value document = ReadDocument(network + ".json");
	const std::string graph = document["onnx_file"].asString();
	fs::copy_file(fs::path(network).parent_path() / graph, folder / graph);
	const std::string path = (folder / "player.json").string();
	std::string error;
	WriteDocument(path, document);
	EXPECT(UnifiedModel().Load(path, error));

	std::string sha256 = document["onnx_sha256"].asString();
	sha256[0] = sha256[0] == '0' ? '1' : '0';
	document["onnx_sha256"] = sha256;
	WriteDocument(path, document);
	EXPECT(!UnifiedModel().Load(path, error) && Mentions(error, "SHA-256"));

	document = ReadDocument(network + ".json");
	WriteDocument(path, document);
	std::ofstream(folder / graph, std::ios::app | std::ios::binary) << '\0';
	EXPECT(!UnifiedModel().Load(path, error) && Mentions(error, "SHA-256"));
	fs::remove(folder / graph);
	EXPECT(!UnifiedModel().Load(path, error));
	fs::remove_all(folder);
}

template <typename Number>
void Flatten(const Json::Value& value, std::vector<Number>& flat)
{
	if (!value.isArray()) {
		flat.push_back(static_cast<Number>(value.asDouble()));
		return;
	}
	for (const Json::Value& item : value) {
		Flatten(item, flat);
	}
}

template <typename Number>
std::vector<Number> Flattened(const Json::Value& value)
{
	std::vector<Number> flat;
	Flatten(value, flat);
	return flat;
}

Inputs InputsOf(const Json::Value& vector)
{
	Inputs inputs;
	const auto read = [&vector]<typename Number>(const char* key, std::vector<Number>& values) {
		std::vector<Number> flat = Flattened<Number>(vector[key]);
		EXPECT(flat.size() == values.size());
		values = std::move(flat);
	};
	read("global_x", inputs.globals);
	read("minimap", inputs.minimap);
	read("vp_grid", inputs.vpGrid);
	read("mem", inputs.memory);
	read("own_feat", inputs.ownFeatures);
	read("own_def", inputs.ownDefs);
	read("tgt_feat", inputs.targetFeatures);
	read("tgt_def", inputs.targetDefs);
	inputs.chosenSeed = vector.isMember("chosen_seed") ? vector["chosen_seed"].asInt64() : -1;
	if (vector.isMember("chosen_sel")) {
		read("chosen_sel", inputs.chosenSelection);
	} else {
		std::ranges::fill(inputs.chosenSelection, -1.f);
	}
	inputs.chosenAction = vector.isMember("chosen_act") ? vector["chosen_act"].asInt64() : -1;
	inputs.chosenBuilt = vector.isMember("chosen_built") ? vector["chosen_built"].asInt64() : -1;
	return inputs;
}

/* The answers of ONNX Runtime here are PyTorch's for the same inputs. */
void TestParity(const UnifiedModel& model, const std::string& network)
{
	const std::pair<const char*, std::vector<float> Outputs::*> answers[] = {
		{"delay_logits", &Outputs::delay},
		{"cam_jump_logit", &Outputs::cameraJump},
		{"cam_cell_logits", &Outputs::cameraCell},
		{"cam_dist_logits", &Outputs::cameraDistance},
		{"keep_sel_logit", &Outputs::keepSelection},
		{"seed_logits", &Outputs::seed},
		{"sel_logits", &Outputs::selection},
		{"act_logits", &Outputs::action},
		{"shift_logit", &Outputs::shift},
		{"built_logits", &Outputs::built},
		{"tbldg_logits", &Outputs::targetBuilding},
		{"pt1", &Outputs::point},
		{"pt2", &Outputs::secondPoint},
		{"log_r", &Outputs::logRadius},
		{"tgt_logits", &Outputs::target},
		{"pt1_grid_logits", &Outputs::pointGrid},
		{"pt1_cell_off", &Outputs::pointOffset},
	};
	const Json::Value vectors = ReadDocument(network + "_vectors.json");
	EXPECT(vectors.size() >= 3);
	for (const Json::Value& vector : vectors) {
		Outputs outputs;
		std::string error;
		if (!EXPECT(model.Run(InputsOf(vector), outputs, error))) {
			std::fprintf(stderr, "%s\n", error.c_str());
			return;
		}
		const Json::Value& expected = vector["expected"];
		const auto likeliest = [](const std::vector<float>& scores) { return static_cast<int>(Likeliest(scores)); };
		EXPECT(likeliest(outputs.delay) == expected["delay_argmax"].asInt());
		EXPECT(likeliest(outputs.cameraCell) == expected["cam_cell_argmax"].asInt());
		EXPECT(likeliest(outputs.seed) == expected["seed_argmax"].asInt());
		EXPECT(likeliest(outputs.action) == expected["act_argmax"].asInt());
		EXPECT(likeliest(outputs.built) == expected["built_argmax"].asInt());
		EXPECT_NEAR(outputs.point[0], expected["pt1"][0].asDouble());
		EXPECT_NEAR(outputs.point[1], expected["pt1"][1].asDouble());
		EXPECT_NEAR(outputs.logRadius[0], expected["log_r"].asDouble());
		if (!expected.isMember("outputs")) {
			continue;
		}
		for (const auto& [name, values] : answers) {
			const std::vector<float> wanted = Flattened<float>(expected["outputs"][name]);
			const std::vector<float>& found = outputs.*values;
			if (!EXPECT(found.size() == wanted.size())) {
				continue;
			}
			for (std::size_t index = 0; index < wanted.size(); ++index) {
				const double tolerance = 1e-4 * std::max(1.f, std::abs(wanted[index]));
				ExpectNear(found[index], wanted[index], tolerance, name + ("[" + std::to_string(index) + "]"), __LINE__);
			}
		}
	}
}

void TestLatency(const UnifiedModel& model, const std::string& network)
{
	const Json::Value vectors = ReadDocument(network + "_vectors.json");
	const Inputs inputs = InputsOf(vectors[0]);
	Outputs outputs;
	std::string error;
	std::vector<double> times;
	for (int run = 0; run < 100; ++run) {
		const auto start = std::chrono::steady_clock::now();
		EXPECT(model.Run(inputs, outputs, error));
		times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
	}
	std::ranges::sort(times);
	std::printf("one run of the network on one thread: median %.2f ms, slowest %.2f ms\n", times[50], times.back());
	// The median: another program can take the processor from a single run.
	EXPECT(times[50] < 15.0);
}

// ---- a small game --------------------------------------------------------------------

enum Type { COMMANDER = 101, BOT_LAB, SOLAR, PAWN, BUILDER, TURRET, REZBOT, ADVANCED_LAB, ADVANCED_BOT, PEEPER, ROCKO, GANTRY, TITAN };

const std::vector<std::string> VOCABULARY
	= {"<UNK>", "armcom", "armlab", "armsolar", "armpw", "armck", "armnanotc", "armrectr", "armalab", "armzeus", "armpeep", "armrock"};

UnitBook TestBook()
{
	const std::vector<UnitType> types = {
		{COMMANDER, "armcom", false, 300.f, {BOT_LAB, SOLAR}},
		{BOT_LAB, "armlab", true, 100.f, {PAWN, BUILDER}},
		{SOLAR, "armsolar", true, 0.f, {}},
		{PAWN, "armpw", false, 0.f, {}},
		{BUILDER, "armck", false, 80.f, {BOT_LAB, SOLAR, ADVANCED_LAB}},
		{TURRET, "armnanotc", true, 200.f, {}},
		{REZBOT, "armrectr", false, 200.f, {}},
		{ADVANCED_LAB, "armalab", true, 300.f, {ADVANCED_BOT}},
		{ADVANCED_BOT, "armzeus", false, 0.f, {}},
		{PEEPER, "armpeep", false, 0.f, {}},
		{ROCKO, "armrock", false, 0.f, {}},
		{GANTRY, "armshltx", true, 600.f, {TITAN}},
		{TITAN, "armbanth", false, 0.f, {}},
	};
	std::unordered_map<std::string, int> ids;
	for (std::size_t id = 1; id < VOCABULARY.size(); ++id) {
		ids[VOCABULARY[id]] = static_cast<int>(id);
	}
	return UnitBook(types, ids);
}

constexpr int TEAM = 3;
constexpr int ALLY = 4;
constexpr int ENEMY = 9;
const MapInfo MAP = {.width = 12000.f, .height = 6000.f, .id = 1};

SeenUnit Unit(int id, int type, Point place) { return {.id = id, .type = type, .team = TEAM, .place = place}; }

struct Game {
	UnitBook book = TestBook();
	PlayerState state{MAP, book, 35.f};
	Board board;
	Inputs inputs;

	Slots Look(const Camera& view)
	{
		state.FillOverview(board, inputs);
		return state.FillCloseUp(board, view, inputs);
	}
	Slots Look() { return Look(state.LastCamera()); }

	void Do(int frame, ActionKind action, std::vector<int> units, Point point = {})
	{
		state.FillOverview(board, inputs);
		state.Remember({.frame = frame, .action = action, .camera = state.LastCamera(), .selection = std::move(units),
						   .point = point},
			board, inputs);
	}

	float Own(int slot, int feature) const { return inputs.ownFeatures[slot * OWN_FEATURES + feature]; }
	float Target(int slot, int feature) const { return inputs.targetFeatures[slot * TARGET_FEATURES + feature]; }
	float Memory(int step, int feature) const { return inputs.memory[step * MEMORY_FEATURES + feature]; }
};

// ---- unit types and the camera -------------------------------------------------------

void TestUnitBook()
{
	const UnitBook book = TestBook();
	const std::tuple<int, Role, int> expected[] = {
		{COMMANDER, Role::COMMANDER, 1},
		{BOT_LAB, Role::FACTORY, 1},
		{SOLAR, Role::STRUCTURE, 1},
		{PAWN, Role::ARMY, 1},
		{BUILDER, Role::BUILDER, 1},
		{TURRET, Role::BUILDER, 1},
		{REZBOT, Role::RESURRECTOR, 1},
		{ADVANCED_LAB, Role::FACTORY, 1},
		{ADVANCED_BOT, Role::ARMY, 2},
		{PEEPER, Role::AIRCRAFT, 1},
		{ROCKO, Role::ARTILLERY, 1},
		{GANTRY, Role::FACTORY, 3},
		{TITAN, Role::ARMY, 3},
	};
	for (const auto& [type, role, tier] : expected) {
		if (!EXPECT(book.Of(type).role == role && book.Of(type).tier == tier)) {
			std::fprintf(stderr, "  %s: role %d, tier %d\n", book.Of(type).name.c_str(), static_cast<int>(book.Of(type).role),
				book.Of(type).tier);
		}
	}
	EXPECT(book.Of(ADVANCED_LAB).isTierTwoFactory && !book.Of(BOT_LAB).isTierTwoFactory);
	EXPECT(book.Of(TURRET).isTurret && book.Of(TURRET).IsSelectable() && !book.Of(SOLAR).IsSelectable());
	EXPECT(book.Of(TITAN).vocabularyId == 0 && book.Of(PAWN).vocabularyId == 4);
	EXPECT(book.TypeOf(4) == PAWN && !book.TypeOf(0) && !book.TypeOf(99));
	EXPECT(book.Of(-1).vocabularyId == 0);
}

/* Against `screen_coords` of the samples. */
void TestProjection()
{
	const auto check = [](const Camera& camera, Point point, double across, double up, double depth) {
		const OnScreen seen = Project(camera, point);
		ExpectNear(seen.across, across, 1e-4, "across", __LINE__);
		ExpectNear(seen.up, up, 1e-4, "up", __LINE__);
		ExpectNear(seen.depth, depth, 0.01, "depth", __LINE__);
	};
	Camera camera;
	camera.place = {4000.f, 4000.f};
	camera.height = 100.f;
	check(camera, {4000.f, 4000.f}, 0.0, 0.0, 3000.0);
	check(camera, {5500.f, 3500.f}, 1.114547, 0.322109, 3249.141938);
	check(camera, {4000.f, 6500.f}, 0.0, -2.982911, 1754.29031);
	EXPECT(Shows(camera, {5500.f, 3500.f}) && !Shows(camera, {4000.f, 6500.f}));
	camera.distance = 9000.f;
	EXPECT(Shows(camera, {4000.f, 6500.f}));

	Camera free;
	free.place = {4000.f, 4000.f};
	free.height = 2500.f;
	free.direction = {0.3f, -0.8f, 0.2f};
	free.fieldOfView = 60.f;
	free.mode = 0;
	check(free, {4600.f, 4900.f}, 0.267925, -0.075315, 2689.469604);
}

// ---- the inputs ----------------------------------------------------------------------

void TestOverview()
{
	Game game;
	game.board.frame = 9000;
	game.board.economy = {.metal = {500.f, 1000.f, 20.f, 30.f, 0.f}, .energy = {2000.f, 4000.f, 400.f, 300.f, 5.f}, .wind = 10.f};
	game.board.own = {Unit(1, COMMANDER, {6100.f, 3100.f}), Unit(2, ADVANCED_LAB, {6200.f, 3200.f}),
		Unit(3, BUILDER, {100.f, 100.f}), Unit(4, PAWN, {100.f, 200.f}), Unit(5, PAWN, {200.f, 100.f}),
		Unit(6, PEEPER, {11999.f, 5999.f})};
	game.board.allies = {{.id = 20, .type = PAWN, .team = ALLY, .place = {1500.f, 700.f}}};
	game.board.enemies = {{.id = 30, .type = ADVANCED_BOT, .team = ENEMY, .place = {6100.f, 100.f}},
		{.id = 31, .type = SOLAR, .team = ENEMY, .place = {6100.f, 100.f}}};
	game.board.features = {{.id = 40, .place = {3100.f, 100.f}, .metal = 99.f}};
	game.board.freeMetalSpots = {{1500.f, 700.f}, {1520.f, 720.f}};
	game.state.Hit(8880, 4, PAWN, {100.f, 200.f});
	game.state.EnemySpotted(8700, TITAN, {6100.f, 100.f});
	game.state.TeammatePinged(8700, {3100.f, 3100.f});
	game.state.FillOverview(game.board, game.inputs);

	const auto global = [&game](int feature) { return game.inputs.globals[feature]; };
	const auto minimap = [&game](int row, int column, int channel) { return game.inputs.Minimap(row * GRID + column, channel); };
	EXPECT_NEAR(global(0), 0.0);  // no gesture yet: the clock is the last one's
	EXPECT_NEAR(global(1), std::log(501.0) / 10.0);
	EXPECT_NEAR(global(2), 0.5);
	EXPECT_NEAR(global(8), std::log(401.0) / 9.0);
	EXPECT_NEAR(global(11), 0.4);
	EXPECT_NEAR(global(12), 0.7);
	EXPECT(global(15) == 0.f && global(16) == 1.f && global(17) == 0.f);
	EXPECT_NEAR(global(18), 6100.0 / 12000.0);  // camera opens on the commander
	EXPECT(global(23) == 0.f && global(24) == 0.f);  // the lab is built by tier one
	EXPECT(global(25) == 1.f && global(26) == 0.f);
	EXPECT(global(28) == 1.f);  // hit 4 seconds ago
	EXPECT_NEAR(global(29), std::exp(-0.5));
	EXPECT(global(30) == 0.f);
	EXPECT_NEAR(global(31), std::exp(-1.0));
	EXPECT_NEAR(global(32), std::log(2.0) / 4.0);
	EXPECT_NEAR(global(34), std::log(3.0) / 5.0);
	EXPECT_NEAR(global(35), std::log(2.0) / 5.0);
	EXPECT_NEAR(global(36), std::log(2.0) / 3.0);
	EXPECT(global(37) == 1.f && global(38) == 1.f && global(39) == 1.f);

	EXPECT_NEAR(minimap(0, 0, 0), std::log(3.0));
	EXPECT_NEAR(minimap(0, 0, 2), std::log(2.0));
	EXPECT_NEAR(minimap(6, 6, 0), std::log(2.0));  // a commander counts as army on the minimap
	EXPECT_NEAR(minimap(6, 6, 1), std::log(2.0));
	EXPECT_NEAR(minimap(11, 11, 3), std::log(2.0));
	EXPECT_NEAR(minimap(1, 1, 4), std::log(2.0));
	EXPECT_NEAR(minimap(0, 6, 5), std::log(2.0));
	EXPECT_NEAR(minimap(0, 6, 6), std::log(2.0));
	EXPECT_NEAR(minimap(0, 3, 8), std::log(100.0));
	EXPECT(minimap(6, 6, 9) == 1.f);
	EXPECT_NEAR(minimap(0, 0, 10), std::exp(-0.5));
	EXPECT_NEAR(minimap(0, 6, 12), 1.5 * std::exp(-1.25));
	EXPECT_NEAR(minimap(6, 3, 13), std::exp(-1.0));
	EXPECT_NEAR(minimap(1, 1, 14), std::log(3.0));
}

/* An enemy on radar alone: a dot at a place, with no type and no health. */
void TestFogOfWar()
{
	Game game;
	const Point place = {6100.f, 3100.f};
	game.board.blips = {{.id = 30, .place = place}};
	const Slots slots = game.Look();
	EXPECT(game.inputs.Minimap(MAP.Cell(place), 7) > 0.f);
	EXPECT(game.inputs.Minimap(MAP.Cell(place), 5) == 0.f && game.inputs.Minimap(MAP.Cell(place), 6) == 0.f);
	EXPECT(game.inputs.globals[25] == 0.f);  // no tier is known of it
	if (EXPECT(slots.targets.size() == 1)) {
		EXPECT(slots.targets[0].kind == TargetKind::BLIP && slots.targets[0].id == 30 && slots.targets[0].type == 0);
		EXPECT(game.inputs.targetDefs[0] == 0);
		const float expected[] = {place.x / MAP.width, place.z / MAP.height, 0.05f, 0.05f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f};
		for (int feature = 0; feature < TARGET_FEATURES; ++feature) {
			ExpectNear(game.Target(0, feature), expected[feature], 1e-5, "blip feature " + std::to_string(feature), __LINE__);
		}
	}

	// free metal spot target slot: only on-screen spots enter detailed targets
	game.board.blips.clear();
	game.board.freeMetalSpots = {place, {6100.f, 5200.f}};  // second is within 2800 elmos, off-screen
	const Slots spotSlots = game.Look();
	if (EXPECT(spotSlots.targets.size() == 1)) {
		EXPECT(spotSlots.targets[0].kind == TargetKind::METAL_SPOT && spotSlots.targets[0].id == 0
			&& game.Target(0, 13) == 1.f && game.Target(0, 14) == 1.f);
	}
	game.board.freeMetalSpots.clear();

	// healthy own and allied mobile targets also respect viewport visibility
	game.board.own = {
		{.id = 70, .type = PAWN, .team = 0, .place = place, .health = 1.f},
		{.id = 71, .type = PAWN, .team = 0, .place = {6100.f, 5200.f}, .health = 1.f},
	};
	game.board.allies = {
		{.id = 80, .type = PAWN, .team = 1, .place = place, .health = 1.f},
		{.id = 81, .type = PAWN, .team = 1, .place = {6100.f, 5200.f}, .health = 1.f},
	};
	const Slots mobileSlots = game.Look();
	if (EXPECT(mobileSlots.targets.size() == 2)) {
		EXPECT(mobileSlots.targets[0].id == 70 && mobileSlots.targets[1].id == 80);
	}
	game.board.own.clear();
	game.board.allies.clear();

	// the same enemy in sight
	game.board.blips.clear();
	game.board.enemies = {{.id = 30, .type = PAWN, .team = ENEMY, .place = place, .health = 0.505f}};
	EXPECT(game.Look().targets.front().kind == TargetKind::ENEMY);
	EXPECT(game.inputs.targetDefs[0] == 4 && game.Target(0, 7) == 1.f && game.Target(0, 8) == 0.f);
	EXPECT_NEAR(game.Target(0, 4), 0.5);  // whole percents, as the samples have them
}

void TestOwnUnits()
{
	Game game;
	game.board.frame = 1000;
	SeenUnit hurt = Unit(4, PAWN, {6000.f, 3000.f});
	hurt.health = 0.4f;
	SeenUnit frame = Unit(5, BOT_LAB, {6000.f, 3200.f});
	frame.health = 0.2f;
	frame.built = 0.2f;
	SeenUnit solar = Unit(6, SOLAR, {6000.f, 3000.f});
	solar.health = 0.3f;
	game.board.own = {Unit(3, PAWN, {100.f, 100.f}), hurt, frame, solar, Unit(7, COMMANDER, {6000.f, 3000.f})};
	game.state.Hit(990, 4, PAWN, hurt.place);
	const Slots slots = game.Look();
	// idle commander 3.2 + shown 3 + idleEco 1; unfinished factory 3.8 + shown 3 - 200 / 6000; hurt army 3 + 2; far army; no solar
	EXPECT((slots.units == std::vector<int>{7, 5, 4, 3}));
	EXPECT((game.inputs.ownDefs[0] == 1 && game.inputs.ownDefs[1] == 2 && game.inputs.ownDefs[4] == 0));
	EXPECT(game.Own(0, 7) == 1.f && game.Own(0, 15) == 1.f && game.Own(0, 19) == 1.f
		&& game.Own(1, 7) == 0.f && game.Own(1, 14) == 1.f && game.Own(1, 19) == 0.f);
	EXPECT_NEAR(game.Own(2, 5), 0.4);
	EXPECT(game.Own(2, 4) == 1.f && game.Own(2, 6) == 1.f && game.Own(2, 18) == 1.f && game.Own(2, 17) == 0.f);
	EXPECT(game.Own(3, 4) == 0.f && game.Own(3, 6) == 0.f && game.Own(3, 22) == 1.f && game.Own(4, 22) == 0.f);
	// hurt units, buildings, and healthy mobile own units are targets; finished buildings stay unhurt
	std::vector<int> targets;
	for (const Target& target : slots.targets) {
		targets.push_back(target.id);
	}
	EXPECT((targets == std::vector<int>{4, 5, 6, 7}));
	EXPECT_NEAR(game.Target(2, 4), 1.0);
	EXPECT_NEAR(game.Target(1, 4), 0.2);
}

/* A new unit with the id of a dead one, or one that comes back from another team, has
 * none of the old one's past. */
void TestUnitIds()
{
	Game game;
	game.board.frame = 1000;
	game.board.own = {Unit(4, PAWN, {6000.f, 3000.f}), Unit(5, PAWN, {6000.f, 3000.f})};
	game.state.Hit(990, 4, PAWN, {6000.f, 3000.f});
	game.Do(1000, ActionKind::MOVE, {4, 5});
	Slots slots = game.Look();
	EXPECT(game.Own(0, 8) == 1.f && game.Own(1, 8) == 1.f && game.Own(0, 6) == 1.f && game.Own(0, 10) > 0.9f);
	game.state.Forget(4);
	slots = game.Look();
	EXPECT((slots.units == std::vector<int>{5, 4}));
	EXPECT(game.Own(0, 8) == 1.f);
	EXPECT(game.Own(1, 6) == 0.f && game.Own(1, 8) == 0.f && game.Own(1, 10) == 0.f);
	EXPECT(!game.state.LastSelection().contains(4) && game.state.LastSelection().contains(5));
}

/* The memory of a gesture is there from the next one on, the oldest goes first. */
void TestMemory()
{
	Game game;
	game.board.frame = 300;
	game.board.own = {Unit(4, PAWN, {6000.f, 3000.f}), Unit(5, BUILDER, {6000.f, 3000.f})};
	game.state.Hit(299, 4, PAWN, {6000.f, 3000.f});
	game.Look();
	EXPECT(std::ranges::all_of(game.inputs.memory, [](float value) { return value == 0.f; }));
	game.Do(300, ActionKind::MOVE, {4, 5}, {3000.f, 1500.f});
	EXPECT(std::ranges::all_of(game.inputs.memory, [](float value) { return value == 0.f; }));
	game.Look();
	const int last = MEMORY_STEPS - 1;
	EXPECT(game.Memory(last - 1, 20) == 0.f && game.Memory(last, 20) == 1.f);
	EXPECT_NEAR(game.Memory(last, 0), std::log(301.0) / 7.0);
	EXPECT_NEAR(game.Memory(last, 5), 0.25);
	EXPECT_NEAR(game.Memory(last, 6), 0.25);
	EXPECT(game.Memory(last, 7) == 0.f && game.Memory(last, 8) == 1.f);
	EXPECT(game.Memory(last, 9) == 1.f);  // a move of a unit just hit is a retreat
	EXPECT_NEAR(game.Memory(last, 11), std::log(3.0) / 5.0);
	EXPECT_NEAR(game.Memory(last, 17), 1.0 / 7.0);  // armck comes before armpw
	EXPECT_NEAR(game.inputs.globals[0], 300.0 / 54000.0);
	EXPECT_NEAR(game.inputs.globals[27], std::log(301.0) / 7.0);

	for (int gesture = 0; gesture < MEMORY_STEPS; ++gesture) {
		EXPECT(game.Memory(last - gesture, 1) == 0.f);  // MOVE is the first action
		game.Do(301 + gesture, ActionKind::STOP, {5});
		game.Look();
	}
	for (int step = 0; step < MEMORY_STEPS; ++step) {
		EXPECT_NEAR(game.Memory(step, 1), static_cast<double>(ActionKind::STOP) / ACTION_KINDS);
	}
	// a target or a stop has no place: the middle stands for none
	EXPECT_NEAR(game.Memory(last, 5), 0.5);
}

/* Of equal things the ones with the lowest ids get the slots, in whatever order the
 * engine lists them. */
void TestEqualPriorities()
{
	Game game;
	for (int id = 100; id >= 1; --id) {
		game.board.own.push_back(Unit(id, PAWN, {6000.f, 3000.f}));
		game.board.features.push_back({.id = 1000 + id, .place = {6000.f, 3000.f}, .metal = 50.f});
	}
	const Slots slots = game.Look();
	std::vector<int> lowest(OWN_SLOTS);
	std::iota(lowest.begin(), lowest.end(), 1);
	EXPECT(slots.units == lowest);
	std::vector<int> features;
	for (const reason8::unified::Target& target : slots.targets) {
		if (target.kind == TargetKind::FEATURE) {
			features.push_back(target.id);
		}
	}
	EXPECT(!features.empty() && features.front() == 1001 && std::ranges::is_sorted(features));
}

/* The network answers a slot of 64; the player's units of one kind on the screen can be more. */
void TestMoreUnitsThanSlots()
{
	Game game;
	for (int id = 1; id <= 100; ++id) {
		game.board.own.push_back(Unit(id, PAWN, {6000.f + id, 3000.f}));
	}
	const Slots slots = game.Look();
	// camera opens on the mean (x=6050.5), so slots fill outwards from the center
	EXPECT(slots.units.size() == OWN_SLOTS && slots.units.front() == 50);
	EXPECT(game.Own(OWN_SLOTS - 1, 22) == 1.f);
}

// ---- the answers ---------------------------------------------------------------------

Outputs NoAnswers()
{
	Outputs outputs;
	outputs.delay.assign(16, 0.f);
	outputs.cameraJump = {-100.f};
	outputs.cameraCell.assign(GRID * GRID, 0.f);
	outputs.cameraDistance.assign(8, 0.f);
	outputs.keepSelection = {-1.f};
	outputs.seed.assign(OWN_SLOTS, 0.f);
	outputs.selection.assign(OWN_SLOTS, -1.f);
	outputs.action.assign(ACTION_KINDS, 0.f);
	outputs.shift = {-1.f};
	outputs.built.assign(VOCABULARY.size(), 0.f);
	outputs.targetBuilding.assign(VOCABULARY.size(), 0.f);
	outputs.point = {0.5f, 0.5f};
	outputs.secondPoint = {0.5f, 0.5f};
	outputs.logRadius = {0.f};
	outputs.target.assign(TARGET_SLOTS, -10000.f);
	return outputs;
}

Decision ReadDecision(const Game& game, const Outputs& outputs, const Slots& slots, const Camera& view)
{
	return DecisionReader(outputs, slots, game.board, game.state, game.book, view).Read();
}

void TestEveryAction()
{
	Game game;
	game.board.own = {Unit(4, PAWN, {6000.f, 3000.f})};
	const Slots slots = game.Look();
	for (int action = 0; action < ACTION_KINDS; ++action) {
		Outputs outputs = NoAnswers();
		outputs.action[action] = 1.f;
		outputs.point = {0.25f, 0.75f};
		outputs.logRadius = {std::log(0.5f)};
		outputs.shift = {static_cast<float>(action % 2) - 0.5f};
		const Decision decision = ReadDecision(game, outputs, slots, game.state.LastCamera());
		EXPECT(static_cast<int>(decision.action) == action && decision.shift == (action % 2 == 1));
		EXPECT_NEAR(decision.point.x, 3000.0);
		EXPECT_NEAR(decision.point.z, 4500.0);
		ExpectNear(decision.radius, 500.0, 0.01, "radius", __LINE__);
		// a ping is a click on the map with nothing selected
		EXPECT(decision.units == (decision.action == ActionKind::PING ? std::vector<int>{} : std::vector<int>{4}));
	}
	Outputs outputs = NoAnswers();
	outputs.point = {1.2f, -0.1f};
	outputs.logRadius = {50.f};
	const Decision decision = ReadDecision(game, outputs, slots, game.state.LastCamera());
	EXPECT(decision.point.x == MAP.width && decision.point.z == 0.f);
	EXPECT(decision.radius <= 1.001f * std::hypot(MAP.width, MAP.height));
}

void TestSelection()
{
	Game game;
	const Point here = {6000.f, 3000.f};
	game.board.own = {Unit(1, PAWN, here), Unit(2, BUILDER, here), Unit(3, PAWN, here), Unit(4, PAWN, {100.f, 100.f}),
		Unit(5, SOLAR, here)};
	Slots slots = game.Look();
	const auto slotOf = [&slots](int unit) { return std::ranges::find(slots.units, unit) - slots.units.begin(); };
	const Camera view = game.state.LastCamera();

	Outputs outputs = NoAnswers();
	outputs.selection[slotOf(1)] = outputs.selection[slotOf(2)] = 1.f;
	EXPECT((ReadDecision(game, outputs, slots, view).units == std::vector<int>{2, 1}));  // by slot, a builder's is first

	// no unit is over a half: the seed alone, never an empty slot
	outputs = NoAnswers();
	outputs.seed[slotOf(3)] = 1.f;
	outputs.seed[slots.units.size()] = 2.f;
	EXPECT((ReadDecision(game, outputs, slots, view).units == std::vector<int>{3}));

	outputs.keepSelection = {1.f};
	EXPECT(!ReadDecision(game, outputs, slots, view).keepsSelection);  // nothing was selected before
	game.Do(10, ActionKind::MOVE, {2, 4});
	slots = game.Look();
	Decision decision = ReadDecision(game, outputs, slots, view);
	EXPECT(decision.keepsSelection && (decision.units == std::vector<int>{2, 4}));
	game.state.Forget(2);
	game.board.own.erase(game.board.own.begin() + 1);
	slots = game.Look();
	EXPECT((ReadDecision(game, outputs, slots, view).units == std::vector<int>{4}));
}

/* A double click takes every unit of its kind on the screen, also those the network had no
 * slot for, and none off the screen or of another kind. */
void TestAllOfAKindOnTheScreen()
{
	Game game;
	const Point here = {6000.f, 3000.f};
	std::vector<int> shown;
	for (int id = 1; id <= 90; ++id) {
		game.board.own.push_back(Unit(id, PAWN, here));
		shown.push_back(id);
	}
	game.board.own.push_back(Unit(200, PAWN, {100.f, 100.f}));
	game.board.own.push_back(Unit(201, COMMANDER, here));
	const Slots slots = game.Look();
	const Camera view = game.state.LastCamera();
	Outputs outputs = NoAnswers();
	std::size_t asked = 0;
	for (std::size_t slot = 0; slot < slots.units.size(); ++slot) {
		const bool isPawn = slots.units[slot] <= 90;
		outputs.selection[slot] = isPawn ? 1.f : -1.f;
		asked += isPawn;
	}
	EXPECT(asked == 63);
	EXPECT(ReadDecision(game, outputs, slots, view).units == shown);

	// one of them left out is a choice of units, not a double click
	const std::size_t leftOut = slots.units[0] <= 90 ? 0 : 1;
	outputs.selection[leftOut] = -1.f;
	EXPECT(ReadDecision(game, outputs, slots, view).units.size() == 62);
}

void TestPauses()
{
	const std::vector<int> edges = {3, 6, 10};
	Random random(1);
	const std::vector<float> second = {-100.f, 0.f, -100.f, -100.f};
	bool sawFirst = false;
	bool sawLast = false;
	for (int draw = 0; draw < 300; ++draw) {
		const int pause = DrawPause(second, edges, 0.85f, 0, random);
		EXPECT(pause >= 4 && pause <= 6);
		sawFirst |= pause == 4;
		sawLast |= pause == 6;
		EXPECT(DrawPause(second, edges, 0.85f, 5, random) == 6);  // the rest of the same bucket
		EXPECT(DrawPause({{0.f, 0.f, 0.f, 0.f}}, edges, 0.85f, 7, random) > 7);
		EXPECT(DrawPause({{0.f, 0.f, 0.f, 0.f}}, edges, 0.85f, 500, random) == 501);
	}
	EXPECT(sawFirst && sawLast);
}

/* A player whose gesture came to nothing draws another, as often as the network says. */
void TestDrawnAnswers()
{
	Outputs outputs = NoAnswers();
	outputs.action[3] = 1.f;
	outputs.target[0] = 0.f;
	outputs.target[1] = 1.f;
	Random random(1);
	int likeliest = 0;
	int others = 0;
	constexpr int draws = 20000;
	for (int draw = 0; draw < draws; ++draw) {
		Outputs drawn = outputs;
		likeliest += DrawAction(drawn.action, 0.5f, random) == static_cast<ActionKind>(3);
		DrawAnswers(drawn, 0.5f, random);
		others += Likeliest(drawn.target) == 0;
		EXPECT(Likeliest(drawn.target) < 2 && drawn.target[2] < IMPOSSIBLE);
		EXPECT(drawn.point == outputs.point && drawn.selection == outputs.selection);
	}
	const double share = std::exp(1.0 / 0.5);
	ExpectNear(likeliest / static_cast<double>(draws), share / (share + ACTION_KINDS - 1), 0.02, "action", __LINE__);
	ExpectNear(others / static_cast<double>(draws), 1.0 / (share + 1.0), 0.02, "target", __LINE__);
}

/* Beside and behind the camera there is no screen to be on, and no division by zero. */
void TestBesideTheCamera()
{
	Camera camera;
	camera.place = {4000.f, 4000.f};
	camera.direction = {0.f, -1.f, 0.f};
	camera.distance = 0.f;
	for (const Point point : {Point{4000.f, 4000.f}, Point{4500.f, 4000.f}}) {
		const OnScreen seen = Project(camera, point);
		EXPECT(std::isfinite(seen.across) && std::isfinite(seen.up) && !Shows(camera, point));
	}
}

void TestCamera()
{
	const std::vector<float> edges = {1200.f, 1800.f, 2400.f};
	EXPECT(DistanceOf(0, edges) == 900.f && DistanceOf(1, edges) == 1500.f && DistanceOf(3, edges) == 2700.f);
	Outputs outputs = NoAnswers();
	outputs.cameraDistance.assign(4, 0.f);
	outputs.cameraCell[13] = 100.f;
	outputs.cameraDistance[2] = 100.f;
	Random random(1);
	const Camera now;
	EXPECT(!DrawCameraJump(outputs, edges, MAP, now, 0.85f, random));
	outputs.cameraJump = {100.f};
	const std::optional<Camera> jump = DrawCameraJump(outputs, edges, MAP, now, 0.85f, random);
	EXPECT(jump && jump->place == (Point{1500.f, 750.f}) && jump->distance == 2100.f && jump->direction == now.direction);
}

/* Viewport occupancy grid only sees on-screen entities, and own units carry idle/queue/repeat state. */
void TestViewportGridAndUnitState()
{
	Game game;
	const Point center = {4000.f, 4000.f};
	// Inside the 1,210-elmo vp_grid half-span (dz = +1,100) yet outside Shows(view, ...).
	const Point offScreen = {4000.f, 5100.f};
	EXPECT(!Shows(game.state.LastCamera(), offScreen));
	SeenUnit idleCom = Unit(1, COMMANDER, center);
	idleCom.queueLen = 0;
	SeenUnit busyBuilder = Unit(2, BUILDER, center);
	busyBuilder.queueLen = 3;
	SeenUnit idleFac = Unit(3, BOT_LAB, center);
	idleFac.queueLen = 0;
	idleFac.isRepeating = false;
	SeenUnit repFac = Unit(4, BOT_LAB, center);
	repFac.queueLen = 2;
	repFac.isRepeating = true;
	game.board.own = {idleCom, busyBuilder, idleFac, repFac, Unit(5, SOLAR, center), Unit(6, SOLAR, offScreen)};
	game.board.allies
		= {{.id = 10, .type = SOLAR, .team = 1, .place = center}, {.id = 11, .type = SOLAR, .team = 1, .place = offScreen}};
	game.board.enemies
		= {{.id = 20, .type = PAWN, .team = 9, .place = center}, {.id = 21, .type = PAWN, .team = 9, .place = offScreen}};
	game.board.freeMetalSpots = {center, offScreen};
	game.board.queuedBuilds = {center, offScreen};
	game.board.features = {{.id = 30, .place = center, .metal = 50.f}, {.id = 31, .place = offScreen, .metal = 50.f}};
	const Slots slots = game.Look();
	// global_x[40] = log1p(1 idle builder/commander) / 4, [41] = log1p(1 idle factory) / 3
	EXPECT_NEAR(game.inputs.globals[40], std::log1p(1.f) / 4.f);
	EXPECT_NEAR(game.inputs.globals[41], std::log1p(1.f) / 3.f);
	const auto slotOf = [&](int id) {
		return static_cast<int>(std::ranges::find(slots.units, id) - slots.units.begin());
	};
	EXPECT(game.Own(slotOf(1), 19) == 1.f && game.Own(slotOf(1), 20) == 0.f && game.Own(slotOf(1), 21) == 0.f);
	EXPECT(game.Own(slotOf(2), 19) == 0.f);
	EXPECT_NEAR(game.Own(slotOf(2), 20), std::log1p(3.f) / 3.f);
	EXPECT(game.Own(slotOf(3), 19) == 1.f && game.Own(slotOf(3), 21) == 0.f);
	EXPECT(game.Own(slotOf(4), 19) == 0.f && game.Own(slotOf(4), 21) == 1.f);
	// Center cell (gx=8, gz=8) has on-screen counts; off-screen entities contribute zero anywhere in vpGrid.
	const int midCell = 8 * VP_GRID + 8;
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 0), std::log1p(4.f));  // 2 labs + 1 solar + 1 queued blueprint (not offScreen)
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 1), std::log1p(1.f));  // 1 ally solar
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 2), std::log1p(2.f));  // commander + builder
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 3), std::log1p(1.f));  // 1 enemy
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 4), std::log1p(1.f));  // 1 free metal spot
	EXPECT_NEAR(game.inputs.VpGrid(midCell, 5), std::log1p(1.f));  // 1 feature
	float totalOther = 0.f;
	for (int cell = 0; cell < VP_GRID * VP_GRID; ++cell) {
		if (cell == midCell) {
			continue;
		}
		for (int ch = 0; ch < VP_CHANNELS; ++ch) {
			totalOther += game.inputs.VpGrid(cell, ch);
		}
	}
	EXPECT(totalOther == 0.f);
}

/* Sampling keep_sel/seed/shift breaks sticky loops, and ViewportPoint maps cells accurately. */
void TestSampledSelectionAndGridPoint()
{
	Game game;
	const Point center = {4000.f, 4000.f};
	game.board.own = {Unit(1, COMMANDER, center), Unit(2, BOT_LAB, center)};
	game.Do(10, ActionKind::MOVE, {1});
	const Slots slots = game.Look();
	const Camera view = game.state.LastCamera();
	Outputs outputs = NoAnswers();
	outputs.keepSelection = {0.2f};  // ~55% prob: deterministic > 0 would stick forever
	outputs.seed[0] = 0.f;
	outputs.seed[1] = 0.f;
	outputs.selection[0] = 1.f;
	outputs.selection[1] = -1.f;
	outputs.pointOffset.assign(VP_OFF_VALUES, 0.5f);
	outputs.pointOffset[(8 * VP_GRID + 8) * 2] = 0.f;
	outputs.pointOffset[(8 * VP_GRID + 8) * 2 + 1] = 0.f;
	Random random(7);
	int kept = 0;
	int switched = 0;
	bool sawDiffers = false;
	for (int i = 0; i < 60; ++i) {
		const SampledSelection sel
			= DecisionReader(outputs, slots, game.board, game.state, game.book, view).SampleSelection(1.f, random);
		kept += sel.keepsSelection;
		switched += !sel.keepsSelection;
		sawDiffers |= sel.needsRecondition;
	}
	EXPECT(kept > 5 && switched > 5 && sawDiffers);
	// Switching to a new selection always reconditions even when matching Pass 1's default slot.
	outputs.keepSelection = {-100.f};
	const SampledSelection switchSel
		= DecisionReader(outputs, slots, game.board, game.state, game.book, view).SampleSelection(0.f, random);
	EXPECT(!switchSel.keepsSelection && switchSel.needsRecondition && !switchSel.needsSeedPass);
	// Sampling a non-default seed inside Pass 1's selected group keeps the whole group without a seed pass;
	// sampling a seed outside Pass 1's group requests a chosen_seed pass, which ExpandSeedSelection expands.
	outputs.seed[0] = 100.f;
	outputs.seed[1] = 100.f;  // defaultSeed = 0; temp=1 draws both 0 and 1
	outputs.selection[0] = 1.f;
	outputs.selection[1] = 1.f;
	bool sawNonDefaultInGroup = false;
	for (int i = 0; i < 40; ++i) {
		const SampledSelection inGroup
			= DecisionReader(outputs, slots, game.board, game.state, game.book, view).SampleSelection(1.f, random);
		EXPECT(!inGroup.needsSeedPass && inGroup.units.size() == 2);
		sawNonDefaultInGroup |= (inGroup.seedSlot == 1);
	}
	EXPECT(sawNonDefaultInGroup);
	outputs.seed[0] = 100.f;
	outputs.seed[1] = 100.f;
	outputs.selection[0] = 1.f;
	outputs.selection[1] = -1.f;
	bool sawSeedPass = false;
	for (int i = 0; i < 40; ++i) {
		const SampledSelection draw
			= DecisionReader(outputs, slots, game.board, game.state, game.book, view).SampleSelection(1.f, random);
		if (draw.needsSeedPass) {
			sawSeedPass = true;
			EXPECT(draw.seedSlot == 1 && draw.needsRecondition);
			Outputs seedOuts = outputs;
			seedOuts.selection[0] = -1.f;
			seedOuts.selection[1] = 1.f;
			const SampledSelection expanded
				= DecisionReader(seedOuts, slots, game.board, game.state, game.book, view).ExpandSeedSelection(draw.seedSlot);
			EXPECT(!expanded.needsSeedPass && expanded.units == std::vector<int>{2});
		}
	}
	EXPECT(sawSeedPass);
	const Point mapped = ViewportPoint(8 * VP_GRID + 8, outputs.pointOffset, view, MAP);
	EXPECT_NEAR(mapped.x, view.place.x);
	EXPECT_NEAR(mapped.z, view.place.z);
	// DrawBuilt samples among legal unit defs while leaving IMPOSSIBLE entries masked out.
	int pickedA = 0;
	int pickedB = 0;
	for (int i = 0; i < 60; ++i) {
		Outputs trial = NoAnswers();
		trial.built = {IMPOSSIBLE - 1000.f, 1.0f, 0.9f, IMPOSSIBLE - 1000.f};
		DrawBuilt(trial, 1.f, random);
		EXPECT(trial.built[0] <= IMPOSSIBLE && trial.built[3] <= IMPOSSIBLE);
		const std::size_t best = Likeliest(trial.built);
		pickedA += (best == 1);
		pickedB += (best == 2);
	}
	EXPECT(pickedA > 5 && pickedB > 5);
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_unified_player NETWORK\n");
		return 2;
	}
	const std::string network = argv[1];
	TestManifest(network);
	TestDifficulty(network);
	TestGraphHash(network);
	UnifiedModel model;
	std::string error;
	if (EXPECT(model.Load(network + ".json", error))) {
		TestParity(model, network);
		TestLatency(model, network);
	} else {
		std::fprintf(stderr, "%s\n", error.c_str());
	}
	TestUnitBook();
	TestProjection();
	TestBesideTheCamera();
	TestOverview();
	TestFogOfWar();
	TestOwnUnits();
	TestUnitIds();
	TestMemory();
	TestMoreUnitsThanSlots();
	TestEqualPriorities();
	TestEveryAction();
	TestSelection();
	TestAllOfAKindOnTheScreen();
	TestPauses();
	TestCamera();
	TestViewportGridAndUnitState();
	TestSampledSelectionAndGridPoint();
	TestDrawnAnswers();
	if (failures > 0) {
		std::fprintf(stderr, "test_unified_player: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_unified_player: ok");
	return 0;
}
