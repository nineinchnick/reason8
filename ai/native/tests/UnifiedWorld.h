/* A small world in the engine's place for the tests of the unified player under the
 * governor (test_unified_controller.cpp, test_unified_pace.cpp), with the engine's own
 * structs. The network is tests/models/unified_player/scripted.onnx
 * (tests/models/test_unified_player_graph.py): it always takes the shortest pause and
 * selects every unit it is shown, and the world's wind says which action it takes.
 *
 * GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_WORLD_H
#define REASON8_UNIFIED_WORLD_H

#include "Governor.cpp"  // inspect what the throttle holds and counts

#include "UnifiedContract.h"
#include "UnifiedController.h"

#include "json/json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace reason8;
using unified::ActionKind;
namespace fs = std::filesystem;

int failures = 0;

bool Expect(bool condition, const char* what, const char* file, int line)
{
	if (!condition) {
		std::fprintf(stderr, "%s:%d: %s\n", file, line, what);
		++failures;
	}
	return condition;
}
#define EXPECT(condition) Expect((condition), #condition, __FILE__, __LINE__)

constexpr int AI = 3;
constexpr int TEAM = 1;
constexpr int ALLY = 2;
constexpr int ENEMY = 4;
constexpr int GAIA = 6;
constexpr int MOST_UNITS = 1000;

enum Type { COMMANDER = 11, BOT_LAB, SOLAR, PAWN, BUILDER, TURRET, REZBOT, EXTRACTOR, PLANE };
constexpr int WRECK_TYPE = 1;
constexpr float START_HEIGHT = 7.f;
constexpr int METAL = 0;
constexpr int ENERGY = 1;

struct WorldUnit {
	int type = 0;
	int team = TEAM;
	float x = 4000.f;
	float z = 4000.f;
	float health = 100.f;
	bool beingBuilt = false;
	bool neutral = false;
	bool onRadarOnly = false;
	int orders = 0;
};

/* One command as the engine got it, read from its topic's own struct. */
struct Command {
	int frame = 0;
	int topic = 0;
	int unit = -1;
	int options = 0;
	float x = -1.f;
	float y = -1.f;
	float z = -1.f;
	float radius = 0.f;
	int target = -1;  // a unit, a feature, a type or an engine's command id
	int parameters = 0;
};

struct World {
	int frame = 0;
	float wind = 0.f;
	float metal = 0.f;   // of a storage of 1000
	float metalExcess = 0.f;
	float energyExcess = 1.f;
	float energy = 0.f;
	std::map<int, WorldUnit> units;
	std::map<int, std::pair<float, float>> wrecks;
	std::map<std::string, std::string> options;
	std::string folder;
	std::vector<Command> commands;
	std::set<int> asked;  // the units on radar only whose type or health the player read
	bool repeats = false;
	bool isSeen = true;           // the whole map by the team
	float height = START_HEIGHT;  // of the ground now
	bool canBuild = true;         // what the engine says of every site
	std::vector<std::pair<float, float>> taken;  // but of those that overlap a building here
	std::vector<std::pair<float, float>> spots = {{4000.f, 4000.f}};  // of metal, 32 map units wide
};
World world;

const WorldUnit& Of(int unit)
{
	static const WorldUnit none{.team = -1, .health = -1.f};
	const auto found = world.units.find(unit);
	return found == world.units.end() ? none : found->second;
}

bool IsFriendly(const WorldUnit& unit) { return unit.team == TEAM || unit.team == ALLY; }

/* As the engine lists: what there is room for, and nothing without a place to put it. It
 * never says how many there are. */
template <typename Things, typename Condition>
int List(const Things& things, int* ids, int most, Condition condition)
{
	int count = 0;
	for (const auto& [id, thing] : things) {
		if (count < most && condition(thing)) {
			ids[count++] = id;
		}
	}
	return count;
}

template <typename Struct>
Command Read(int topic, const void* data)
{
	const auto& command = *static_cast<const Struct*>(data);
	return {.frame = world.frame, .topic = topic, .unit = command.unitId, .options = command.options};
}

Command At(Command command, const float* place, float radius = 0.f)
{
	command.x = place[0];
	command.y = place[1];
	command.z = place[2];
	command.radius = radius;
	return command;
}

Command On(Command command, int target)
{
	command.target = target;
	return command;
}

Command ReadCommand(int topic, const void* data)
{
	switch (topic) {
		case COMMAND_UNIT_MOVE:
			return At(Read<SMoveUnitCommand>(topic, data), static_cast<const SMoveUnitCommand*>(data)->toPos_posF3);
		case COMMAND_UNIT_FIGHT:
			return At(Read<SFightUnitCommand>(topic, data), static_cast<const SFightUnitCommand*>(data)->toPos_posF3);
		case COMMAND_UNIT_PATROL:
			return At(Read<SPatrolUnitCommand>(topic, data), static_cast<const SPatrolUnitCommand*>(data)->toPos_posF3);
		case COMMAND_UNIT_ATTACK_AREA: {
			const auto& command = *static_cast<const SAttackAreaUnitCommand*>(data);
			return At(Read<SAttackAreaUnitCommand>(topic, data), command.toAttackPos_posF3, command.radius);
		}
		case COMMAND_UNIT_RECLAIM_AREA: {
			const auto& command = *static_cast<const SReclaimAreaUnitCommand*>(data);
			return At(Read<SReclaimAreaUnitCommand>(topic, data), command.pos_posF3, command.radius);
		}
		case COMMAND_UNIT_RESURRECT_AREA: {
			const auto& command = *static_cast<const SResurrectAreaUnitCommand*>(data);
			return At(Read<SResurrectAreaUnitCommand>(topic, data), command.pos_posF3, command.radius);
		}
		case COMMAND_UNIT_BUILD: {
			const auto& command = *static_cast<const SBuildUnitCommand*>(data);
			const Command read = On(Read<SBuildUnitCommand>(topic, data), command.toBuildUnitDefId);
			return command.buildPos_posF3 == nullptr ? read : At(read, command.buildPos_posF3);
		}
		case COMMAND_UNIT_CUSTOM: {
			const auto& command = *static_cast<const SCustomUnitCommand*>(data);
			Command read = At(On(Read<SCustomUnitCommand>(topic, data), command.cmdId), command.params);
			read.parameters = command.params_size;
			read.radius = command.params_size == 4 ? command.params[3] : 0.f;
			return read;
		}
		case COMMAND_UNIT_ATTACK:
			return On(Read<SAttackUnitCommand>(topic, data), static_cast<const SAttackUnitCommand*>(data)->toAttackUnitId);
		case COMMAND_UNIT_REPAIR:
			return On(Read<SRepairUnitCommand>(topic, data), static_cast<const SRepairUnitCommand*>(data)->toRepairUnitId);
		case COMMAND_UNIT_GUARD:
			return On(Read<SGuardUnitCommand>(topic, data), static_cast<const SGuardUnitCommand*>(data)->toGuardUnitId);
		case COMMAND_UNIT_RECLAIM_UNIT:
			return On(Read<SReclaimUnitUnitCommand>(topic, data),
				static_cast<const SReclaimUnitUnitCommand*>(data)->toReclaimUnitId);
		case COMMAND_UNIT_RECLAIM_FEATURE:
			return On(Read<SReclaimFeatureUnitCommand>(topic, data),
				static_cast<const SReclaimFeatureUnitCommand*>(data)->toReclaimFeatureId);
		case COMMAND_UNIT_RESURRECT:
			return On(Read<SResurrectUnitCommand>(topic, data),
				static_cast<const SResurrectUnitCommand*>(data)->toResurrectFeatureId);
		case COMMAND_UNIT_SET_REPEAT:
			return On(Read<SSetRepeatUnitCommand>(topic, data), static_cast<const SSetRepeatUnitCommand*>(data)->repeat);
		case COMMAND_UNIT_STOP: return Read<SStopUnitCommand>(topic, data);
		case COMMAND_UNIT_WAIT: return Read<SWaitUnitCommand>(topic, data);
		case COMMAND_UNIT_SELF_DESTROY: return Read<SSelfDestroyUnitCommand>(topic, data);
		case COMMAND_DRAWER_POINT_ADD:
			return At({.frame = world.frame, .topic = topic}, static_cast<const SAddPointDrawCommand*>(data)->pos_posF3);
		default:
			std::fprintf(stderr, "unexpected command topic %d\n", topic);
			++failures;
			return {};
	}
}

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Engine_Version_getNormal = [](int) { return REASON8_ENGINE_TAG; };
	engine.Log_log = [](int, const char*) {};
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	engine.SkirmishAI_Info_getValueByKey = [](int, const char*) { return world.folder.c_str(); };
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) -> const char* {
		const auto found = world.options.find(key);
		return found == world.options.end() ? nullptr : found->second.c_str();
	};
	engine.Game_getCurrentFrame = [](int) { return world.frame; };
	engine.Game_getMyAllyTeam = [](int) { return 0; };
	engine.Game_getTeams = [](int) { return GAIA + 1; };
	engine.Game_getTeamAllyTeam = [](int, int team) { return team == GAIA ? 2 : team >= ENEMY ? 1 : 0; };
	engine.Game_isAllied = [](int, int first, int second) { return first == second; };
	engine.getResourceByName = [](int, const char* name) { return std::string(name) == "Metal" ? METAL : ENERGY; };
	engine.Economy_getCurrent = [](int, int resource) { return resource == METAL ? world.metal : world.energy; };
	engine.Economy_getStorage = [](int, int) { return 1000.f; };
	engine.Economy_getIncome = engine.Economy_getUsage = [](int, int) { return 1.f; };
	engine.Economy_getExcess = [](int, int resource) { return resource == METAL ? world.metalExcess : world.energyExcess; };

	engine.Map_getName = [](int) { return "Rosetta 1.4.4"; };
	engine.Map_getWidth = engine.Map_getHeight = [](int) { return 1000; };
	engine.Map_getCurWind = [](int) { return world.wind; };
	engine.Map_getElevationAt = [](int, float, float) { return world.height; };
	engine.Map_getCornersHeightMap = [](int, float* heights, int most) {
		if (heights != nullptr) {
			std::fill_n(heights, most, world.height);
		}
		return 1001 * 1001;
	};
	engine.Mod_getLosMipLevel = [](int) { return 3; };
	engine.Map_getLosMap = [](int, int* cells, int most) {
		std::fill_n(cells, most, world.isSeen ? 1 : 0);
		return most;
	};
	engine.Map_getResourceMapRaw = [](int, int, short* amounts, int most) {
		constexpr int columns = 500;
		if (amounts != nullptr) {
			std::fill_n(amounts, most, short{0});
			for (const auto& [x, z] : world.spots) {
				const int right = static_cast<int>(x / 16.f);
				const int below = static_cast<int>(z / 16.f);
				for (const int row : {below - 1, below}) {
					amounts[row * columns + right - 1] = amounts[row * columns + right] = 40;
				}
			}
		}
		return columns * columns;
	};
	engine.Map_getExtractorRadius = [](int, int) { return 80.f; };
	engine.Map_isPossibleToBuildAt = [](int, int, float* site, int) {
		constexpr float side = 64.f;  // of every building here
		return world.canBuild && std::ranges::none_of(world.taken, [site](const auto& building) {
			return std::abs(building.first - site[0]) < side && std::abs(building.second - site[2]) < side;
		});
	};

	engine.getUnitDefs = [](int, int* ids, int most) {
		constexpr int types[] = {COMMANDER, BOT_LAB, SOLAR, PAWN, BUILDER, TURRET, REZBOT, EXTRACTOR, PLANE};
		for (int index = 0; ids != nullptr && index < std::min(most, 9); ++index) {
			ids[index] = types[index];
		}
		return 9;
	};
	engine.UnitDef_getName = [](int, int type) {
		constexpr const char* names[]
			= {"armcom", "armlab", "armsolar", "armpw", "armck", "armnanotc", "armrectr", "armmex", "armfig"};
		return names[type - COMMANDER];
	};
	engine.UnitDef_getSpeed = [](int, int type) {
		return type == BOT_LAB || type == SOLAR || type == TURRET || type == EXTRACTOR ? 0.f : 50.f;
	};
	engine.UnitDef_isAbleToFly = [](int, int type) { return type == PLANE; };
	engine.UnitDef_getBuildSpeed = [](int, int type) {
		return type == SOLAR || type == PAWN || type == EXTRACTOR || type == PLANE ? 0.f : 100.f;
	};
	engine.UnitDef_getBuildOptions = [](int, int type, int* options, int most) {
		const std::vector<int> built = type == BOT_LAB ? std::vector<int>{PAWN, BUILDER}
			: type == COMMANDER || type == BUILDER     ? std::vector<int>{SOLAR, BOT_LAB, EXTRACTOR}
													   : std::vector<int>{};
		for (std::size_t index = 0; options != nullptr && index < built.size() && std::cmp_less(index, most); ++index) {
			options[index] = built[index];
		}
		return static_cast<int>(built.size());
	};
	engine.UnitDef_getExtractsResource = [](int, int type, int) { return type == EXTRACTOR ? 0.001f : 0.f; };
	engine.UnitDef_getXSize = engine.UnitDef_getZSize = [](int, int) { return 8; };
	engine.UnitDef_getMaxHeightDif = [](int, int) { return 10.f; };
	engine.UnitDef_getMinWaterDepth = [](int, int) { return -10000.f; };
	engine.UnitDef_getMaxWaterDepth = engine.UnitDef_getWaterline = [](int, int) { return 0.f; };
	engine.UnitDef_isLevelGround = [](int, int) { return true; };
	engine.UnitDef_isFloater = engine.UnitDef_isNeedGeo = [](int, int) { return false; };
	engine.UnitDef_isAbleToMove = engine.UnitDef_isAbleToFight = engine.UnitDef_isAbleToPatrol
		= [](int, int type) { return type != SOLAR; };
	engine.UnitDef_isAbleToGuard = engine.UnitDef_isAbleToSelfD = engine.UnitDef_isAbleToMove;
	engine.UnitDef_isAbleToAttack = [](int, int type) { return type == PAWN || type == COMMANDER; };
	engine.UnitDef_isAbleToRepair = engine.UnitDef_isAbleToReclaim
		= [](int, int type) { return type == COMMANDER || type == BUILDER || type == REZBOT; };
	engine.UnitDef_isAbleToResurrect = [](int, int type) { return type == REZBOT; };
	engine.UnitDef_isAbleToRepeat = [](int, int type) { return type == BOT_LAB; };
	engine.UnitDef_isBuilder = [](int, int type) { return type != SOLAR && type != PAWN && type != EXTRACTOR; };
	engine.UnitDef_getCustomParams = [](int, int, const char**, const char**) { return 0; };
	engine.UnitDef_getWeaponMounts = [](int, int) { return 0; };
	engine.UnitDef_isMoveDataAvailable = [](int, int) { return false; };
	engine.UnitDef_getCategory = [](int, int) { return 0; };

	engine.Unit_getMax = [](int) { return MOST_UNITS; };
	engine.Unit_getTeam = [](int, int unit) { return Of(unit).onRadarOnly ? -1 : Of(unit).team; };
	engine.Unit_getAllyTeam = [](int, int unit) { return Of(unit).onRadarOnly ? -1 : IsFriendly(Of(unit)) ? 0 : 1; };
	engine.Unit_getDef = [](int, int unit) {
		if (Of(unit).onRadarOnly) {
			world.asked.insert(unit);
		}
		return Of(unit).type;
	};
	engine.Unit_getHealth = [](int, int unit) { return Of(unit).onRadarOnly ? -1.f : Of(unit).health; };
	engine.Unit_getMaxHealth = [](int, int) { return 100.f; };
	engine.Unit_getPos = [](int, int unit, float* place) {
		place[0] = Of(unit).x;
		place[1] = 0.f;
		place[2] = Of(unit).z;
	};
	engine.Unit_isBeingBuilt = [](int, int unit) { return Of(unit).beingBuilt; };
	engine.Unit_getBuildProgress = [](int, int unit) { return Of(unit).beingBuilt ? 0.3f : 1.f; };
	engine.Unit_isNeutral = [](int, int unit) { return Of(unit).neutral; };
	engine.Unit_getCurrentCommands = [](int, int unit) { return Of(unit).orders; };
	engine.Unit_getSupportedCommands = [](int, int) { return 2; };
	engine.Unit_SupportedCommand_getId = [](int, int, int index) { return index == 0 ? CMD_STOP : CMD_REPEAT; };
	engine.Unit_SupportedCommand_getParams = [](int, int, int, const char** values, int) {
		if (values != nullptr) {
			values[0] = world.repeats ? "1" : "0";
			values[1] = "Repeat off";
			values[2] = "Repeat on";
		}
		return 3;
	};
	engine.getTeamUnits = [](int, int* ids, int most) {
		return List(world.units, ids, most, [](const WorldUnit& unit) { return unit.team == TEAM; });
	};
	engine.getFriendlyUnits = [](int, int* ids, int most) {
		return List(world.units, ids, most, [](const WorldUnit& unit) { return IsFriendly(unit) && !unit.neutral; });
	};
	engine.getNeutralUnits
		= [](int, int* ids, int most) { return List(world.units, ids, most, [](const WorldUnit& unit) { return unit.neutral; }); };
	engine.getEnemyUnitsInRadarAndLos = [](int, int* ids, int most) {
		return List(world.units, ids, most, [](const WorldUnit& unit) { return !IsFriendly(unit) && !unit.neutral; });
	};
	engine.getFeatures = [](int, int* ids, int most) { return List(world.wrecks, ids, most, [](const auto&) { return true; }); };
	engine.Feature_getDef = [](int, int) { return WRECK_TYPE; };
	engine.Feature_getPosition = [](int, int feature, float* place) {
		place[0] = world.wrecks.at(feature).first;
		place[2] = world.wrecks.at(feature).second;
	};
	engine.Feature_getResurrectDef = [](int, int) { return static_cast<int>(PAWN); };
	engine.FeatureDef_getContainedResource = [](int, int, int resource) { return resource == METAL ? 50.f : 0.f; };
	engine.FeatureDef_isGeoThermal = [](int, int) { return false; };

	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		world.commands.push_back(ReadCommand(topic, data));
		return 0;
	};
	return engine;
}

SSkirmishAICallback engine = Engine();

/* A game of one AI with the scripted player in its folder. */
class Game {
public:
	explicit Game(std::map<std::string, std::string> options = {})
	{
		world = {};
		world.options = std::move(options);
		world.options.emplace("event_file", "off");  // the test's own is open
		world.folder = (Folder() / "ai").string();
		EXPECT(events::OpenForTest((Folder() / "events.jsonl").string(), 1 << 24));
		barb = InstallGovernor(AI, &engine);
		InstallUnifiedPlayer(AI);
	}

	~Game()
	{
		if (!released) {
			Release();
		}
	}

	Game(const Game&) = delete;
	Game& operator=(const Game&) = delete;

	/* Plays so many frames as AIExport does. */
	void Play(int frames)
	{
		for (const int end = world.frame + frames; world.frame < end;) {
			++world.frame;
			UpdateGovernor(AI, world.frame);
			const SUpdateEvent update{world.frame};
			Tell(EVENT_UPDATE, update);
			EXPECT(!Total().deferred && !Total().sentLater && Throttled().Held() == 0);
		}
	}

	template <typename Event>
	void Tell(int topic, const Event& event)
	{
		GovernorUnitEvent(AI, topic, &event);
		UnifiedPlayerEvent(AI, topic, &event);
	}

	/* The commands of the first gesture with this action. */
	std::vector<Command> FirstGesture(ActionKind action)
	{
		world.wind = static_cast<float>(action);
		world.commands.clear();
		for (int frame = 0; frame < 200 && world.commands.empty(); ++frame) {
			Play(1);
		}
		return world.commands;
	}

	std::vector<Json::Value> Release()
	{
		released = true;
		ReleaseUnifiedPlayer(AI);
		ReleaseGovernor(AI);
		events::CloseForTest();
		std::vector<Json::Value> records;
		std::ifstream lines(Folder() / "events.jsonl");
		for (std::string line; std::getline(lines, line);) {
			Json::Value record;
			Json::Reader reader;
			EXPECT(reader.parse(line, record));
			records.push_back(std::move(record));
		}
		return records;
	}

	Throttle<HeldCommand>& Throttled() { return *governors.at(AI)->throttle; }
	const Tally& Total() { return Throttled().Total(); }

	static const fs::path& Folder()
	{
		static const fs::path folder
			= fs::temp_directory_path() / ("test_unified_player_in_a_world_" + std::to_string(std::random_device{}()));
		return folder;
	}

	const SSkirmishAICallback* barb = nullptr;

private:
	bool released = false;
};

std::vector<Json::Value> OfKind(const std::vector<Json::Value>& records, const std::string& kind)
{
	std::vector<Json::Value> found;
	std::ranges::copy_if(
		records, std::back_inserter(found), [&kind](const Json::Value& record) { return record["kind"] == kind; });
	return found;
}

// ---- the board and the commands ------------------------------------------------------

enum Id { COM = 1, LAB, SUN, SOLDIER, ENGINEER, NANO, REZ, FRIEND = 50, FOE = 60, DOT = 61, WRECK = 5 };

void SetBase()
{
	world.units = {
		{COM, {.type = COMMANDER, .x = 4000.f, .z = 4000.f}},
		{LAB, {.type = BOT_LAB, .x = 4200.f, .z = 4000.f}},
		{SUN, {.type = SOLAR, .x = 4100.f, .z = 4100.f}},
		{SOLDIER, {.type = PAWN, .x = 3800.f, .z = 4000.f, .health = 40.f}},
		{ENGINEER, {.type = BUILDER, .x = 3900.f, .z = 4100.f}},
		{REZ, {.type = REZBOT, .x = 3900.f, .z = 3900.f}},
		{FRIEND, {.type = PAWN, .team = ALLY, .x = 4300.f, .z = 4300.f, .health = 50.f}},
	};
}

/* With this much energy lost the network wants a building in the viewport and not off the
 * screen: at LIKED, else at NEXT_LIKED, else at any other cell alike. */
constexpr float PLACES_IN_VIEWPORT = 8000.f;
constexpr std::pair<float, float> LIKED = {4080.f, 4080.f};
constexpr std::pair<float, float> NEXT_LIKED = {4224.f, 4080.f};

const std::set<int> MOVERS = {COM, SOLDIER, ENGINEER, REZ};

std::set<int> UnitsOf(const std::vector<Command>& commands)
{
	std::set<int> units;
	for (const Command& command : commands) {
		units.insert(command.unit);
	}
	return units;
}

/* What keeps the network from being played at all, when no check could pass; empty when
 * it plays. */
std::string WhyNoPlayer()
{
	Game game;
	if (UnifiedPlayerOn(AI)) {
		return "";
	}
	const std::vector<Json::Value> notices = OfKind(game.Release(), "notice");
	return notices.empty() ? "no notice says why" : notices[0]["text"].asString();
}

/* Plays `tests` with the network at `path`, scripted.json; the program's exit code. */
int Run(const char* path, std::initializer_list<void (*)()> tests)
{
	const fs::path manifest = Game::Folder() / "ai" / UNIFIED_PLAYER_MANIFEST;
	fs::create_directories(manifest.parent_path());
	fs::copy_file(path, manifest);
	fs::copy_file(fs::path(path).replace_extension(".onnx"), manifest.parent_path() / "scripted.onnx");
	if (const std::string why = WhyNoPlayer(); !why.empty()) {
		std::fprintf(stderr, "%s cannot be played: %s\n", path, why.c_str());
		++failures;
	} else {
		for (const auto test : tests) {
			test();
		}
	}
	fs::remove_all(Game::Folder());
	std::printf("%d checks failed\n", failures);
	return failures == 0 ? 0 : 1;
}

}  // namespace

#endif  // REASON8_UNIFIED_WORLD_H
