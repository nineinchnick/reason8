/* The army under the bot's own general (ArmyControl.cpp and GeneralController.cpp),
 * through the real governor and Recoil's callback struct, with small fakes of the
 * engine and of BARb behind them (tests/BarbFakes.h). The general is the small network
 * of tests/models/army_general. test.sh runs it when TEST_RECOIL_DIR names the
 * engine's sources.
 *
 *   test_army_control <folder of the general>
 *
 * GPL-2.0-or-later. */

#include "ArmyControl.cpp"

#include "ArmyAnswers.h"
#include "GeneralInputs.h"
#include "Sha256.h"
#include "WorkerRetreat.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using reason8::UnitChange;
namespace general = reason8::general;

int failures = 0;

#define EXPECT(condition)                                                        \
	do {                                                                         \
		if (!(condition)) {                                                      \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures;                                                          \
		}                                                                        \
	} while (false)

constexpr int AI = 7;
constexpr int TEAM = 0, ALLY = 1, ENEMY = 2, GAIA = 4;
constexpr int TICK = 900;  // the general decides every 30 s

enum Def { RAIDER = 1, BUILDER, COMMANDER, DEFS = COMMANDER };
const std::array<const char*, DEFS + 1> DEF_NAMES = {"", "armpw", "armck", "armcom"};

struct EngineUnit {
	int team = TEAM;
	int def = RAIDER;
	float x = 500.f, z = 600.f;
	bool beingBuilt = false;
	int commands = 0;  // in its queue: none is idle
	float health = 100.f;
};

constexpr int COMMAND_FIGHT_ID = 16;  // the engine's CMD_FIGHT
constexpr std::array<float, 3> FAR_CORNER{2500.f, 0.f, 3500.f};  // where every queued command goes

struct Sent {
	int frame = 0;
	int unit = 0;
	int topic = 0;
};

const char* const SCRIPT = "[GAME]\n{\n"
	"[TEAM0] { AllyTeam=0; StartPosX=500; StartPosZ=600; }\n[TEAM1] { AllyTeam=0; StartPosX=900; StartPosZ=700; }\n"
	"[TEAM2] { AllyTeam=1; StartPosX=2500; StartPosZ=3400; }\n[TEAM3] { AllyTeam=1; StartPosX=2100; StartPosZ=3300; }\n}\n";

int frame = 0;
float metalIncome = 10.f;
std::map<int, EngineUnit> engineUnits;
std::vector<Sent> sent;
std::vector<std::string> logged;  // the lines of the engine log
std::vector<int> forgotten;  // the enemies the army's memory was told to forget
std::string aiFolder;
std::string eventFolder;

int AllyTeamOf(int team) { return team == GAIA ? 2 : team / 2; }

template <typename Wanted>
int List(int* ids, int size, Wanted wanted)
{
	int count = 0;
	for (const auto& [id, unit] : engineUnits) {
		if (wanted(unit) && count < size) {
			ids[count++] = id;
		}
	}
	return count;
}

const EngineUnit* UnitOf(int id)
{
	const auto found = engineUnits.find(id);
	return found == engineUnits.end() ? nullptr : &found->second;
}

bool learned = false, logInputs = false;

const char* Option(const char* key)
{
	if (learned && std::strcmp(key, "general_retreat") == 0) {
		return "learned";
	}
	if (logInputs && std::strcmp(key, "log_inputs") == 0) {
		return "on";
	}
	static const std::map<std::string, const char*> OPTIONS = {{"army_control", "general"}, {"general_retreat", "off"},
		{"team_pings", "off"}, {"command_budget", "defer"}};
	const auto found = OPTIONS.find(key);
	return found == OPTIONS.end() ? nullptr : found->second;
}

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Engine_Version_getNormal = [](int) { return "test"; };
	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		int unit = -1;
		if (topic == COMMAND_UNIT_MOVE) {
			unit = static_cast<SMoveUnitCommand*>(data)->unitId;
		} else if (topic == COMMAND_UNIT_FIGHT) {
			unit = static_cast<SFightUnitCommand*>(data)->unitId;
		} else if (topic == COMMAND_UNIT_SET_FIRE_STATE) {
			unit = static_cast<SSetFireStateUnitCommand*>(data)->unitId;
		}
		sent.push_back({frame, unit, topic});
		return 0;
	};
	engine.Log_log = [](int, const char* line) { logged.push_back(line); };
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) { return Option(key); };
	engine.SkirmishAI_Info_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "shortName") == 0 ? "test" : aiFolder.c_str();
	};
	engine.DataDirs_Roots_locatePath = [](int, char* path, int size, const char*, bool, bool, bool) {
		std::snprintf(path, static_cast<std::size_t>(size), "%s", eventFolder.c_str());
		return true;
	};
	engine.Game_getCurrentFrame = [](int) { return frame; };
	engine.Game_getSetupScript = [](int) { return SCRIPT; };
	engine.Game_getMyAllyTeam = [](int) { return AllyTeamOf(TEAM); };
	engine.Game_getTeams = [](int) { return GAIA + 1; };
	engine.Game_getTeamAllyTeam = [](int, int team) { return AllyTeamOf(team); };
	engine.Game_isAllied = [](int, int first, int second) { return first == second; };
	engine.Game_getTeamResourceIncome = [](int, int, int) { return 10.f; };
	engine.Game_getCategoryName = [](int, int, char*, int) {};
	engine.Economy_getIncome = [](int, int) { return metalIncome; };
	engine.getResourceByName = [](int, const char* name) { return std::strcmp(name, "Metal") == 0 ? 0 : 1; };
	engine.Map_getName = [](int) { return "Test Map"; };
	engine.Map_getWidth = [](int) { return 3 * 128; };
	engine.Map_getHeight = [](int) { return 4 * 128; };
	engine.Mod_getLosMipLevel = [](int) { return 2; };
	engine.Map_getLosMap = [](int, int* cells, int size) {
		std::fill_n(cells, size, 0);
		return size;
	};
	engine.getFeatures = [](int, int*, int) { return 0; };
	engine.getUnitDefs = [](int, int* ids, int size) {
		for (int index = 0; index < std::min<int>(size, DEFS); ++index) {
			ids[index] = index + 1;
		}
		return static_cast<int>(DEFS);
	};
	engine.UnitDef_getName = [](int, int def) { return DEF_NAMES[static_cast<std::size_t>(def)]; };
	engine.UnitDef_getSpeed = [](int, int) { return 60.f; };
	engine.UnitDef_isBuilder = [](int, int def) { return def == BUILDER || def == COMMANDER; };
	engine.UnitDef_getBuildSpeed = [](int, int def) { return def == BUILDER || def == COMMANDER ? 100.f : 0.f; };
	engine.UnitDef_getCustomParams = [](int, int, const char**, const char**) { return 0; };
	engine.UnitDef_getWeaponMounts = [](int, int) { return 0; };
	engine.UnitDef_getBuildOptions = [](int, int, int*, int) { return 0; };
	engine.UnitDef_isAbleToFly = [](int, int) { return false; };
	engine.UnitDef_isMoveDataAvailable = [](int, int) { return false; };
	engine.UnitDef_getCategory = [](int, int) { return 0; };
	engine.getTeamUnits = [](int, int* ids, int size) {
		return List(ids, size, [](const EngineUnit& unit) { return unit.team == TEAM; });
	};
	engine.getFriendlyUnits = [](int, int* ids, int size) {
		return List(ids, size, [](const EngineUnit& unit) { return AllyTeamOf(unit.team) == AllyTeamOf(TEAM); });
	};
	engine.getNeutralUnits = [](int, int*, int) { return 0; };
	engine.getEnemyUnitsInRadarAndLos = [](int, int* ids, int size) {
		return List(ids, size, [](const EngineUnit& unit) { return AllyTeamOf(unit.team) == AllyTeamOf(ENEMY); });
	};
	engine.Unit_getTeam = [](int, int id) { return UnitOf(id) == nullptr ? -1 : UnitOf(id)->team; };
	engine.Unit_getAllyTeam = [](int, int id) { return UnitOf(id) == nullptr ? -1 : AllyTeamOf(UnitOf(id)->team); };
	engine.Unit_getDef = [](int, int id) { return UnitOf(id) == nullptr ? -1 : UnitOf(id)->def; };
	engine.Unit_getHealth = [](int, int id) { return UnitOf(id) == nullptr ? 0.f : UnitOf(id)->health; };
	engine.Unit_getMaxHealth = [](int, int) { return 100.f; };
	engine.Unit_isBeingBuilt = [](int, int id) { return UnitOf(id) != nullptr && UnitOf(id)->beingBuilt; };
	engine.Unit_isNeutral = [](int, int) { return false; };
	engine.Unit_getCurrentCommands = [](int, int id) { return UnitOf(id) == nullptr ? 0 : UnitOf(id)->commands; };
	engine.Unit_CurrentCommand_getId = [](int, int, int) { return COMMAND_FIGHT_ID; };
	engine.Unit_CurrentCommand_getParams = [](int, int, int, float* parameters, int) {
		std::ranges::copy(FAR_CORNER, parameters);
		return static_cast<int>(FAR_CORNER.size());
	};
	engine.Unit_getPos = [](int, int id, float* position) {
		const EngineUnit* unit = UnitOf(id);
		position[0] = unit == nullptr ? 0.f : unit->x;
		position[1] = 0.f;
		position[2] = unit == nullptr ? 0.f : unit->z;
	};
	return engine;
}

circuit::CCircuitDef raiderDef("armpw", true);

/* One game of the AI, from the general's start to the release of the governor. */
class Game {
public:
	Game()
	{
		std::filesystem::remove_all(eventFolder);
		frame = 0;
		metalIncome = 10.f;
		engineUnits.clear();
		sent.clear();
		logged.clear();
		forgotten.clear();
		callback = springai::OOAICallback{reason8::InstallGovernor(AI, &engine), AI};
		ai = std::make_unique<circuit::CCircuitAI>(&callback);
		ai->Init();
		reason8::StartArmyControl(ai.get());
		EXPECT(reason8::OwnControllerHasArmy(AI));
	}

	~Game()
	{
		reason8::ReleaseArmyControl(AI);
		ai.reset();
		reason8::ReleaseGovernor(AI);
		EXPECT(circuit::IUnitTask::alive == 0);
	}

	circuit::CCircuitUnit* Add(int id, float x = 500.f, float z = 600.f)
	{
		engineUnits[id] = {TEAM, RAIDER, x, z, false};
		circuit::CCircuitUnit* unit = ai->AddUnit(id, &raiderDef);
		reason8::ArmyControlUnitCreated(AI, id);
		return unit;
	}

	void AdvanceTo(int end)
	{
		while (frame < end) {
			++frame;
			reason8::UpdateGovernor(AI, frame);
			reason8::ArmyControlUpdate(AI, frame);
		}
	}

	const std::set<int>& Units() const { return reason8::FindArmyControl(AI)->Units(); }
	const SSkirmishAICallback* Commands() const { return ai->Engine(); }
	circuit::CCircuitAI& Ai() { return *ai; }

private:
	const SSkirmishAICallback engine = Engine();
	springai::OOAICallback callback;
	std::unique_ptr<circuit::CCircuitAI> ai;
};

/* The events of kind `kind` of the game that ended last. */
std::vector<std::string> Events(const std::string& kind)
{
	std::vector<std::string> found;
	for (const auto& entry : std::filesystem::directory_iterator(eventFolder)) {
		std::ifstream file(entry.path());
		for (std::string line; std::getline(file, line);) {
			if (line.find("\"kind\":\"" + kind + "\"") != std::string::npos) {
				found.push_back(line);
			}
		}
	}
	return found;
}

bool AnySent(int fromFrame, int unit)
{
	return std::ranges::any_of(sent, [&](const Sent& order) { return order.frame >= fromFrame && order.unit == unit; });
}

/* `count` commands, each of its own kind and to its own unit, so each one action of the
 * budget: what comes after them waits for minutes. */
void SpendTheBudget(const SSkirmishAICallback* commands, int count)
{
	for (int index = 0; index < count; ++index) {
		SCustomUnitCommand command{100 + index, -1, 0, std::numeric_limits<int>::max(), 40000 + index, nullptr, 0};
		commands->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_CUSTOM, &command);
	}
}

/* The events of kind `kind` of the game that ended last that have `text`. */
long EventsWith(const std::string& kind, const std::string& text)
{
	return std::ranges::count_if(Events(kind),
		[&](const std::string& event) { return event.find(text) != std::string::npos; });
}

/* The general's next `count` decisions, one a tick, on an income that is no number, which
 * no network answers with shares. */
void FailDecisions(Game& game, int count)
{
	metalIncome = std::numeric_limits<float>::quiet_NaN();
	game.AdvanceTo(frame + count * TICK);
	metalIncome = 10.f;
}

void CheckAGeneralThatFailsForAMomentKeepsTheArmy()
{
	{
		Game game;
		game.Add(10);
		game.Add(11, 900.f, 700.f);
		game.AdvanceTo(TICK + 1);
		const circuit::IUnitTask* control = game.Ai().GetTeamUnit(10)->GetTask();
		for (int burst = 0; burst < 2; ++burst) {
			const int before = frame;
			FailDecisions(game, 2);
			EXPECT(game.Units() == (std::set<int>{10, 11}));
			EXPECT(game.Ai().GetTeamUnit(10)->GetTask() == control);
			EXPECT(!AnySent(before + 1, 10) && !AnySent(before + 1, 11));  // they keep the orders they have
			game.AdvanceTo(frame + TICK);  // a valid answer: the failures before it count no more
		}
		game.Add(12);
		game.AdvanceTo(frame + TICK);
		EXPECT(game.Units() == (std::set<int>{10, 11, 12}));
		EXPECT(AnySent(0, 12));
	}
	EXPECT(EventsWith("notice", "general_failed") == 4);
	EXPECT(EventsWith("notice", "attempt 1 of 3") == 2 && EventsWith("notice", "attempt 2 of 3") == 2);
	EXPECT(Events("general_decision").size() == 4);  // the first, the two after failures and the last
	EXPECT(std::ranges::count_if(logged, [](const std::string& line) {
		return line.find("answers again after 2 failed decisions") != std::string::npos;
	}) == 2);
}

void CheckAnArmyWhoseGeneralKeepsFailingGoesBackToBarb()
{
	{
		Game game;
		game.Add(10);
		game.Add(11, 900.f, 700.f);
		game.AdvanceTo(TICK + 1);
		EXPECT(game.Units() == (std::set<int>{10, 11}));
		EXPECT(AnySent(TICK + 1, 10) && AnySent(TICK + 1, 11));  // the first answer was valid and played

		game.Add(12);
		FailDecisions(game, 2);
		EXPECT(game.Units() == (std::set<int>{10, 11, 12}));
		FailDecisions(game, 1);
		EXPECT(game.Units().empty());
		circuit::IUnitTask* idle = game.Ai().GetMilitaryManager()->GetIdleTask();
		for (const int id : {10, 11, 12}) {
			EXPECT(game.Ai().GetTeamUnit(id)->GetTask() == idle);
		}
		EXPECT(idle->GetAssignees().size() == 3);

		// BARb commands the army from here on: no unit is taken from it, new or old
		const int failedAt = frame;
		game.Add(13);
		game.AdvanceTo(frame + 2 * TICK);
		EXPECT(game.Units().empty());
		EXPECT(game.Ai().GetTeamUnit(13)->GetTask() == idle);
		EXPECT(!reason8::ArmyControlMoveFailed(AI, 10));  // BARb answers it
		EXPECT(std::ranges::none_of(sent, [&](const Sent& order) { return order.frame > failedAt; }));
	}
	EXPECT(EventsWith("notice", "general_failed") == 3);
	EXPECT(EventsWith("notice", "it gives no more orders") == 1);
}

/* The orders the events of kind `kind` say were withdrawn from the governor, in all. */
int Withdrawn(const std::string& kind)
{
	const std::string key = "\"withdrawn\":";
	int count = 0;
	for (const std::string& event : Events(kind)) {
		count += std::atoi(event.c_str() + event.find(key) + key.size());
	}
	return count;
}

void CheckOrdersHeldAtTheFailureAreWithdrawn()
{
	{
		Game game;
		game.Add(10);
		SpendTheBudget(game.Commands(), 200);
		game.AdvanceTo(TICK + 1);
		EXPECT(reason8::GovernorHolds(AI, 10));

		FailDecisions(game, 2);
		EXPECT(reason8::GovernorHolds(AI, 10));  // the general has not given up
		FailDecisions(game, 1);
		EXPECT(game.Units().empty());
		EXPECT(!reason8::GovernorHolds(AI, 10));
		EXPECT(!AnySent(0, 10));
	}
	EXPECT(Withdrawn("control_totals") == 1);
	EXPECT(Withdrawn("control_minute") == 1);
}

/* The first decision sends unit 10 to the cell of (1500, 1500), and the governor
 * holds that order behind `actions` others. */
void HoldTheFirstOrder(Game& game, int actions)
{
	game.Add(10);
	SpendTheBudget(game.Commands(), actions);
	game.AdvanceTo(TICK + 1);
	EXPECT(reason8::GovernorHolds(AI, 10));
}

void CheckAUnitToldToStayGetsNoHeldOrderToLeave()
{
	const auto wasSent = [](int topic) {
		return std::ranges::any_of(sent, [&](const Sent& order) { return order.unit == 10 && order.topic == topic; });
	};
	{
		Game game;
		HoldTheFirstOrder(game, 100);
		SSetFireStateUnitCommand holdFire{10, -1, 0, std::numeric_limits<int>::max(), 0};
		game.Commands()->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_SET_FIRE_STATE, &holdFire);

		// on this income the general wants the unit where it now stands idle
		metalIncome = 1000.f;
		engineUnits[10].z = 2500.f;
		game.AdvanceTo(10 * TICK + 1);
		EXPECT(!wasSent(COMMAND_UNIT_FIGHT));
		EXPECT(wasSent(COMMAND_UNIT_SET_FIRE_STATE));  // a setting is no order to leave
	}
	EXPECT(EventsWith("general_decision", "\"kept\":1") == 9);  // all but the first
	EXPECT(EventsWith("general_gesture_resolved", "\"replaced\":1") == 1);
}

/* The unit still walks to where an earlier order sent it, and the held one is what
 * stops it here. */
void CheckAHeldOrderToTheCellAUnitCrossesIsKept()
{
	{
		Game game;
		HoldTheFirstOrder(game, 100);
		engineUnits[10] = {.x = 1500.f, .z = 1500.f, .commands = 1};
		game.AdvanceTo(2 * TICK + 1);
		EXPECT(reason8::GovernorHolds(AI, 10));
	}
	EXPECT(EventsWith("general_decision", "\"kept\":1") == 1);
}

/* How often the general noted an event of `kind` in the game that ended last. */
int Happened(general::EventKind kind)
{
	int count = 0;
	for (const std::string& minute : Events("general_minute")) {
		const std::string key = "\"events\":[";
		std::istringstream counts(minute.substr(minute.find(key) + key.size()));
		std::string value;
		for (int index = 0; index <= kind; ++index) {
			std::getline(counts, value, ',');
		}
		count += std::atoi(value.c_str());
	}
	return count;
}

/* The unit becomes `team`'s, and the AI is told as AIExport.patch tells it. */
void ChangeHands(int id, int team, UnitChange change)
{
	engineUnits[id].team = team;
	reason8::ArmyControlUnitChanged(AI, id, change);
}

void CheckAnEnemyGivenToTheTeamOrAnAllyIsForgottenAtOnce()
{
	Game game;
	engineUnits[30] = {ENEMY, RAIDER, 2100.f, 3300.f, false};
	engineUnits[31] = {ENEMY, RAIDER, 2100.f, 3300.f, false};
	game.AdvanceTo(45);
	EXPECT(forgotten.empty());
	ChangeHands(30, TEAM, UnitChange::RECEIVED);
	EXPECT((forgotten == std::vector<int>{30}));
	ChangeHands(31, ALLY, UnitChange::ALLY_RECEIVED);
	EXPECT((forgotten == std::vector<int>{30, 31}));
}

/* The engine tells an AI nothing of the capture itself: it asks whether the old owner's
 * allies are to know before the unit has its new ally team. The unit comes into sight as
 * the enemy's, and that is all. */
void CheckAUnitCapturedFromAnAllyIsAnEnemyAtOnce()
{
	{
		Game game;
		engineUnits[30] = {ALLY, RAIDER, 900.f, 700.f, false};
		game.AdvanceTo(45);
		engineUnits[30].team = ENEMY;
		reason8::ArmyControlEnemySight(AI, 30, true);
		reason8::ArmyControlEnemySight(AI, 30, false);
		engineUnits.erase(30);  // out of sight again before the next look
		game.AdvanceTo(60 * 30 + 2);
	}
	EXPECT(Happened(general::SIGHTING) == 1);
}

/* The engine reuses the ids of units that are gone. A group of finished raiders in a new
 * place has arrived there, and one whose building starts there has not. */
void CheckANewUnitIsUnfinishedWhateverHadItsId()
{
	constexpr int firstId = 30, endId = 40;
	constexpr float newX = 2100.f, newZ = 3300.f;
	for (const bool idsReused : {false, true}) {
		{
			Game game;
			for (int id = firstId; id < endId; ++id) {
				game.Add(id);
				reason8::ArmyControlUnitChanged(AI, id, UnitChange::FINISHED);
			}
			game.AdvanceTo(TICK - 1);
			for (int id = firstId; id < endId; ++id) {
				if (idsReused) {
					game.Ai().RemoveUnit(id);
					game.Add(id, newX, newZ);
					engineUnits[id].beingBuilt = true;
				} else {
					engineUnits[id].x = newX;
					engineUnits[id].z = newZ;
				}
			}
			game.AdvanceTo(2 * TICK);
		}
		EXPECT(Happened(general::ARRIVAL) == (idsReused ? 0 : 1));
	}
}

void CheckShadow(std::filesystem::path folder)
{
	// HashOf caches every path for the process, as installations stay fixed during a game.
	const auto original = aiFolder;
	const auto install = [&](const char* variant) {
		aiFolder = (std::filesystem::path(original) / variant).string();
		const auto target = std::filesystem::path(aiFolder) / "reason8" / "army_general";
		std::filesystem::create_directories(target);
		std::filesystem::copy(folder, target);
		folder = target;
	};
	install("shadow");
	using namespace reason8::retreat;
	Json::Value manifest, classes, trees, units;
	std::ifstream(folder / "manifest.json") >> manifest;
	std::ifstream(folder / "unit_classes.json") >> classes;
	std::istringstream(R"({"format":"reason8.army-trees/1","objective":"binary:logistic","base_margin":0,
		"trees":[{"feature":[-1],"left":[-1],"right":[-1],"default_left":[false],"threshold":[0],"leaf":[0]}]})") >> trees;
	auto& entry = manifest["retreat"];
	entry["cut"] = 0.8;
	for (const auto* name : INPUT_NAMES) {
		trees["inputs"].append(name);
	}
	entry["inputs"] = trees["inputs"];
	units["units"] = Json::objectValue;
	EXPECT(!WorkerRetreat::Read(entry, trees, units, classes));
	auto& settings = entry["workers"];
	settings["format"] = "reason8.worker-retreat/1";
	const std::array names = {"armcom", "armck", "armrectr", "armca"};
	for (std::size_t i = 0; i < names.size(); ++i) {
		const auto role = WORKER_ROLES[i];
		settings["models"][role] = i == 0 ? "commander" : "builders";
		settings["cuts"][role] = 0.5;
		auto& worker = units["workers"][names[i]];
		worker["role"] = role;
		worker["metal"] = worker["health"] = worker["speed"] = 100;
		worker["range"] = 0;
		auto& general = classes[names[i]];
		general["class"] = i == 0 ? "commander" : "builder";
		general["metal"] = 100;
		general["range"] = 0;
	}
	const auto base = trees;
	for (const char* model : {"builders", "commander"}) {
		auto& document = trees["workers"][model];
		document = base;
		document["name"] = model;
	}
	trees["workers"]["commander"]["base_margin"] = -2.;
	const auto read = [&] { return WorkerRetreat::Read(entry, trees, units, classes); };
	const auto models = read();
	for (std::size_t i = 0; i < names.size(); ++i) {
		const auto& type = models->types.at(names[i]);
		EXPECT(!type.army && !type.defence && type.classIndex == static_cast<int>(i) + 7);
		EXPECT(models->Risk(type, {}) == (i == 0 ? 1.f / (1.f + std::exp(2.f)) : 0.5f));
	}
	const auto rejected = [&] {
		try {
			read();
			return false;
		} catch (const std::invalid_argument&) {
			return true;
		}
	};
	settings["cuts"]["ground"] = true;
	EXPECT(rejected());
	settings["cuts"]["ground"] = 0.5;
	trees["workers"]["builders"]["trees"][0]["feature"][0] = -1.5;
	EXPECT(rejected());
	trees["workers"]["builders"] = base;
	trees["workers"]["builders"]["name"] = "builders";
	const auto save = [&](Json::Value& part, const char* name, const Json::Value& document) {
		std::ofstream(folder / name) << document;
		part["file"] = name;
		part["sha256"] = reason8::HashFile((folder / name).string()).sha256;
	};
	save(manifest["unit_classes"], "unit_classes.json", classes);
	save(entry["units"], "retreat_units.json", units);
	save(entry["trees"], "retreat_trees.json", trees);
	std::ofstream(folder / "manifest.json") << manifest;
	learned = true;
	{ Game game; }
	EXPECT(Events("worker_retreat_mode").empty());
	logInputs = true;
	{
		circuit::CCircuitDef commander("armcom", true);
		Game game;
		frame = -1;  // Recoil can report the starting units before the first update.
		for (int id : {21, 22, 23}) {
			engineUnits[id].def = COMMANDER;
			game.Ai().AddUnit(id, &commander, game.Ai().GetBuilderManager());
		}
		reason8::ArmyControlUnitCreated(AI, 21);
		reason8::ArmyControlUnitChanged(AI, 21, UnitChange::FINISHED);
		reason8::ArmyControlUnitCreated(AI, 22);
		game.AdvanceTo(10);
		for (int id : {21, 22, 23}) {
			reason8::ArmyControlUnitDamaged(AI, {.unitId = id, .damage = 20.f, .weaponDefId = 1});
		}
		game.AdvanceTo(16);
	}
	EXPECT(EventsWith("worker_retreat_inputs", R"("role":"commander","life":0)") == 3);
	EXPECT(EventsWith("worker_retreat_score", R"("role":"commander","life":0)") == 3);
	{
		circuit::CCircuitDef builder("armck", true);
		Game game;
		auto* manager = game.Ai().GetBuilderManager();
		for (int id : {11, 12, 13, 14}) {
			engineUnits[id].def = BUILDER;
			game.Ai().AddUnit(id, &builder, manager);
			reason8::ArmyControlUnitCreated(AI, id);
			reason8::ArmyControlUnitChanged(AI, id, UnitChange::FINISHED);
		}
		engineUnits[12].health = 0.f;
		engineUnits[13].beingBuilt = true;
		auto* gadget = new circuit::IUnitTask(manager, circuit::IUnitTask::Priority::HIGH, circuit::IUnitTask::Type::PLAYER, -1);
		manager->AssignTask(game.Ai().GetTeamUnit(14), gadget);
		engineUnits[15] = {ENEMY, BUILDER};
		game.AdvanceTo(145);
		for (int id : {11, 12, 13, 14}) {
			reason8::ArmyControlUnitDamaged(AI, {.unitId = id, .damage = 20.f, .weaponDefId = 1});
		}
		game.AdvanceTo(151);
		reason8::ArmyControlUnitChanged(AI, 11, UnitChange::GIVEN_AWAY);
		reason8::ArmyControlUnitChanged(AI, 11, UnitChange::RECEIVED);
		game.AdvanceTo(166);
		reason8::ArmyControlUnitDamaged(AI, {.unitId = 11, .damage = 10.f, .weaponDefId = 1});
		game.AdvanceTo(196);
		EXPECT(game.Units().empty() && sent.empty());
		EXPECT(game.Ai().GetTeamUnit(11)->GetTask() == manager->GetIdleTask());
		manager->AssignTask(game.Ai().GetTeamUnit(14), manager->GetIdleTask());
		gadget->Release();
	}
	EXPECT(EventsWith("worker_retreat_score", R"("would_retreat":true)") == 3);
	EXPECT(EventsWith("worker_retreat_score", R"("life":151)") == 2);
	EXPECT(EventsWith("worker_retreat_inputs", R"("inputs":[100,100,0.2,0.2)") == 1);
	EXPECT(EventsWith("worker_retreat_inputs", R"("inputs":[100,null,0.1,0.1)") == 2);
	EXPECT(EventsWith("worker_retreat_inputs", ",0,0,0,0,0,0,0,0,1,8]") == 3);
	EXPECT(EventsWith("worker_retreat_totals", R"("rated":3)") == 1);
	EXPECT(EventsWith("general_retreats", R"("rated":0)") == 1);
	for (const char* model : {"builders", "commander"}) {
		install(model);
		trees["workers"][model]["inputs"][0] = "wrong";
		save(entry["trees"], "retreat_trees.json", trees);
		std::ofstream(folder / "manifest.json") << manifest;
		{ Game game; }
		EXPECT(EventsWith("notice", "worker_retreat_invalid") == 1 && Events("worker_retreat_mode").empty());
		EXPECT(EventsWith("general_retreats", R"("cut":0.8)") == 1);
		trees["workers"][model]["inputs"][0] = INPUT_NAMES.front();
	}
	install("partial");
	trees.removeMember("workers");
	save(entry["trees"], "retreat_trees.json", trees);
	std::ofstream(folder / "manifest.json") << manifest;
	{ Game game; }
	EXPECT(EventsWith("notice", "worker_retreat_invalid") == 1 && Events("worker_retreat_mode").empty());
	learned = false;
	logInputs = false;
	aiFolder = original;
}

}  // namespace

/* The army's memory of the enemy (ArmyAnswers.cpp), which the general reads and corrects. */
namespace reason8 {

std::vector<EnemyMemory::Remembered> ArmyRemembered(int, int, int, std::span<const int>) { return {}; }

bool NextOrderOwnsTask(int, int, const circuit::IUnitTask*) { return false; }

void ArmyForgetEnemy(int, int unitId) { forgotten.push_back(unitId); }

}  // namespace reason8

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_army_control <folder of the general>\n");
		return 2;
	}
	aiFolder = std::filesystem::absolute("test_army_control_ai").string();
	eventFolder = std::filesystem::absolute("test_army_control_events").string();
	const std::filesystem::path general = std::filesystem::path(aiFolder) / "reason8" / "army_general";
	std::filesystem::remove_all(aiFolder);
	std::filesystem::create_directories(general);
	std::filesystem::copy(argv[1], general);

	CheckAGeneralThatFailsForAMomentKeepsTheArmy();
	CheckAnArmyWhoseGeneralKeepsFailingGoesBackToBarb();
	CheckOrdersHeldAtTheFailureAreWithdrawn();
	CheckAUnitToldToStayGetsNoHeldOrderToLeave();
	CheckAHeldOrderToTheCellAUnitCrossesIsKept();
	CheckAnEnemyGivenToTheTeamOrAnAllyIsForgottenAtOnce();
	CheckAUnitCapturedFromAnAllyIsAnEnemyAtOnce();
	CheckANewUnitIsUnfinishedWhateverHadItsId();
	CheckShadow(general);

	std::filesystem::remove_all(aiFolder);
	std::filesystem::remove_all(eventFolder);
	if (failures > 0) {
		std::fprintf(stderr, "test_army_control: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_army_control: all checks passed");
	return 0;
}
