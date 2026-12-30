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

enum Def { RAIDER = 1, BUILDER, COMMANDER, AIR, REZBOT, DEFS = REZBOT };
const std::array<const char*, DEFS + 1> DEF_NAMES = {"", "armpw", "armck", "armcom", "armca", "armrectr"};

struct EngineUnit {
	int team = TEAM;
	int def = RAIDER;
	float x = 500.f, z = 600.f;
	bool beingBuilt = false;
	int commands = 0;  // in its queue: none is idle
	float health = 100.f;
	int command = 16;
	int tag = 0;
	int moveDelay = 0;
	int delivery = -1;
	std::array<float, 3> pending{}, destination{};

	void DeliverMove()
	{
		delivery = -1;
		commands = 1;
		command = reason8::MOVE_COMMAND_ID;
		destination = pending;
		++tag;
	}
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
bool rejectMoves = false;
std::unique_ptr<reason8::retreat::WorkerMoves> workerMoves;

struct Work final : reason8::retreat::WorkerOrders {
	circuit::IUnitTask* owned = nullptr;
	bool reachable = true;
	int ended = 0;
	bool OwnsTask(int, const circuit::IUnitTask* task) const override { return owned == task; }
	void LeaveWork(circuit::CCircuitUnit* unit) override
	{
		EXPECT(owned && unit->GetTask() == owned);
		EXPECT(!AnyMove(unit->GetId()));
		owned->RemoveAssignee(unit);
		owned = nullptr;
		++ended;
	}
	bool CanStand(circuit::CCircuitUnit*, springai::AIFloat3&) override { return reachable; }

	static bool AnyMove(int id)
	{
		return std::ranges::any_of(sent, [&](const Sent& order) {
			return order.unit == id && order.topic == COMMAND_UNIT_MOVE;
		});
	}
};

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
			const auto* move = static_cast<SMoveUnitCommand*>(data);
			unit = move->unitId;
			if (workerMoves) {
				EXPECT(move->options == 0);
				if (rejectMoves) {
					return -1;
				}
				auto& worker = engineUnits[unit];
				std::copy_n(move->toPos_posF3, 3, worker.pending.begin());
				worker.delivery = frame + worker.moveDelay;
				if (!worker.moveDelay) {
					worker.DeliverMove();
				}
			}
		} else if (topic == COMMAND_UNIT_STOP) {
			unit = static_cast<SStopUnitCommand*>(data)->unitId;
			engineUnits[unit].commands = 0;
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
	engine.Unit_CurrentCommand_getId = [](int, int id, int) { return UnitOf(id) ? UnitOf(id)->command : COMMAND_FIGHT_ID; };
	engine.Unit_CurrentCommand_getTag = [](int, int id, int) { return engineUnits.at(id).tag; };
	engine.Unit_CurrentCommand_getParams = [](int, int id, int, float* parameters, int) {
		const auto& unit = engineUnits.at(id);
		std::ranges::copy(unit.command == reason8::MOVE_COMMAND_ID ? unit.destination : FAR_CORNER, parameters);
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
	explicit Game(Work* work = nullptr)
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
		if (work) {
			workerMoves = std::make_unique<reason8::retreat::WorkerMoves>(ai.get(), *work);
		}
		reason8::StartArmyControl(ai.get());
		EXPECT(reason8::OwnControllerHasArmy(AI));
	}

	~Game()
	{
		reason8::ReleaseArmyControl(AI);
		ai.reset();
		workerMoves.reset();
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
			for (auto& [id, unit] : engineUnits) {
				if (unit.delivery == frame) {
					unit.DeliverMove();
				}
			}
			reason8::UpdateGovernor(AI, frame);
			if (workerMoves) {
				workerMoves->Update(frame);
			}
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

circuit::CCircuitUnit* AddWorker(Game& game, int id, Def def, circuit::CCircuitDef& type)
{
	engineUnits[id].def = def;
	auto* unit = game.Ai().AddUnit(id, &type, game.Ai().GetBuilderManager());
	reason8::ArmyControlUnitCreated(AI, id);
	reason8::ArmyControlUnitChanged(AI, id, UnitChange::FINISHED);
	return unit;
}

void HitWorker(int id)
{
	reason8::ArmyControlUnitDamaged(AI, {.unitId = id, .damage = 20.f, .weaponDefId = 1});
}

void CheckRetreatFire()
{
	for (const bool commander : {false, true}) {
		circuit::CCircuitDef armed(commander ? "armcom" : "decoy", true);
		Work work;
		Game game(&work);
		const auto def = commander ? COMMANDER : BUILDER;
		auto* unit = AddWorker(game, 11, def, armed);
		unit->armed = true;
		circuit::CDGunAction::attempts = 0;
		game.Ai().GetInflMap()->enemy = 1.f;
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(30);
		EXPECT(circuit::CDGunAction::attempts == int(commander));
		if (!commander) {
			continue;
		}
		EXPECT(circuit::CDGunAction::range == unit->GetDGunRange());
		engineUnits[11].command = reason8::MANUAL_FIRE_COMMAND_ID;
		game.AdvanceTo(31);
		EXPECT(sent.size() == 1);
		unit->ready = false;
		engineUnits[11].moveDelay = 30;
		workerMoves->ShotFinished(11, 31);
		engineUnits[11].commands = 0;
		game.AdvanceTo(32);
		EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_MOVE);
		game.AdvanceTo(61);
		EXPECT(engineUnits[11].commands == 0 && sent.size() == 2);
		EXPECT(unit->GetTask()->GetType() == circuit::IUnitTask::Type::PLAYER);
		unit->ready = true;
		game.AdvanceTo(90);
		EXPECT(circuit::CDGunAction::attempts == 2);
		engineUnits[11].command = reason8::MANUAL_FIRE_COMMAND_ID;
		game.AdvanceTo(90 + reason8::D_GUN_EXPIRES_FRAMES);
		engineUnits[11].commands = 0;
		game.AdvanceTo(frame + 1);
		EXPECT(sent.size() == 3 && sent.back().topic == COMMAND_UNIT_MOVE);
		game.AdvanceTo(245);
		reason8::ArmyControlUnitChanged(AI, 11, UnitChange::DESTROYED);
		game.Ai().RemoveUnit(11);
		workerMoves->ShotFinished(11, 245);
		game.AdvanceTo(246);
		EXPECT(sent.size() == 3);
	}
	{
		circuit::CCircuitDef commander("armcom", true);
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, COMMANDER, commander);
		unit->armed = true;
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(30);
		workerMoves->ShotFinished(11, 30);
		engineUnits[11].commands = 0;
		rejectMoves = true;
		game.AdvanceTo(31);
		rejectMoves = false;
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
		EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_STOP);
	}
	EXPECT(EventsWith("worker_retreat", "rejected") == 1);
}

void CheckDelayedWorkerMoves()
{
	using Task = circuit::IUnitTask;
	circuit::CCircuitDef builder("armck", true);
	for (const int outgoing : {0, COMMAND_FIGHT_ID, reason8::MOVE_COMMAND_ID}) {
		{
			Work work;
			Game game(&work);
			auto* unit = AddWorker(game, 11, BUILDER, builder);
			auto& queue = engineUnits[11];
			queue.moveDelay = 30;
			queue.commands = outgoing != 0;
			queue.command = outgoing;
			game.AdvanceTo(10);
			HitWorker(11);
			game.AdvanceTo(16);
			auto* retreat = unit->GetTask();
			EXPECT(retreat->GetType() == Task::Type::PLAYER);
			retreat->OnUnitMoveFailed(unit);
			EXPECT(retreat->moveFailures == 0);
			unit->position.x = 30.f;
			EXPECT(reason8::WorkerMoveFailed(AI, 11));
			game.AdvanceTo(31);
			workerMoves->Check(unit, 0, {}, 30);  // the threat has cleared before delivery
			EXPECT(sent.size() == 1 && unit->GetTask() == retreat);
			game.AdvanceTo(46);
			EXPECT(queue.command == reason8::MOVE_COMMAND_ID);
			EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
			EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_STOP);
		}
		EXPECT(EventsWith("worker_retreat", "moved") == 0);
		EXPECT(EventsWith("worker_retreat", "arrival") == 0);
		EXPECT(EventsWith("worker_retreat", "failed") == 0);
		EXPECT(EventsWith("worker_retreat", "clear") == 1);
	}
	for (const bool finished : {false, true}) {
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		engineUnits[11].moveDelay = 30;
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(16);
		engineUnits[11].delivery = -1;
		game.AdvanceTo(45);
		if (finished) {
			workerMoves->MoveFinished(11);
		}
		game.AdvanceTo(46);
		if (!finished) {
			EXPECT(unit->GetTask()->GetType() == Task::Type::PLAYER);
			game.AdvanceTo(106);
		}
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
		EXPECT(sent.size() == 1);
	}
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.Ai().GetInflMap()->enemy = 1.f;
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(17);
		engineUnits[11].commands = 0;
		engineUnits[11].moveDelay = 30;
		EXPECT(reason8::WorkerMoveFailed(AI, 11));
		game.AdvanceTo(46);
		EXPECT(sent.size() == 2 && unit->GetTask()->GetType() == Task::Type::PLAYER);
		game.AdvanceTo(48);
		EXPECT(engineUnits[11].commands == 1);
	}
	EXPECT(EventsWith("worker_retreat", "retry") == 1);
	EXPECT(EventsWith("worker_retreat", "arrival") == 0);
}

void CheckWorkerTaskChanges()
{
	circuit::CCircuitDef builder("armck", true);
	{
		Work work;
		work.reachable = false;
		Game game(&work);
		AddWorker(game, 11, BUILDER, builder)->disarmed = true;
		game.AdvanceTo(17);
		HitWorker(11);
		game.AdvanceTo(61);
	}
	EXPECT(EventsWith("worker_retreat", "disarmed") == 1);
	EXPECT(EventsWith("worker_retreat", "trigger") == 1);
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		SpendTheBudget(game.Commands(), 200);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(reason8::GovernorHolds(AI, 11));
		unit->GetManager()->GetIdleTask()->AssignTo(unit);  // no RemoveAssignee callback
		game.AdvanceTo(17);
		EXPECT(!reason8::GovernorHolds(AI, 11) && !Work::AnyMove(11));
	}
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(reason8::WorkerMoveFailed(AI, 11));
		rejectMoves = true;
		game.AdvanceTo(17);
		rejectMoves = false;
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
		EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_STOP);
	}
	EXPECT(EventsWith("worker_retreat", "rejected") == 1);
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		unit->throwOnMove = true;
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(game.Ai().garbage == unit && sent.empty());
	}
	EXPECT(EventsWith("worker_retreat", "rejected") == 1);
	{
		Work work;
		Game game(&work);
		AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(46);
		work.reachable = false;
		HitWorker(11);
		game.AdvanceTo(61);
		workerMoves->Working(11);
	}
	EXPECT(EventsWith("worker_retreat", "clear") == 1);
	EXPECT(EventsWith("worker_retreat", "unreachable") == 1);
	EXPECT(EventsWith("worker_retreat", R"("stage":"work")") == 0);
}

void CheckLiveWorkers()
{
	using Task = circuit::IUnitTask;
	circuit::CCircuitDef builder("armck", true), commander("armcom", true), air("armca", true), rezbot("armrectr", true);
	{
		Work work;
		Game game(&work);
		auto* manager = game.Ai().GetBuilderManager();
		auto* worker = AddWorker(game, 11, BUILDER, builder);
		auto* gadget = AddWorker(game, 12, BUILDER, builder);
		auto* below = AddWorker(game, 13, COMMANDER, commander);
		auto* disabled = AddWorker(game, 14, AIR, air);
		auto* disarmed = AddWorker(game, 15, REZBOT, rezbot);
		disarmed->disarmed = true;
		EXPECT(reason8::LearnedWorkerRetreat(AI, worker));
		EXPECT(reason8::LearnedWorkerRetreat(AI, below));
		EXPECT(reason8::LearnedWorkerRetreat(AI, disarmed));
		EXPECT(!reason8::LearnedWorkerRetreat(AI, disabled));
		auto* owned = new Task(manager, Task::Priority::NORMAL, Task::Type::PLAYER, -1);
		work.owned = owned;
		manager->AssignTask(worker, owned);
		auto* player = new Task(manager, Task::Priority::NORMAL, Task::Type::PLAYER, -1);
		manager->AssignTask(gadget, player);
		game.AdvanceTo(10);
		for (int id : {11, 12, 13, 14}) {
			HitWorker(id);
		}
		game.AdvanceTo(16);
		EXPECT(game.Units().empty() && work.ended == 1 && owned->GetAssignees().empty());
		EXPECT(worker->GetTask()->GetType() == Task::Type::PLAYER && worker->GetManager() == manager);
		EXPECT(gadget->GetTask() == player && below->GetTask() == manager->GetIdleTask());
		EXPECT(sent.size() == 1 && sent.front().unit == 11 && sent.front().topic == COMMAND_UNIT_MOVE);
		EXPECT(manager->repairs == 1);
		game.AdvanceTo(17);
		worker->position.x = 100.f;
		engineUnits[11].health = 10.f;
		game.AdvanceTo(31);
		EXPECT(sent.size() == 1);
		game.AdvanceTo(46);
		EXPECT(worker->GetTask() == manager->GetIdleTask() && manager->GetIdleTask()->GetAssignees().contains(worker));
		EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_STOP);
		EXPECT(workerMoves->Returning(11) && !workerMoves->Returning(11));
		workerMoves->Working(11);
		workerMoves->Working(11);
		manager->AssignTask(gadget, manager->GetIdleTask());
		player->Release();
		owned->Release();
	}
	EXPECT(EventsWith("worker_retreat_mode", R"("mode":"live")") == 1);
	for (const auto* stage : {"trigger", "sent", "moved", "clear", "work", "disarmed"}) {
		EXPECT(EventsWith("worker_retreat", std::string("\"stage\":\"") + stage + "\"") == 1);
	}
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, REZBOT, rezbot);
		auto* manager = game.Ai().GetBuilderManager();
		auto* shared = new Task(manager, Task::Priority::NORMAL, Task::Type::BUILDER, -1);
		manager->AssignTask(unit, shared);
		manager->AssignTask(AddWorker(game, 12, BUILDER, builder), shared);
		game.Ai().GetFactoryManager()->haven = {100.f, 0.f, 100.f};
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(shared->GetAssignees().size() == 1 && !shared->GetAssignees().contains(unit));
		EXPECT(reason8::WorkerMoveFailed(AI, 11));
		game.AdvanceTo(17);
		EXPECT(sent.size() == 2 && sent.back().topic == COMMAND_UNIT_MOVE);
		EXPECT(reason8::WorkerMoveFailed(AI, 11));
		game.AdvanceTo(31);
		EXPECT(!reason8::WorkerMoveFailed(AI, 11));
		EXPECT(unit->GetTask() == manager->GetIdleTask());
		EXPECT(sent.size() == 3 && sent.back().topic == COMMAND_UNIT_STOP);
		shared->RemoveAssignee(game.Ai().GetTeamUnit(12));
		shared->Release();
	}
	EXPECT(EventsWith("worker_retreat", "retry") == 1 && EventsWith("worker_retreat", "failed") == 1);
	for (const bool reachable : {false, true}) {
		Work work;
		work.reachable = reachable;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		rejectMoves = true;
		HitWorker(11);
		game.AdvanceTo(31);
		rejectMoves = false;
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
		EXPECT(reachable ? sent.size() == 1 && sent.front().topic == COMMAND_UNIT_STOP : sent.empty());
		EXPECT(game.Ai().GetBuilderManager()->repairs == 0);
	}
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		SpendTheBudget(game.Commands(), 200);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(reason8::GovernorHolds(AI, 11) && reason8::WorkerMoveFailed(AI, 11));
		game.AdvanceTo(17);
		EXPECT(unit->GetTask()->GetType() == Task::Type::PLAYER && !Work::AnyMove(11));
		reason8::ArmyControlUnitChanged(AI, 11, UnitChange::GIVEN_AWAY);
		EXPECT(!reason8::GovernorHolds(AI, 11) && !workerMoves->Returning(11));
		reason8::ArmyControlUnitChanged(AI, 11, UnitChange::RECEIVED);
		game.AdvanceTo(61);
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
	}
	{
		Work work;
		Game game(&work);
		auto* unit = AddWorker(game, 11, BUILDER, builder);
		game.Ai().GetInflMap()->enemy = 1.f;
		game.AdvanceTo(10);
		game.Add(10);
		HitWorker(11);
		game.AdvanceTo(46);
		EXPECT(Work::AnyMove(11) && unit->GetTask()->GetType() == Task::Type::PLAYER);
		FailDecisions(game, 3);
		EXPECT(!reason8::LearnedWorkerRetreat(AI, unit));
		EXPECT(unit->GetTask() == unit->GetManager()->GetIdleTask());
		EXPECT(!sent.empty() && sent.back().topic == COMMAND_UNIT_STOP);
	}
	EXPECT(EventsWith("worker_retreat", "hand_back") == 1);
	logInputs = false;
	{
		Work work;
		Game game(&work);
		AddWorker(game, 11, BUILDER, builder);
		game.AdvanceTo(10);
		HitWorker(11);
		game.AdvanceTo(16);
		EXPECT(Work::AnyMove(11));
	}
	EXPECT(Events("worker_retreat_inputs").empty() && EventsWith("worker_retreat_totals", R"("rated":1)") == 1);
	logInputs = true;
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
	settings["cuts"].removeMember("air");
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
	CheckLiveWorkers();
	CheckDelayedWorkerMoves();
	CheckWorkerTaskChanges();
	install("fire");
	settings["cuts"]["commander"] = 0.1;
	std::ofstream(folder / "manifest.json") << manifest;
	CheckRetreatFire();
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
	install("army-only");
	auto army = manifest;
	army["retreat"].removeMember("workers");
	Json::Value armyUnits = units;
	armyUnits.removeMember("workers");
	save(army["retreat"]["units"], "retreat_units.json", armyUnits);
	save(army["retreat"]["trees"], "retreat_trees.json", base);
	std::ofstream(folder / "manifest.json") << army;
	{
		Work work;
		Game game(&work);
		circuit::CCircuitDef builder("armck", true);
		EXPECT(!reason8::LearnedWorkerRetreat(AI, AddWorker(game, 11, BUILDER, builder)));
	}
	EXPECT(Events("worker_retreat_mode").empty() && EventsWith("notice", "worker_retreat_invalid") == 0);
	install("partial");
	save(entry["units"], "retreat_units.json", units);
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

retreat::WorkerMoves* NextOrderWorkers(int) { return workerMoves.get(); }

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
