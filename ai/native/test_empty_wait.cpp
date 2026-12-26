/* Exercise the governor with real Recoil command structs and a mock engine.
 * After a native build, run separately from the engine-free tests:
 *
 *   native=data/native/2026.09.03
 *   g++ -std=c++20 -I"$native/recoil/rts" -I"$native/recoil/AI/Skirmish/BARb/src" \
 *       ai/native/test_empty_wait.cpp ai/native/Events.cpp -o /tmp/test_empty_wait && /tmp/test_empty_wait
 *
 * GPL-2.0-or-later. */

#include "Governor.cpp"  // inspect the actual throttle and action frames

#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {

using namespace reason8;
constexpr int AI = 1;
constexpr int UNIT = 17;
constexpr int TEAM = 1;
int frame;
std::vector<int> sent;
std::vector<int> observed;
float waitId = CMD_WAIT;
std::string aiFolder;    // the AI's data folder the engine names
std::vector<int> queue;  // the command ids in the unit's queue
int queueType;

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Engine_Version_getNormal = [](int) { return REASON8_ENGINE_TAG; };
	engine.Game_getCurrentFrame = [](int) { return frame; };
	engine.SkirmishAI_getTeamId = [](int id) { return id == AI ? TEAM : -1; };
	engine.SkirmishAI_Info_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, SKIRMISH_AI_PROPERTY_DATA_DIR) == 0 ? aiFolder.c_str() : "Reason8";
	};
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? "defer" : "off";
	};
	engine.Log_log = [](int, const char*) {};
	engine.Game_getPlayerTeam = [](int, int) { return -1; };
	engine.Game_getTeams = [](int) { return 2; };
	engine.Team_hasAIController = [](int, int team) { return team == TEAM; };
	engine.getNumSkirmishAIs = [](int) { return 1; };
	engine.Unit_getTeam = [](int, int) { return TEAM; };
	engine.Unit_getDef = [](int, int) { return 1; };
	engine.UnitDef_isBuilder = [](int, int) { return true; };
	engine.UnitDef_isAbleToMove = [](int, int) { return true; };
	engine.UnitDef_getSpeed = [](int, int) { return 1.f; };
	// what the governor reads to tell whose orders a command is (UnitClasses.h)
	engine.UnitDef_getBuildSpeed = [](int, int) { return 0.f; };
	engine.UnitDef_getCustomParams = [](int, int, const char**, const char**) { return 0; };
	engine.UnitDef_getWeaponMounts = [](int, int) { return 0; };
	engine.UnitDef_getBuildOptions = [](int, int, int*, int) { return 0; };
	engine.UnitDef_isAbleToFly = [](int, int) { return false; };
	engine.UnitDef_isMoveDataAvailable = [](int, int) { return false; };
	engine.UnitDef_getCategory = [](int, int) { return 0; };
	engine.Unit_CurrentCommand_getType = [](int, int) { return int(CCommandQueue::CommandQueueType); };
	engine.Unit_getCurrentCommands = [](int, int) { return 0; };
	engine.Engine_handleCommand = [](int, int, int, int topic, void*) {
		sent.push_back(topic);
		return 0;
	};
	return engine;
}

SCustomUnitCommand Cleanup()
{
	return {UNIT, -1, UNIT_COMMAND_OPTION_ALT_KEY | UNIT_COMMAND_OPTION_CONTROL_KEY, INT_MAX, CMD_REMOVE, &waitId, 1};
}

void Send(int topic, void* command)
{
	const auto& callback = governors.at(AI)->governed;
	const int result = callback.Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, topic, command);
	assert(result == 0);
}

const Tally& Start(const SSkirmishAICallback& engine)
{
	frame = 0;
	sent.clear();
	observed.clear();
	InstallGovernor(AI, &engine);
	SetCommandObserver(AI, [](int, const UnitCommand& command, const void*, bool) { observed.push_back(command.topic); });
	return governors.at(AI)->throttle->Total();
}

using UnitEvent = std::pair<int, const void*>;  // topic, data

void CheckAssignment(const SSkirmishAICallback& engine, bool keep, SCustomUnitCommand cleanup = Cleanup(),
	UnitEvent before = {})
{
	const auto& total = Start(engine);
	if (before.second != nullptr) {
		GovernorUnitEvent(AI, before.first, before.second);
	}
	Send(COMMAND_UNIT_CUSTOM, &cleanup);
	SBuildUnitCommand build{};
	build.unitId = UNIT;
	build.groupId = -1;
	build.toBuildUnitDefId = 162;
	Send(COMMAND_UNIT_BUILD, &build);
	assert(total.seen == (keep ? 2 : 1) && total.actions == 1 && total.sentAtOnce == total.seen);
	assert(sent.size() == size_t(total.seen) && (!keep || sent.front() == COMMAND_UNIT_CUSTOM));
	assert(sent == observed && sent.back() == COMMAND_UNIT_BUILD);
	ReleaseGovernor(AI);
}

/* Exhausts the opening burst with distinct orders to other units. */
void SpendBudget(const Tally& total)
{
	for (int index = 0; index < 5; ++index) {
		SBuildUnitCommand build{};
		build.unitId = index;
		build.groupId = -1;
		build.toBuildUnitDefId = index + 1;
		Send(COMMAND_UNIT_BUILD, &build);
	}
	while (frame < 15) {
		UpdateGovernor(AI, ++frame);
	}
	assert(total.actions == 5);
}

void CheckWait(const SSkirmishAICallback& engine, bool delayed)
{
	const auto& total = Start(engine);
	if (delayed) {
		SpendBudget(total);
	}
	SWaitUnitCommand wait{};
	wait.unitId = UNIT;
	wait.groupId = -1;
	Send(COMMAND_UNIT_WAIT, &wait);
	assert(GovernorHolds(AI, UNIT) == delayed);
	auto cleanup = Cleanup();
	Send(COMMAND_UNIT_CUSTOM, &cleanup);
	if (delayed) {
		assert(total.deferred >= 2 && sent.size() == 5);
	}
	while (frame < 150) {
		UpdateGovernor(AI, ++frame);
	}
	assert(sent == observed && sent.size() == (delayed ? 7 : 2));
	assert(sent[sent.size() - 2] == COMMAND_UNIT_WAIT && sent.back() == COMMAND_UNIT_CUSTOM);
	// The engine still reports an empty queue, even after dispatch.
	Send(COMMAND_UNIT_CUSTOM, &cleanup);
	assert(sent.size() == (delayed ? 8 : 3) && sent.back() == COMMAND_UNIT_CUSTOM);
	ReleaseGovernor(AI);
}

/* A factory or a turret: its queue is `queue`, of `queueType`. */
SSkirmishAICallback Building(bool ableToMove, int type, std::vector<int> commands)
{
	queueType = type;
	queue = std::move(commands);
	auto engine = Engine();
	engine.UnitDef_getSpeed = [](int, int) { return 0.f; };
	// BAR's factories can "move": they pass the order on to what they build
	engine.UnitDef_isAbleToMove = ableToMove ? [](int, int) { return true; } : [](int, int) { return false; };
	engine.Unit_CurrentCommand_getType = [](int, int) { return queueType; };
	engine.Unit_getCurrentCommands = [](int, int) { return int(queue.size()); };
	engine.Unit_CurrentCommand_getId = [](int, int, int index) { return queue.at(index); };
	return engine;
}

/* A building's cleanup is dropped only when its whole queue can be read and
 * holds no WAIT. */
void CheckBuildingQueues()
{
	constexpr int commandQueue = CCommandQueue::CommandQueueType;
	constexpr int buildQueue = CCommandQueue::BuildQueueType;
	for (const bool ableToMove : {false, true}) {
		CheckAssignment(Building(ableToMove, commandQueue, {}), false);
		CheckAssignment(Building(ableToMove, commandQueue, {CMD_REPAIR, CMD_FIGHT}), false);
		CheckAssignment(Building(ableToMove, buildQueue, {}), false);
		CheckAssignment(Building(ableToMove, buildQueue, {-101, -102}), false);
		for (const int wait : {CMD_WAIT, CMD_TIMEWAIT, CMD_DEATHWAIT, CMD_SQUADWAIT, CMD_GATHERWAIT}) {
			CheckAssignment(Building(ableToMove, buildQueue, {wait}), true);
			CheckAssignment(Building(ableToMove, buildQueue, {-101, -102, wait}), true);
		}
	}
	CheckAssignment(Building(true, buildQueue, std::vector<int>(MAX_QUEUE_SCAN, -101)), false);
	CheckAssignment(Building(true, buildQueue, std::vector<int>(MAX_QUEUE_SCAN + 1, -101)), true);
	CheckAssignment(Building(true, CCommandQueue::NewUnitQueueType, {}), true);
	CheckAssignment(Building(true, -1, {}), true);  // no queue

	auto engine = Building(true, buildQueue, {-101});
	engine.Unit_getCurrentCommands = [](int, int) { return -1; };
	CheckAssignment(engine, true);
	engine.Unit_getCurrentCommands = nullptr;
	CheckAssignment(engine, true);
	engine = Building(true, buildQueue, {-101});
	engine.Unit_CurrentCommand_getId = nullptr;
	CheckAssignment(engine, true);
	engine = Building(true, buildQueue, {-101});
	engine.Unit_CurrentCommand_getType = nullptr;
	CheckAssignment(engine, true);
	engine = Building(true, buildQueue, {-101});
	engine.UnitDef_isAbleToMove = nullptr;
	CheckAssignment(engine, true);
}

/* Who else may have given the building a WAIT, and which modes and builds
 * leave the cleanup alone. */
void CheckBuildingOwners()
{
	const auto factory = [] { return Building(true, CCommandQueue::BuildQueueType, {-101}); };
	auto engine = factory();
	engine.Unit_getTeam = [](int, int) { return TEAM + 1; };
	CheckAssignment(engine, true);
	engine = factory();
	engine.Game_getPlayerTeam = [](int, int player) { return player == 0 ? TEAM : -1; };
	CheckAssignment(engine, true);
	engine = factory();
	engine.Engine_Version_getNormal = [](int) { return "other"; };
	CheckAssignment(engine, true);
	engine = factory();
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? "count" : "off";
	};
	CheckAssignment(engine, true);

	const SUnitGivenEvent given{UNIT, TEAM + 1, TEAM};
	const SUnitCapturedEvent captured{UNIT, TEAM + 1, TEAM};
	const SUnitGivenEvent otherUnit{UNIT + 1, TEAM + 1, TEAM};
	const SUnitGivenEvent otherTeam{UNIT, TEAM + 1, TEAM + 2};
	CheckAssignment(factory(), true, Cleanup(), {EVENT_UNIT_GIVEN, &given});
	CheckAssignment(factory(), true, Cleanup(), {EVENT_UNIT_CAPTURED, &captured});
	CheckAssignment(factory(), false, Cleanup(), {EVENT_UNIT_GIVEN, &otherUnit});
	CheckAssignment(factory(), false, Cleanup(), {EVENT_UNIT_GIVEN, &otherTeam});
	CheckAssignment(Engine(), false, Cleanup(), {EVENT_UNIT_GIVEN, &given});  // a mobile unit, as before
}

/* A cleanup keeps its place behind an order held for the same building. */
void CheckBuildingWithHeldOrder()
{
	const auto engine = Building(true, CCommandQueue::BuildQueueType, {-101});
	const auto& total = Start(engine);
	SpendBudget(total);
	SBuildUnitCommand build{};
	build.unitId = UNIT;
	build.groupId = -1;
	build.toBuildUnitDefId = 162;
	Send(COMMAND_UNIT_BUILD, &build);
	assert(GovernorHolds(AI, UNIT));
	auto cleanup = Cleanup();
	Send(COMMAND_UNIT_CUSTOM, &cleanup);
	assert(total.seen == 7 && governors.at(AI)->throttle->Held() == 2);
	ReleaseGovernor(AI);
}

/* BARbLimited sends every cleanup to a building, and still none to a mobile
 * unit with an empty queue. */
void CheckLimitsOnly()
{
	namespace fs = std::filesystem;
	std::string pattern = (fs::temp_directory_path() / "reason8_test_empty_wait_XXXXXX").string();
	const fs::path folder = ::mkdtemp(pattern.data());
	fs::create_directories((folder / CHEATING_MARKER).parent_path());
	std::ofstream(folder / CHEATING_MARKER) << "BARbLimited\n";
	aiFolder = folder.string();
	CheckAssignment(Building(false, CCommandQueue::CommandQueueType, {}), true);
	CheckAssignment(Building(true, CCommandQueue::BuildQueueType, {}), true);
	CheckAssignment(Building(true, CCommandQueue::BuildQueueType, {-101}), true);
	CheckAssignment(Engine(), false);
	const SUnitGivenEvent given{UNIT, TEAM + 1, TEAM};
	CheckAssignment(Engine(), false, Cleanup(), {EVENT_UNIT_GIVEN, &given});
	CheckWait(Engine(), true);
	aiFolder.clear();
	fs::remove_all(folder);
}

}  // namespace

int main()
{
	CheckAssignment(Engine(), false);
	for (const bool delayed : {false, true}) {
		CheckWait(Engine(), delayed);
		CheckWait(Building(true, CCommandQueue::BuildQueueType, {}), delayed);
	}
	CheckBuildingQueues();
	CheckBuildingOwners();
	CheckBuildingWithHeldOrder();
	CheckLimitsOnly();

	auto engine = Engine();
	engine.Unit_getCurrentCommands = [](int, int) { return -1; };
	CheckAssignment(engine, true);
	engine.Unit_getCurrentCommands = [](int, int) { return 1; };
	CheckAssignment(engine, true);
	engine = Engine();
	engine.Unit_CurrentCommand_getType = nullptr;
	CheckAssignment(engine, true);
	engine.Unit_CurrentCommand_getType = [](int, int) { return -1; };
	CheckAssignment(engine, true);
	engine.Unit_CurrentCommand_getType = [](int, int) { return int(CCommandQueue::BuildQueueType); };
	CheckAssignment(engine, true);
	engine = Engine();
	engine.Unit_getTeam = [](int, int) { return TEAM + 1; };
	CheckAssignment(engine, true);
	engine = Engine();
	engine.Game_getPlayerTeam = [](int, int player) { return player == MAX_PLAYERS - 1 ? TEAM : -1; };
	CheckAssignment(engine, true);
	engine = Engine();
	engine.getNumSkirmishAIs = [](int) { return 2; };
	// An unused slot can make team zero appear occupied. Only a known
	// controller there rules out a second AI on our team.
	engine.Team_hasAIController = [](int, int) { return true; };
	CheckAssignment(engine, true);
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	CheckAssignment(engine, true);
	engine.SkirmishAI_getTeamId = [](int id) { return id == 0 ? 0 : TEAM; };
	CheckAssignment(engine, false);  // stock BARb on team zero
	engine = Engine();
	engine.Engine_Version_getNormal = [](int) { return "other"; };
	CheckAssignment(engine, true);
	engine = Engine();
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? "count" : "off";
	};
	CheckAssignment(engine, true);

	auto cleanup = Cleanup();
	cleanup.timeOut = 10;
	CheckAssignment(Engine(), true, cleanup);
	cleanup = Cleanup();
	cleanup.options = UNIT_COMMAND_OPTION_ALT_KEY;
	CheckAssignment(Engine(), true, cleanup);
	float ids[] = {CMD_WAIT, CMD_MOVE};
	cleanup = Cleanup();
	cleanup.params = ids;
	cleanup.params_size = 2;
	CheckAssignment(Engine(), true, cleanup);
	cleanup.params = ids + 1;
	cleanup.params_size = 1;
	CheckAssignment(Engine(), true, cleanup);

	for (int commandId : {CMD_WAIT, CMD_TIMEWAIT, CMD_INSERT}) {
		engine = Engine();
		const auto& total = Start(engine);
		float commandParameters[] = {0, CMD_WAIT, 0};
		SCustomUnitCommand custom{UNIT, -1, 0, INT_MAX, commandId, commandParameters, 3};
		Send(COMMAND_UNIT_CUSTOM, &custom);
		cleanup = Cleanup();
		Send(COMMAND_UNIT_CUSTOM, &cleanup);
		assert(sent.size() == 2 && total.actions == 1);
		ReleaseGovernor(AI);
	}
}
