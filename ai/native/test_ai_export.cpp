/* Which of our hooks each event of the engine reaches, and what is freed when an AI
 * ends: BARb's AIExport.cpp with AIExport.patch on it, between fakes of BARb
 * (tests/BarbFakes.h) and hooks that only write down their calls. test.sh runs it when
 * TEST_RECOIL_DIR names the engine's sources, patched by build.sh.
 *
 * GPL-2.0-or-later. */

#include "AIExport.h"
#include "BarbFakes.h"

#include "ArmyAnswers.h"
#include "ArmyControl.h"
#include "Governor.h"
#include "LiveState.h"
#include "NextOrder.h"
#include "UnifiedController.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define EXPECT(condition)                                                        \
	do {                                                                         \
		if (!(condition)) {                                                      \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures;                                                          \
		}                                                                        \
	} while (false)

using Calls = std::vector<std::string>;

constexpr int AI = 7;
constexpr int TEAM = 3, ALLY = 4, ENEMY = 5;
constexpr int UNIT = 11, OTHER = 12;

SSkirmishAICallback engine{};
Calls calls;  // of the hooks and of BARb's handler, in their order
bool ownArmyUnit = false;  // the unit that failed to move is one of our army control
bool unifiedPlayer = false;

struct Event {
	const char* name;
	int topic;
	const void* data;
	Calls hooks;  // of an AI that plays, besides the governor's before and BARb's handler after
};

const SUpdateEvent UPDATE{30};
const SUnitIdleEvent IDLE{UNIT};
const SCommandFinishedEvent COMMAND_DONE{UNIT, 1, COMMAND_UNIT_MOVE};
const SUnitCreatedEvent CREATED{UNIT, OTHER};
const SUnitFinishedEvent FINISHED{UNIT};
const SUnitDamagedEvent DAMAGED{UNIT, OTHER, 5.f, nullptr, 1, false};
const SUnitDestroyedEvent DESTROYED{.unit = UNIT, .attacker = OTHER, .weaponDefID = 1};
const SUnitCapturedEvent CAPTURED{.unitId = UNIT, .oldTeamId = TEAM, .newTeamId = ENEMY};
const SUnitCapturedEvent CAPTURED_FROM_ALLY{.unitId = UNIT, .oldTeamId = ALLY, .newTeamId = ENEMY};
const SUnitGivenEvent GIVEN{.unitId = UNIT, .oldTeamId = ALLY, .newTeamId = TEAM};
const SUnitGivenEvent GIVEN_TO_ALLY{.unitId = UNIT, .oldTeamId = ENEMY, .newTeamId = ALLY};
const SUnitMoveFailedEvent MOVE_FAILED{UNIT};
const SEnemyEnterLOSEvent ENTER_LOS{OTHER};
const SEnemyLeaveLOSEvent LEAVE_LOS{OTHER};
const SEnemyEnterRadarEvent ENTER_RADAR{OTHER};
const SEnemyLeaveRadarEvent LEAVE_RADAR{OTHER};
const SEnemyDestroyedEvent ENEMY_DESTROYED{OTHER, UNIT};
const SLuaMessageEvent LUA_MESSAGE{"a teammate's marker"};

const std::vector<Event> EVENTS = {
	{"update", EVENT_UPDATE, &UPDATE, {"NextOrderUpdate", "ArmyUpdate"}},
	{"unit idle", EVENT_UNIT_IDLE, &IDLE, {"NextOrderUnitIdle"}},
	{"command finished", EVENT_COMMAND_FINISHED, &COMMAND_DONE, {"NextOrderCommandFinished"}},
	{"unit created", EVENT_UNIT_CREATED, &CREATED, {"NextOrderUnitCreated", "ArmyUnitCreated"}},
	{"unit finished", EVENT_UNIT_FINISHED, &FINISHED, {"ArmyControlUnitChanged FINISHED"}},
	{"unit damaged", EVENT_UNIT_DAMAGED, &DAMAGED, {"UnitDamaged", "ArmyUnitDamaged"}},
	{"unit destroyed", EVENT_UNIT_DESTROYED, &DESTROYED,
		{"NextOrderUnitDestroyed", "ArmyUnitDestroyed", "ArmyControlUnitChanged DESTROYED"}},
	{"unit captured", EVENT_UNIT_CAPTURED, &CAPTURED,
		{"NextOrderUnitCaptured", "ArmyControlUnitChanged GIVEN_AWAY"}},
	{"an ally's unit captured", EVENT_UNIT_CAPTURED, &CAPTURED_FROM_ALLY, {}},
	{"unit given", EVENT_UNIT_GIVEN, &GIVEN, {"NextOrderUnitGiven own", "ArmyControlUnitChanged RECEIVED"}},
	{"unit given to an ally", EVENT_UNIT_GIVEN, &GIVEN_TO_ALLY,
		{"NextOrderUnitGiven ally's", "ArmyControlUnitChanged ALLY_RECEIVED"}},
	{"unit move failed", EVENT_UNIT_MOVE_FAILED, &MOVE_FAILED, {"ArmyControlMoveFailed"}},
	{"enemy enters sight", EVENT_ENEMY_ENTER_LOS, &ENTER_LOS,
		{"NextOrderEnemyEnterLOS", "ArmyEnemySeen", "ArmyControlEnemySight"}},
	{"enemy leaves sight", EVENT_ENEMY_LEAVE_LOS, &LEAVE_LOS,
		{"NextOrderEnemyLeaveLOS", "ArmyEnemyLeft", "ArmyControlEnemySight"}},
	{"enemy enters radar", EVENT_ENEMY_ENTER_RADAR, &ENTER_RADAR, {"ArmyEnemySeen"}},
	{"enemy leaves radar", EVENT_ENEMY_LEAVE_RADAR, &LEAVE_RADAR, {"ArmyEnemyLeft"}},
	{"enemy destroyed", EVENT_ENEMY_DESTROYED, &ENEMY_DESTROYED, {"NextOrderEnemyDestroyed", "ArmyEnemyDestroyed"}},
	{"Lua message", EVENT_LUA_MESSAGE, &LUA_MESSAGE, {}},
};

/* The calls of an event to an AI whose managers BARb has not made yet, or has freed: of
 * the hooks that use nothing of BARb's. */
Calls WithoutManagers(int topic)
{
	Calls expected = {"GovernorUnitEvent"};
	if (topic == EVENT_UPDATE) {
		expected.push_back("UpdateGovernor");
	}
	if (topic == EVENT_LUA_MESSAGE) {
		expected.push_back("ArmyMarker");
	}
	expected.push_back("BARb");
	return expected;
}

Calls WhilePlaying(const Event& event)
{
	Calls expected = WithoutManagers(event.topic);
	expected.insert(expected.end() - 1, event.hooks.begin(), event.hooks.end());
	return expected;
}

Calls CallsOf(int topic, const void* data)
{
	calls.clear();
	EXPECT(handleEvent(AI, topic, data) == 0);
	return calls;
}

void ExpectCalls(const char* when, const Event& event, const Calls& expected)
{
	const Calls got = CallsOf(event.topic, event.data);
	if (got == expected) {
		return;
	}
	++failures;
	std::fprintf(stderr, "%s, %s:", when, event.name);
	for (const std::string& call : got) {
		std::fprintf(stderr, " %s,", call.c_str());
	}
	std::fprintf(stderr, " expected");
	for (const std::string& call : expected) {
		std::fprintf(stderr, " %s,", call.c_str());
	}
	std::fputc('\n', stderr);
}

/* BARb frees its managers, its scripts and its units when it resigns, and the engine
 * goes on telling the AI of its team's events until the game releases it. */
void CheckOnlyAnAiThatPlaysReachesTheHooks()
{
	EXPECT(init(AI, &engine) == 0);
	for (const Event& event : EVENTS) {
		ExpectCalls("before the start", event, WithoutManagers(event.topic));
	}
	const SInitEvent start{};
	CallsOf(EVENT_INIT, &start);
	for (const Event& event : EVENTS) {
		ExpectCalls("playing", event, WhilePlaying(event));
	}
	circuit::CCircuitAI::onEvent = [](circuit::CCircuitAI& ai, int topic, const void*) {
		calls.push_back("BARb");
		if (topic == EVENT_UPDATE) {
			ai.Release();  // resigned since the last update
		}
		return 0;
	};
	ExpectCalls("the update of the resignation", EVENTS.front(), WhilePlaying(EVENTS.front()));
	ownArmyUnit = true;  // BARb is told of every unit again
	for (const Event& event : EVENTS) {
		ExpectCalls("resigned", event, WithoutManagers(event.topic));
	}
	ownArmyUnit = false;
	EXPECT(release(AI) == 0);
}

void CheckBarbIsNotToldOfAnArmyUnitThatFailedToMove()
{
	EXPECT(init(AI, &engine) == 0);
	const SInitEvent start{};
	CallsOf(EVENT_INIT, &start);
	ownArmyUnit = true;
	EXPECT((CallsOf(EVENT_UNIT_MOVE_FAILED, &MOVE_FAILED) == Calls{"GovernorUnitEvent", "ArmyControlMoveFailed"}));
	ownArmyUnit = false;
	EXPECT(release(AI) == 0);
}

/* BARb, its scripts and the other models give nothing while one network plays: they are
 * told of no event between the start and the release. */
void CheckTheUnifiedPlayerPlaysAlone()
{
	unifiedPlayer = true;
	calls.clear();
	EXPECT(init(AI, &engine) == 0);
	EXPECT((calls == Calls{"InstallGovernor", "InstallUnifiedPlayer"}));
	for (const Event& event : EVENTS) {
		ExpectCalls("before the start", event, WithoutManagers(event.topic));
	}
	const SInitEvent start{};
	EXPECT((CallsOf(EVENT_INIT, &start) == Calls{"GovernorUnitEvent", "BARb"}));
	for (const Event& event : EVENTS) {
		Calls expected = WithoutManagers(event.topic);
		expected.back() = "UnifiedPlayerEvent " + std::to_string(event.topic);
		ExpectCalls("the unified player playing", event, expected);
	}
	const SReleaseEvent end{};
	EXPECT((CallsOf(EVENT_RELEASE, &end) == Calls{"GovernorUnitEvent", "BARb"}));
	EXPECT(release(AI) == 0);
	unifiedPlayer = false;
}

/* The army's tasks belong to BARb's managers, and the scripts of the AI point at the
 * next orders and the live state, which end their hold on the governor. */
void CheckReleaseFreesEachPartAfterItsUsers()
{
	EXPECT(init(AI, &engine) == 0);
	const SInitEvent start{};
	CallsOf(EVENT_INIT, &start);
	EXPECT(circuit::CCircuitAI::alive == 1);
	calls.clear();
	EXPECT(release(AI) == 0);
	EXPECT((calls == Calls{"ReleaseUnifiedPlayer, AIs 1", "ReleaseArmy, AIs 1", "ReleaseNextOrder, AIs 0", "ReleaseLiveState, AIs 0",
		"ReleaseGovernor, AIs 0"}));
}

void Start()
{
	circuit::CCircuitAI::onEvent = [](circuit::CCircuitAI& ai, int topic, const void*) {
		calls.push_back("BARb");
		if (topic == EVENT_INIT) {
			ai.Init();
		}
		return 0;
	};
}

void Released(const char* what)
{
	calls.push_back(std::string(what) + ", AIs " + std::to_string(circuit::CCircuitAI::alive));
}

}  // namespace

namespace reason8 {

const SSkirmishAICallback* InstallGovernor(int, const SSkirmishAICallback* inner)
{
	calls.push_back("InstallGovernor");
	return inner;
}
void UpdateGovernor(int, int) { calls.push_back("UpdateGovernor"); }
void GovernorUnitEvent(int, int, const void*) { calls.push_back("GovernorUnitEvent"); }
void ReleaseGovernor(int) { Released("ReleaseGovernor"); }

void InstallUnifiedPlayer(int) { calls.push_back("InstallUnifiedPlayer"); }
bool UnifiedPlayerOn(int) { return unifiedPlayer; }
void UnifiedPlayerEvent(int, int topic, const void*)
{
	calls.push_back("UnifiedPlayerEvent " + std::to_string(topic));
}
void ReleaseUnifiedPlayer(int) { Released("ReleaseUnifiedPlayer"); }

void UnitDamaged(int, const SUnitDamagedEvent*) { calls.push_back("UnitDamaged"); }
void ReleaseLiveState(int) { Released("ReleaseLiveState"); }

void NextOrderUpdate(int, int) { calls.push_back("NextOrderUpdate"); }
void NextOrderUnitIdle(int, int) { calls.push_back("NextOrderUnitIdle"); }
void NextOrderCommandFinished(int, int, int) { calls.push_back("NextOrderCommandFinished"); }
void NextOrderUnitCreated(int, int, int) { calls.push_back("NextOrderUnitCreated"); }
void NextOrderUnitCaptured(int, int) { calls.push_back("NextOrderUnitCaptured"); }
void NextOrderUnitGiven(int, int, bool own)
{
	calls.push_back(std::string("NextOrderUnitGiven ") + (own ? "own" : "ally's"));
}
void NextOrderUnitDestroyed(int, int) { calls.push_back("NextOrderUnitDestroyed"); }
void NextOrderEnemyEnterLOS(int, int) { calls.push_back("NextOrderEnemyEnterLOS"); }
void NextOrderEnemyLeaveLOS(int, int) { calls.push_back("NextOrderEnemyLeaveLOS"); }
void NextOrderEnemyDestroyed(int, int) { calls.push_back("NextOrderEnemyDestroyed"); }
void ReleaseNextOrder(int) { Released("ReleaseNextOrder"); }

void ArmyMarker(int, const char*) { calls.push_back("ArmyMarker"); }
void ArmyUpdate(int, int) { calls.push_back("ArmyUpdate"); }
void ArmyUnitCreated(int, int) { calls.push_back("ArmyUnitCreated"); }
void ArmyUnitDamaged(int, const SUnitDamagedEvent*) { calls.push_back("ArmyUnitDamaged"); }
void ArmyUnitDestroyed(int, const SUnitDestroyedEvent*) { calls.push_back("ArmyUnitDestroyed"); }
void ArmyEnemySeen(int, int, bool) { calls.push_back("ArmyEnemySeen"); }
void ArmyEnemyLeft(int, int) { calls.push_back("ArmyEnemyLeft"); }
void ArmyEnemyDestroyed(int, int) { calls.push_back("ArmyEnemyDestroyed"); }
void ReleaseArmy(int) { Released("ReleaseArmy"); }

void ArmyControlUnitChanged(int, int, UnitChange change)
{
	const char* name = "";
	switch (change) {
		case UnitChange::CREATED: name = "CREATED"; break;
		case UnitChange::FINISHED: name = "FINISHED"; break;
		case UnitChange::DESTROYED: name = "DESTROYED"; break;
		case UnitChange::GIVEN_AWAY: name = "GIVEN_AWAY"; break;
		case UnitChange::RECEIVED: name = "RECEIVED"; break;
		case UnitChange::ALLY_RECEIVED: name = "ALLY_RECEIVED"; break;
	}
	calls.push_back(std::string("ArmyControlUnitChanged ") + name);
}

void ArmyControlEnemySight(int, int, bool) { calls.push_back("ArmyControlEnemySight"); }

bool ArmyControlMoveFailed(int, int)
{
	calls.push_back("ArmyControlMoveFailed");
	return ownArmyUnit;
}

}  // namespace reason8

int main()
{
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	for (const auto& check : {CheckOnlyAnAiThatPlaysReachesTheHooks, CheckBarbIsNotToldOfAnArmyUnitThatFailedToMove,
			 CheckTheUnifiedPlayerPlaysAlone, CheckReleaseFreesEachPartAfterItsUsers}) {
		Start();
		check();
	}
	if (failures > 0) {
		std::fprintf(stderr, "test_ai_export: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_ai_export: all checks passed");
	return 0;
}
