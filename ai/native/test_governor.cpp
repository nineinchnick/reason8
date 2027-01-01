/* Governor with the real Recoil event and command structs, without a game.
 * Run separately from the engine-free tests, after a native build:
 *
 *   native=data/native/2026.09.03
 *   g++ -std=c++20 -I"$native/recoil/rts" -I"$native/recoil/AI/Skirmish/BARb/src" \
 *       ai/native/test_governor.cpp ai/native/Events.cpp -o /tmp/test_governor && /tmp/test_governor
 *
 * GPL-2.0-or-later. */

#include "Governor.cpp"  // inspect action frames without exposing the throttle to the AI

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <tuple>

namespace {

using namespace reason8;
constexpr int AI = 3;
constexpr int TEAM = 8;
constexpr int LOST = 6;
constexpr int LIVE = 7;

// Five distinct orders at frame 0 are the whole opening burst: the one-second
// window paces the last three. Then the minute window spaces out the actions.
const std::vector<int> BURST = {0, 0, 5, 10, 15};
constexpr int BURST_SPENT = 15;
constexpr int SIXTH_ACTION = 82;
constexpr int SEVENTH_ACTION = 164;
constexpr int EIGHTH_ACTION = 246;

int frame;
int rejection;
using Delivery = std::tuple<int, int, int>;  // frame, unit, topic
std::vector<Delivery> sent;
std::vector<Delivery> observed;
std::string aiFolder;               // the AI's data folder the engine names
std::vector<std::string> logged;  // the engine log's lines

/* The unit of a command the engine gets, read from the topic's own struct; -1 for a command
 * to no unit. */
int UnitOf(int topic, const void* data)
{
	HeldCommand copy;
	return Copy(topic, data, copy) ? copy.command.unitId : -1;
}

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Engine_Version_getNormal = [](int) { return REASON8_ENGINE_TAG; };
	engine.Game_getCurrentFrame = [](int) { return frame; };
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	engine.SkirmishAI_Info_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, SKIRMISH_AI_PROPERTY_DATA_DIR) == 0 ? aiFolder.c_str() : "Reason8";
	};
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? "defer" : "off";
	};
	engine.Log_log = [](int, const char* line) { logged.emplace_back(line); };
	engine.Unit_getDef = [](int, int) { return 1; };
	engine.UnitDef_isBuilder = [](int, int) { return true; };
	engine.UnitDef_getSpeed = [](int, int) { return 1.f; };
	// what the governor reads to tell whose orders a command is (UnitClasses.h)
	engine.UnitDef_getBuildSpeed = [](int, int) { return 0.f; };
	engine.UnitDef_getCustomParams = [](int, int, const char**, const char**) { return 0; };
	engine.UnitDef_getWeaponMounts = [](int, int) { return 0; };
	engine.UnitDef_getBuildOptions = [](int, int, int*, int) { return 0; };
	engine.UnitDef_isAbleToFly = [](int, int) { return false; };
	engine.UnitDef_isMoveDataAvailable = [](int, int) { return false; };
	engine.UnitDef_getCategory = [](int, int) { return 0; };
	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		if (topic == COMMAND_SEND_UNITS) {
			auto& transfer = *static_cast<SSendUnitsCommand*>(data);
			assert(transfer.unitIds_size == 1);
			sent.emplace_back(frame, transfer.unitIds[0], topic);
			transfer.ret_sentUnits = transfer.receivingTeamId == TEAM ? 0 : 1;
			return 0;
		}
		const int unit = UnitOf(topic, data);
		sent.emplace_back(frame, unit, topic);
		return unit == LOST ? rejection : 0;
	};
	return engine;
}

void AdvanceTo(int end)
{
	while (frame < end) {
		UpdateGovernor(AI, ++frame);
	}
}

/* The action frames of the opening burst and of `later` actions. */
std::vector<int> BurstAnd(std::initializer_list<int> later)
{
	std::vector<int> frames = BURST;
	frames.insert(frames.end(), later);
	return frames;
}

void CheckLoss(int topic, const void* event, int error = 0)
{
	frame = 0;
	rejection = error;
	sent.clear();
	observed.clear();
	const auto engine = Engine();
	const auto* callback = InstallGovernor(AI, &engine);
	SetCommandObserver(AI, [](int when, const UnitCommand& command, const void*, bool) {
		observed.emplace_back(when, command.unitId, command.topic);
	});
	const auto& total = governors.at(AI)->throttle->Total();
	auto stop = [&](int unit, short options = 0) {
		SStopUnitCommand command{};
		command.unitId = unit;
		command.groupId = -1;
		command.options = options;
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &command);
	};

	stop(1);
	stop(2, UNIT_COMMAND_OPTION_SHIFT_KEY);
	stop(3, UNIT_COMMAND_OPTION_ALT_KEY);
	stop(4, UNIT_COMMAND_OPTION_CONTROL_KEY);
	stop(5, UNIT_COMMAND_OPTION_RIGHT_MOUSE_KEY);
	AdvanceTo(BURST_SPENT);
	assert(total.actionFrames == BURST);
	SWaitUnitCommand wait{};
	wait.unitId = LOST;
	wait.groupId = -1;
	callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_WAIT, &wait);
	stop(LIVE);
	assert(GovernorHolds(AI, LOST) && GovernorHolds(AI, LIVE));

	const SUnitGivenEvent incoming{LOST, 2, TEAM};
	const SUnitCreatedEvent created{LOST, LIVE};
	if (event != nullptr) {
		stop(LOST, UNIT_COMMAND_OPTION_SHIFT_KEY);  // also withdraw the queued tail
		GovernorUnitEvent(AI, topic, event);
		assert(!GovernorHolds(AI, LOST) && GovernorHolds(AI, LIVE));
		assert(total.withdrawn == 2 && total.actions == 5 && sent.size() == 5);
		if (topic != EVENT_UNIT_CREATED) {
			// BARb removes the old task inside its loss handler. Its settings
			// command must not refill the queue we just emptied.
			SSetMoveStateUnitCommand cleanup{};
			cleanup.unitId = LOST;
			cleanup.groupId = -1;
			callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_SET_MOVE_STATE, &cleanup);
			assert(!GovernorHolds(AI, LOST) && GovernorHolds(AI, LIVE));
			assert(total.withdrawn == 3 && total.actions == 5 && sent.size() == 5);
			if (topic == EVENT_UNIT_DESTROYED) {
				GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &created);
			} else {
				GovernorUnitEvent(AI, EVENT_UNIT_GIVEN, &incoming);
			}
		}
		// A new unit or a returning one can immediately receive fresh orders.
		stop(LOST, UNIT_COMMAND_OPTION_ALT_KEY);
	}
	const SUnitCapturedEvent incomingCapture{LIVE, 2, TEAM};
	const SUnitCapturedEvent otherTeam{LIVE, 2, 4};
	GovernorUnitEvent(AI, EVENT_UNIT_GIVEN, &incoming);
	GovernorUnitEvent(AI, EVENT_UNIT_CAPTURED, &incomingCapture);
	GovernorUnitEvent(AI, EVENT_UNIT_CAPTURED, &otherTeam);
	assert(GovernorHolds(AI, LOST) && GovernorHolds(AI, LIVE));

	AdvanceTo(SEVENTH_ACTION);
	assert(sent == observed && sent.size() == 7);
	assert(total.actionFrames == BurstAnd({SIXTH_ACTION, SEVENTH_ACTION}));
	assert(!GovernorHolds(AI, LOST) && !GovernorHolds(AI, LIVE));
	assert(total.dropped == 0 && total.collapsed == 0);
	assert(total.seen == total.sentAtOnce + total.sentLater + total.withdrawn);
	if (event != nullptr) {
		assert(sent[5] == Delivery(SIXTH_ACTION, LIVE, COMMAND_UNIT_STOP));
		assert(sent[6] == Delivery(SEVENTH_ACTION, LOST, COMMAND_UNIT_STOP));
		assert(total.withdrawn == (topic == EVENT_UNIT_CREATED ? 2 : 3) && total.failed == 0);
	} else {
		// With no loss notification, even a rejected dispatch stays charged.
		assert(sent[5] == Delivery(SIXTH_ACTION, LOST, COMMAND_UNIT_WAIT));
		assert(sent[6] == Delivery(SEVENTH_ACTION, LIVE, COMMAND_UNIT_STOP));
		assert(total.withdrawn == 0 && total.failed == 1);
	}
	// With room to spend, a cleanup must still never reach the engine.
	AdvanceTo(EIGHTH_ACTION);
	const SUnitDestroyedEvent death{LIVE, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &death);
	const long withdrawn = total.withdrawn;
	stop(LIVE);
	assert(total.withdrawn == withdrawn + 1 && total.actions == 7 && sent.size() == 7);
	assert(!GovernorHolds(AI, LIVE));
	const SUnitCapturedEvent returned{LIVE, 2, TEAM};
	GovernorUnitEvent(AI, EVENT_UNIT_CAPTURED, &returned);
	stop(LIVE);
	assert(total.actions == 8 && sent.back() == Delivery(EIGHTH_ACTION, LIVE, COMMAND_UNIT_STOP));
	ReleaseGovernor(AI);
}

void CheckArmyMoveExpiry()
{
	frame = 0;
	sent.clear();
	observed.clear();
	auto engine = Engine();
	engine.UnitDef_isBuilder = [](int, int) { return false; };
	engine.UnitDef_getBuildSpeed = [](int, int) { return 0.f; };
	static float route;
	route = 0;
	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		const int unit = UnitOf(topic, data);
		sent.emplace_back(frame, unit, topic);
		if (topic == COMMAND_UNIT_MOVE && unit == LIVE) {
			route = static_cast<SMoveUnitCommand*>(data)->toPos_posF3[0];
		}
		return unit == LOST ? -3 : 0;
	};
	const auto* callback = InstallGovernor(AI, &engine);
	SetCommandObserver(AI, [](int when, const UnitCommand& command, const void*, bool) {
		observed.emplace_back(when, command.unitId, command.topic);
	});
	const auto& total = governors.at(AI)->throttle->Total();
	auto move = [&](int unit, int lastFrame, float x) {
		float target[] = {x, 0, 0};
		SMoveUnitCommand command{unit, -1, 0, lastFrame, target};
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_MOVE, &command);
	};
	move(LIVE, INT_MAX, 100);
	// Spend the rest of the opening burst.
	for (int unit = 1; unit <= 4; ++unit) {
		SBuildUnitCommand build{};
		build.unitId = unit;
		build.groupId = -1;
		build.toBuildUnitDefId = unit;
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_BUILD, &build);
	}
	AdvanceTo(BURST_SPENT);
	constexpr int deadline = BURST_SPENT + 30;
	move(LIVE, deadline, 200);
	move(LOST, deadline, 300);
	move(8, SIXTH_ACTION, 400);
	const SUnitDestroyedEvent death{LOST, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &death);
	AdvanceTo(deadline);
	assert(GovernorHolds(AI, LIVE) && total.expired == 0 && total.withdrawn == 1);
	AdvanceTo(deadline + 1);
	assert(!GovernorHolds(AI, LIVE) && total.expired == 1 && total.actions == 5);
	AdvanceTo(SIXTH_ACTION);
	assert(sent.size() == 6 && sent.back() == Delivery(SIXTH_ACTION, 8, COMMAND_UNIT_MOVE));
	assert(route == 100 && sent == observed && total.seen == 8);
	assert(total.expired == 1 && total.withdrawn == 1 && total.collapsed == 0);
	assert(total.sentAtOnce + total.sentLater == 6 && total.failed == 0 && total.dropped == 0);
	assert(total.actionFrames == BurstAnd({SIXTH_ACTION}));
	AdvanceTo(SIXTH_ACTION + 1);
	int rejected = -1;
	SetCommandObserver(AI,
		[](int, const UnitCommand&, const void*, bool) { assert(false); },
		[&rejected](int when, const UnitCommand& command) {
			assert(when > SIXTH_ACTION + 1 && command.topic == COMMAND_UNIT_MOVE);
			rejected = command.unitId;
		});
	const SUnitCreatedEvent reused{LOST, LIVE};
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &reused);
	MarkCommands(AI, true);
	move(LOST, INT_MAX, 500);
	MarkCommands(AI, false);
	assert(GovernorHolds(AI, LOST) && rejected == -1);
	AdvanceTo(SEVENTH_ACTION);
	assert(!GovernorHolds(AI, LOST) && rejected == LOST && total.failed == 1);
	ReleaseGovernor(AI);
}

void CheckMoveScope()
{
	for (const char* mode : {"off", "count", "defer"}) {
		frame = 10;
		sent.clear();
		auto engine = Engine();
		static const char* selected;
		selected = mode;
		engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
			return std::strcmp(key, "command_budget") == 0 ? selected : "off";
		};
		engine.Unit_getDef = [](int, int unit) { return unit; };
		engine.UnitDef_isBuilder = [](int, int def) { return def == 1; };
		engine.UnitDef_getBuildSpeed = [](int, int def) { return def == 2 ? 1.f : 0.f; };
		engine.UnitDef_getSpeed = [](int, int def) { return def == 3 ? 0.f : 1.f; };
		const auto* callback = InstallGovernor(AI, &engine);
		float target[] = {10, 0, 10};
		SMoveUnitCommand move{LIVE, -1, 0, frame - 1, target};
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_MOVE, &move);
		const bool defer = std::strcmp(mode, "defer") == 0;
		assert(sent.empty() == defer);
		if (defer) {
			assert(governors.at(AI)->throttle->Total().actions == 0);
		}
		for (int unit : {1, 2, 3, LIVE}) {
			move.unitId = unit;
			move.options = unit == LIVE ? UNIT_COMMAND_OPTION_SHIFT_KEY : 0;
			callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_MOVE, &move);
			assert(sent.back() == Delivery(frame, unit, COMMAND_UNIT_MOVE));
		}
		AdvanceTo(frame + SPAM_FRAMES);  // the one-second window allows two actions at once
		SFightUnitCommand fight{LIVE, -1, 0, frame - 1, target};
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_FIGHT, &fight);
		assert(sent.back() == Delivery(frame, LIVE, COMMAND_UNIT_FIGHT));
		if (auto& throttle = governors.at(AI)->throttle) {
			assert(throttle->Total().expired == defer && throttle->Total().actions == 3);
		}
		ReleaseGovernor(AI);
	}
}

void CheckBuildRecovery()
{
	frame = 0;
	sent.clear();
	observed.clear();
	auto engine = Engine();
	static int head;
	head = 17;
	engine.Unit_getPos = [](int, int, float* position) {
		position[0] = 10;
		position[1] = 20;
		position[2] = 20;
	};
	engine.Unit_getTeam = [](int, int) { return TEAM; };
	engine.Unit_getCurrentCommands = [](int, int) { return 1; };
	engine.Unit_CurrentCommand_getTag = [](int, int, int) { return head; };
	engine.Unit_CurrentCommand_getId = [](int, int, int) { return -101; };
	const auto* callback = InstallGovernor(AI, &engine);
	auto& governor = *governors.at(AI);
	const auto& total = governor.throttle->Total();
	SetCommandObserver(AI, [](int when, const UnitCommand& command, const void* data, bool) {
		observed.emplace_back(when, command.unitId, command.topic);
		if (command.topic == COMMAND_UNIT_CUSTOM) {
			const auto& insert = *static_cast<const SCustomUnitCommand*>(data);
			assert(insert.cmdId == CMD_INSERT && insert.options == UNIT_COMMAND_OPTION_SHIFT_KEY && insert.timeOut >= when);
			assert(insert.params_size == 6 && insert.params[0] == head && insert.params[1] == CMD_MOVE);
			assert(insert.params[2] == 0 && insert.params[3] == 10 && insert.params[4] == 20 && insert.params[5] == 21);
		}
	});
	auto build = [&](int unit, int def, short options) {
		SBuildUnitCommand command{};
		command.unitId = unit;
		command.groupId = -1;
		command.options = options;
		command.toBuildUnitDefId = def;
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_BUILD, &command);
	};
	for (int unit = 1; unit <= 5; ++unit) {
		build(unit, unit, 0);
	}
	AdvanceTo(BURST_SPENT);
	build(LIVE, 101, UNIT_COMMAND_OPTION_SHIFT_KEY);
	build(LIVE, 101, UNIT_COMMAND_OPTION_SHIFT_KEY);
	constexpr int deadline = BURST_SPENT + 30;
	BuildRecovery expired{head, deadline, 10, 20, 30, -101};
	BuildRecovery waiting{head, deadline, 10, 20, 30, -101};
	for (int when = BURST_SPENT; when <= deadline + 1; ++when) {
		AdvanceTo(when);
		expired.TrySend(AI, LIVE);
		waiting.TrySend(AI, 99);  // no held builds, but no available action
	}
	assert(!expired.tag && !waiting.tag && governor.throttle->Held() == 2);
	assert(total.actions == 5 && total.collapsed == 0 && total.seen == 7);
	AdvanceTo(SIXTH_ACTION);
	assert(total.actions == 6 && sent.size() == 7 && !GovernorHolds(AI, LIVE));
	assert(sent[5] == Delivery(SIXTH_ACTION, LIVE, COMMAND_UNIT_BUILD) && sent[6] == sent[5]);

	assert(!expired.Covers(head));  // a fresh failure of this same build can retry
	AdvanceTo(SIXTH_ACTION + 28);
	BuildRecovery current{head, SEVENTH_ACTION + 7, 10, 20, 30, -101};
	current.TrySend(AI, LIVE);
	assert(current.Covers(head) && current.tag == head);
	AdvanceTo(SEVENTH_ACTION);
	current.TrySend(AI, LIVE);
	assert(current.Covers(head) && !current.tag && sent.size() == 8);
	assert(sent.back() == Delivery(SEVENTH_ACTION, LIVE, COMMAND_UNIT_CUSTOM));
	assert(sent == observed && total.actions == 7 && total.actionFrames.back() == SEVENTH_ACTION);
	assert(!governor.possibleWait.contains(LIVE));

	AdvanceTo(SEVENTH_ACTION + 27);
	BuildRecovery replaced{head, EIGHTH_ACTION + 7, 10, 20, 30, -101};
	replaced.TrySend(AI, LIVE);
	assert(replaced.tag == head && !GovernorHolds(AI, LIVE));
	++head;
	AdvanceTo(EIGHTH_ACTION + 1);
	replaced.TrySend(AI, LIVE);
	assert(!replaced.tag && sent.size() == 8);
	const SUnitDestroyedEvent death{LIVE, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &death);
	BuildRecovery lost{head, EIGHTH_ACTION + 7, 10, 20, 30, -101};
	lost.TrySend(AI, LIVE);
	assert(!lost.tag && sent.size() == 8 && total.actions == 7);
	ReleaseGovernor(AI);
}

void CheckTransferPriority()
{
	frame = 0;
	sent.clear();
	observed.clear();
	auto engine = Engine();
	engine.Unit_getTeam = [](int, int) { return TEAM; };
	const auto* callback = InstallGovernor(AI, &engine);
	auto& governor = *governors.at(AI);
	const auto& total = governor.throttle->Total();
	SetCommandObserver(AI, [](int when, const UnitCommand& command, const void*, bool) {
		observed.emplace_back(when, command.unitId, command.topic);
	});
	auto build = [&](int unit) {
		SBuildUnitCommand command{};
		command.unitId = unit;
		command.groupId = -1;
		command.toBuildUnitDefId = unit;
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_BUILD, &command);
	};
	for (int unit = 1; unit <= 5; ++unit) {
		build(unit);
	}
	AdvanceTo(BURST_SPENT);
	assert(total.actions == 5 && !TransferFits(AI, LIVE, frame));
	build(LIVE);
	constexpr int backlog = 2048;  // twice the former eviction threshold
	for (int index = 1; index < backlog; ++index) {
		build(100 + index);
	}
	assert(governor.throttle->Held() == backlog);
	assert(!SendTransfer(AI, LIVE, 2) && sent.size() == 5);
	bool pending = true;
	SetTransferRetry(AI, [&](int when) {
		if (pending && TransferFits(AI, LIVE, when)) {
			assert(SendTransfer(AI, LIVE, 2));
			pending = false;
		}
	});
	AdvanceTo(SIXTH_ACTION - 1);
	assert(pending && sent.size() == 5);
	AdvanceTo(SIXTH_ACTION);
	assert(!pending && sent.size() == 6 && sent.back() == Delivery(SIXTH_ACTION, LIVE, COMMAND_SEND_UNITS));
	assert(observed.size() == 6 && observed.back() == Delivery(SIXTH_ACTION, LIVE, COMMAND_UNIT_STOP));
	assert(total.actions == 6 && total.actionFrames.back() == SIXTH_ACTION && governor.topics.at(COMMAND_UNIT_STOP) == 1);
	assert(total.collapsed == 1 && !GovernorHolds(AI, LIVE) && total.dropped == 0);
	assert(governor.throttle->Held() == backlog - 1);
	AdvanceTo(SEVENTH_ACTION);
	assert(sent.size() == 7 && sent.back() == Delivery(SEVENTH_ACTION, 101, COMMAND_UNIT_BUILD));
	ReleaseGovernor(AI);
}

void CheckTransferExemptions()
{
	for (const int age : {0, 1, 6, 7}) {
		for (const bool setting : {false, true}) {
			frame = 0;
			sent.clear();
			auto engine = Engine();
			engine.Unit_getTeam = [](int, int) { return TEAM; };
			const auto* callback = InstallGovernor(AI, &engine);
			const SUnitFinishedEvent finish{LIVE};
			GovernorUnitEvent(AI, EVENT_UNIT_FINISHED, &finish);
			if (setting) {
				SSetOnOffUnitCommand command{};
				command.unitId = LIVE;
				command.groupId = -1;
				callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_SET_ON_OFF, &command);
			}
			AdvanceTo(age);
			assert(SendTransfer(AI, LIVE, 2));
			const auto& total = governors.at(AI)->throttle->Total();
			const int expected = age != 0 && (!setting || age >= SPAM_FRAMES);
			assert(total.actions == expected && total.seen == 1 + setting);
			assert(sent.size() == std::size_t(1 + setting) && sent.back() == Delivery(age, LIVE, COMMAND_SEND_UNITS));
			// A refused gift still sent its STOP. Even a free STOP marks
			// the unit for the normal exemption on a later command.
			AdvanceTo(age + 1);
			SStopUnitCommand stop{};
			stop.unitId = LIVE;
			stop.groupId = -1;
			callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &stop);
			assert(total.actions == expected);
			ReleaseGovernor(AI);
		}
	}
}

void CheckTransferModes()
{
	for (const char* mode : {"off", "count", "defer"}) {
		frame = 0;
		sent.clear();
		observed.clear();
		auto engine = Engine();
		static const char* selected;
		selected = mode;
		engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
			return std::strcmp(key, "command_budget") == 0 ? selected : "off";
		};
		engine.Unit_getTeam = [](int, int unit) { return unit == LOST ? 2 : TEAM; };
		InstallGovernor(AI, &engine);
		SetCommandObserver(AI, [](int when, const UnitCommand& command, const void*, bool) {
			observed.emplace_back(when, command.unitId, command.topic);
		});
		assert(!SendTransfer(AI, LOST, 2) && sent.empty());
		assert(!SendTransfer(AI, LIVE, TEAM) && observed.empty());
		assert(SendTransfer(AI, LIVE, 2));
		assert(SendTransfer(AI, LIVE + 1, 3));
		assert(sent.size() == 3 && observed.size() == 2);
		if (auto& throttle = governors.at(AI)->throttle) {
			assert(throttle->Total().seen == 2 && throttle->Total().actions == 1);
		}
		ReleaseGovernor(AI);
	}
}

/* The observer hears the same commands in every mode: those to one unit,
 * not a group's nor the ones that are no unit's. */
void CheckObserverModes()
{
	for (const char* mode : {"off", "count", "defer"}) {
		frame = 0;
		sent.clear();
		observed.clear();
		auto engine = Engine();
		static const char* selected;
		selected = mode;
		engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
			return std::strcmp(key, "command_budget") == 0 ? selected : "off";
		};
		const auto* callback = InstallGovernor(AI, &engine);
		SetCommandObserver(AI, [](int when, const UnitCommand& command, const void*, bool) {
			observed.emplace_back(when, command.unitId, command.topic);
		});
		SStopUnitCommand unit{LIVE, -1, 0, INT_MAX};
		SStopUnitCommand group{-1, 2, 0, INT_MAX};
		SSendResourcesCommand resources{};
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &unit);
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &group);
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_SEND_RESOURCES, &resources);
		AdvanceTo(30);
		assert(sent.size() == 3);
		assert((observed == std::vector<Delivery>{{0, LIVE, COMMAND_UNIT_STOP}}));
		ReleaseGovernor(AI);
	}
}

void CheckInterceptorClasses()
{
	constexpr int mobile = 1;
	constexpr int stationary = 2;
	constexpr int interceptor = 10;
	constexpr int cannon = 11;
	auto engine = Engine();
	engine.UnitDef_getSpeed = [](int, int def) { return def == mobile ? 51.f : 0.f; };
	engine.UnitDef_getWeaponMounts = [](int, int) { return 1; };
	engine.UnitDef_WeaponMount_getWeaponDef = [](int, int, int mount) { return mount == 0 ? interceptor : cannon; };
	engine.WeaponDef_getName = [](int, int weapon) { return weapon == interceptor ? "antimissile" : "cannon"; };
	engine.WeaponDef_getType = [](int, int weapon) { return weapon == interceptor ? "StarburstLauncher" : "Cannon"; };
	engine.WeaponDef_getInterceptor = [](int, int weapon) { return weapon == interceptor ? 1 : 0; };
	assert(EngineUnitClass(&engine, AI, mobile) == UnitClass::SUPPORT);
	assert(EngineUnitClass(&engine, AI, stationary) == UnitClass::STRUCTURE);

	engine.WeaponDef_getInterceptor = [](int, int weapon) { return weapon == interceptor ? 2 : 0; };
	assert(EngineUnitClass(&engine, AI, mobile) == UnitClass::SUPPORT);

	engine.UnitDef_getWeaponMounts = [](int, int) { return 2; };
	assert(EngineUnitClass(&engine, AI, mobile) == UnitClass::ASSAULT);
	assert(EngineUnitClass(&engine, AI, stationary) == UnitClass::DEFENCE);

	engine.WeaponDef_getInterceptor = nullptr;
	engine.UnitDef_getWeaponMounts = [](int, int) { return 1; };
	engine.UnitDef_WeaponMount_getWeaponDef = [](int, int, int) { return cannon; };
	assert(EngineUnitClass(&engine, AI, mobile) == UnitClass::ASSAULT);
}

void CheckRecipients()
{
	assert(RecipientOf(UnitClass::DEFENCE) == OTHER);
	assert(RecipientOf(UnitClass::STRUCTURE) == OTHER);
	assert(RecipientOf(UnitClass::OTHER) == OTHER);
	assert(RecipientOf(UnitClass::NAVAL) == ARMY);
	assert(RecipientOf(UnitClass::SCOUT) == SCOUT);
}

/* A folder with the marker of a limits-only build, as BARbLimited's, while it lives. */
class LimitsOnlyFolder {
public:
	LimitsOnlyFolder()
	{
		namespace fs = std::filesystem;
		std::string pattern = (fs::temp_directory_path() / "reason8_test_limited_XXXXXX").string();
		root = ::mkdtemp(pattern.data());
		fs::create_directories((root / CHEATING_MARKER).parent_path());
		std::ofstream(root / CHEATING_MARKER) << "BARbLimited\n";
		aiFolder = root.string();
	}
	~LimitsOnlyFolder()
	{
		aiFolder.clear();
		std::filesystem::remove_all(root);
	}
	LimitsOnlyFolder(const LimitsOnlyFolder&) = delete;
	LimitsOnlyFolder& operator=(const LimitsOnlyFolder&) = delete;

private:
	std::filesystem::path root;
};

using Setting = std::tuple<int, int, int, int>;  // frame, unit, topic, value
std::vector<Setting> settings;                   // the fire and move states the engine got
const char* budgetMode;
bool beingBuilt;
int missilesQueued;

SSkirmishAICallback ConstructionEngine()
{
	frame = 0;
	sent.clear();
	settings.clear();
	budgetMode = "defer";
	beingBuilt = true;
	auto engine = Engine();
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? budgetMode : "off";
	};
	engine.Unit_isBeingBuilt = [](int, int unit) { return unit == LIVE && beingBuilt; };
	engine.Unit_getStockpileQueued = [](int, int unit) { return unit == LIVE ? missilesQueued : -1; };
	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		const int unit = UnitOf(topic, data);
		sent.emplace_back(frame, unit, topic);
		if (topic == COMMAND_UNIT_SET_FIRE_STATE) {
			settings.emplace_back(frame, unit, topic, static_cast<SSetFireStateUnitCommand*>(data)->fireState);
		} else if (topic == COMMAND_UNIT_SET_MOVE_STATE) {
			settings.emplace_back(frame, unit, topic, static_cast<SSetMoveStateUnitCommand*>(data)->moveState);
		}
		return 0;
	};
	return engine;
}

template <typename Command>
void Give(int topic, Command command)
{
	assert(governors.at(AI)->governed.Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, topic, &command) == 0);
}

void SetFireState(int unit, int state)
{
	Give(COMMAND_UNIT_SET_FIRE_STATE, SSetFireStateUnitCommand{unit, -1, 0, INT_MAX, state});
}

void SetMoveState(int unit, int state)
{
	Give(COMMAND_UNIT_SET_MOVE_STATE, SSetMoveStateUnitCommand{unit, -1, 0, INT_MAX, state});
}

void Finish(int unit)
{
	beingBuilt = false;
	const SUnitFinishedEvent finished{unit};
	GovernorUnitEvent(AI, EVENT_UNIT_FINISHED, &finished);
}

/* Spends the opening burst on other units: the next action fits at SIXTH_ACTION. */
void SpendBudget()
{
	for (int unit = 101; unit <= 105; ++unit) {
		SBuildUnitCommand build{};
		build.unitId = unit;
		build.groupId = -1;
		build.toBuildUnitDefId = unit;
		Give(COMMAND_UNIT_BUILD, build);
	}
	AdvanceTo(BURST_SPENT);
	assert(governors.at(AI)->throttle->Total().actions == 5 && sent.size() == 5);
}

/* Gives one command of a topic by its own struct, with every field set that the observers are
 * told, and one to a group: sent at once in each mode, and held first when the budget is spent. */
template <typename Command>
void CheckObserverOf(int topic)
{
	constexpr short options = UNIT_COMMAND_OPTION_SHIFT_KEY | UNIT_COMMAND_OPTION_ALT_KEY;
	struct Case {
		const char* mode;
		bool spent;
		int result;
	};
	for (const Case& run : {Case{"off", false, 0}, Case{"count", false, 0}, Case{"defer", false, 0},
			 Case{"defer", true, 0}, Case{"defer", true, -3}}) {
		frame = 0;
		sent.clear();
		static const char* mode;
		mode = run.mode;
		static int result;
		result = run.result;
		static int received;  // by the engine, for LIVE
		received = 0;
		auto engine = Engine();
		engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
			return std::strcmp(key, "command_budget") == 0 ? mode : "off";
		};
		engine.Engine_handleCommand = [](int, int, int, int given, void* data) {
			const int unit = UnitOf(given, data);
			sent.emplace_back(frame, unit, given);
			if (unit != LIVE) {
				return 0;
			}
			++received;
			assert(static_cast<const Command*>(data)->options == options);
			return result;
		};
		InstallGovernor(AI, &engine);
		if (run.spent) {
			SpendBudget();
		}
		std::vector<UnitCommand> told, rejected;
		SetCommandObserver(AI,
			[&told](int, const UnitCommand& command, const void* data, bool marked) {
				const auto& own = *static_cast<const Command*>(data);
				assert(marked && own.unitId == LIVE && own.groupId == -1 && own.options == options);
				told.push_back(command);
			},
			[&rejected](int, const UnitCommand& command) { rejected.push_back(command); });
		Command command{};
		command.unitId = LIVE;
		command.groupId = -1;
		command.options = options;
		command.timeOut = INT_MAX;
		MarkCommands(AI, true);
		Give(topic, command);
		command.unitId = -1;
		command.groupId = 2;
		Give(topic, command);
		MarkCommands(AI, false);
		assert(GovernorHolds(AI, LIVE) == run.spent && received == (run.spent ? 0 : 1));
		AdvanceTo(EIGHTH_ACTION);
		assert(!GovernorHolds(AI, LIVE) && received == 1);
		const auto& heard = run.result == 0 ? told : rejected;
		assert(heard.size() == 1 && told.size() + rejected.size() == 1);
		assert(heard[0].topic == topic && heard[0].unitId == LIVE && heard[0].options == options);
		ReleaseGovernor(AI);
	}
}

void CheckObserverOfEveryTopic()
{
	CheckObserverOf<SBuildUnitCommand>(COMMAND_UNIT_BUILD);
	CheckObserverOf<SStopUnitCommand>(COMMAND_UNIT_STOP);
	CheckObserverOf<SWaitUnitCommand>(COMMAND_UNIT_WAIT);
	CheckObserverOf<STimeWaitUnitCommand>(COMMAND_UNIT_WAIT_TIME);
	CheckObserverOf<SDeathWaitUnitCommand>(COMMAND_UNIT_WAIT_DEATH);
	CheckObserverOf<SSquadWaitUnitCommand>(COMMAND_UNIT_WAIT_SQUAD);
	CheckObserverOf<SGatherWaitUnitCommand>(COMMAND_UNIT_WAIT_GATHER);
	CheckObserverOf<SMoveUnitCommand>(COMMAND_UNIT_MOVE);
	CheckObserverOf<SPatrolUnitCommand>(COMMAND_UNIT_PATROL);
	CheckObserverOf<SFightUnitCommand>(COMMAND_UNIT_FIGHT);
	CheckObserverOf<SAttackUnitCommand>(COMMAND_UNIT_ATTACK);
	CheckObserverOf<SAttackAreaUnitCommand>(COMMAND_UNIT_ATTACK_AREA);
	CheckObserverOf<SGuardUnitCommand>(COMMAND_UNIT_GUARD);
	CheckObserverOf<SGroupAddUnitCommand>(COMMAND_UNIT_GROUP_ADD);
	CheckObserverOf<SGroupClearUnitCommand>(COMMAND_UNIT_GROUP_CLEAR);
	CheckObserverOf<SRepairUnitCommand>(COMMAND_UNIT_REPAIR);
	CheckObserverOf<SSetFireStateUnitCommand>(COMMAND_UNIT_SET_FIRE_STATE);
	CheckObserverOf<SSetMoveStateUnitCommand>(COMMAND_UNIT_SET_MOVE_STATE);
	CheckObserverOf<SSetBaseUnitCommand>(COMMAND_UNIT_SET_BASE);
	CheckObserverOf<SSelfDestroyUnitCommand>(COMMAND_UNIT_SELF_DESTROY);
	CheckObserverOf<SLoadUnitsUnitCommand>(COMMAND_UNIT_LOAD_UNITS);
	CheckObserverOf<SLoadUnitsAreaUnitCommand>(COMMAND_UNIT_LOAD_UNITS_AREA);
	CheckObserverOf<SLoadOntoUnitCommand>(COMMAND_UNIT_LOAD_ONTO);
	CheckObserverOf<SUnloadUnitsAreaUnitCommand>(COMMAND_UNIT_UNLOAD_UNITS_AREA);
	CheckObserverOf<SUnloadUnitCommand>(COMMAND_UNIT_UNLOAD_UNIT);
	CheckObserverOf<SSetOnOffUnitCommand>(COMMAND_UNIT_SET_ON_OFF);
	CheckObserverOf<SReclaimUnitUnitCommand>(COMMAND_UNIT_RECLAIM_UNIT);
	CheckObserverOf<SReclaimAreaUnitCommand>(COMMAND_UNIT_RECLAIM_AREA);
	CheckObserverOf<SCloakUnitCommand>(COMMAND_UNIT_CLOAK);
	CheckObserverOf<SStockpileUnitCommand>(COMMAND_UNIT_STOCKPILE);
	CheckObserverOf<SDGunUnitCommand>(COMMAND_UNIT_D_GUN);
	CheckObserverOf<SDGunPosUnitCommand>(COMMAND_UNIT_D_GUN_POS);
	CheckObserverOf<SRestoreAreaUnitCommand>(COMMAND_UNIT_RESTORE_AREA);
	CheckObserverOf<SSetRepeatUnitCommand>(COMMAND_UNIT_SET_REPEAT);
	CheckObserverOf<SSetTrajectoryUnitCommand>(COMMAND_UNIT_SET_TRAJECTORY);
	CheckObserverOf<SResurrectUnitCommand>(COMMAND_UNIT_RESURRECT);
	CheckObserverOf<SResurrectAreaUnitCommand>(COMMAND_UNIT_RESURRECT_AREA);
	CheckObserverOf<SCaptureUnitCommand>(COMMAND_UNIT_CAPTURE);
	CheckObserverOf<SCaptureAreaUnitCommand>(COMMAND_UNIT_CAPTURE_AREA);
	CheckObserverOf<SSetAutoRepairLevelUnitCommand>(COMMAND_UNIT_SET_AUTO_REPAIR_LEVEL);
	CheckObserverOf<SSetIdleModeUnitCommand>(COMMAND_UNIT_SET_IDLE_MODE);
	CheckObserverOf<SReclaimFeatureUnitCommand>(COMMAND_UNIT_RECLAIM_FEATURE);
	CheckObserverOf<SCustomUnitCommand>(COMMAND_UNIT_CUSTOM);
}

const SUnitCreatedEvent CREATED{LIVE, 101};

/* The fire and move states given at the start of the construction reach the
 * engine in the frame it ends, without an action and with no budget left. */
void CheckSettingsKeptUntilFinished()
{
	const auto engine = ConstructionEngine();
	InstallGovernor(AI, &engine);
	const auto& total = governors.at(AI)->throttle->Total();
	using Seen = std::tuple<int, int, bool>;  // unit, topic, marked
	std::vector<Seen> seen;
	SetCommandObserver(AI, [&seen](int, const UnitCommand& command, const void*, bool marked) {
		seen.emplace_back(command.unitId, command.topic, marked);
	});
	SpendBudget();
	seen.clear();
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	SetFireState(LIVE, 0);
	MarkCommands(AI, true);
	SetMoveState(LIVE, 1);
	MarkCommands(AI, false);
	SetFireState(LIVE, 2);  // replaces the first
	assert(!GovernorHolds(AI, LIVE) && total.seen == 5);
	AdvanceTo(30);
	assert(settings.empty() && seen.empty());

	Finish(LIVE);
	assert((settings == std::vector<Setting>{
		{30, LIVE, COMMAND_UNIT_SET_FIRE_STATE, 2}, {30, LIVE, COMMAND_UNIT_SET_MOVE_STATE, 1}}));
	assert((seen == std::vector<Seen>{
		{LIVE, COMMAND_UNIT_SET_FIRE_STATE, false}, {LIVE, COMMAND_UNIT_SET_MOVE_STATE, true}}));
	// what BARb gives a finished unit is no longer stuck behind them
	Give(COMMAND_UNIT_SET_ON_OFF, SSetOnOffUnitCommand{LIVE, -1, 0, INT_MAX, true});
	assert(sent.back() == Delivery(30, LIVE, COMMAND_UNIT_SET_ON_OFF));
	assert(total.actions == 5 && total.seen == 8 && total.sentAtOnce + total.sentLater == 8);
	assert(governors.at(AI)->topics.at(COMMAND_UNIT_SET_FIRE_STATE) == 1);

	// A finished unit's later settings are not kept, also when it turns into
	// a frame again as it is reclaimed.
	beingBuilt = true;
	SetFireState(LIVE, 1);
	Finish(LIVE);
	AdvanceTo(60);
	assert(settings.size() == 3 && std::get<3>(settings.back()) == 1);
	ReleaseGovernor(AI);
}

/* BARbLimited and the modes that hold nothing back send them as BARb gives
 * them. They are no actions there either, before the finish or at it. */
void CheckSettingsSentAsGiven()
{
	{
		const LimitsOnlyFolder limited;
		const auto engine = ConstructionEngine();
		InstallGovernor(AI, &engine);
		SpendBudget();
		GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
		SetFireState(LIVE, 0);
		assert((settings == std::vector<Setting>{{BURST_SPENT, LIVE, COMMAND_UNIT_SET_FIRE_STATE, 0}}));
		Finish(LIVE);
		Give(COMMAND_UNIT_SET_ON_OFF, SSetOnOffUnitCommand{LIVE, -1, 0, INT_MAX, true});
		assert(sent.back() == Delivery(BURST_SPENT, LIVE, COMMAND_UNIT_SET_ON_OFF));
		assert(governors.at(AI)->throttle->Total().actions == 5);
		ReleaseGovernor(AI);
	}
	for (const char* mode : {"off", "count"}) {
		const auto engine = ConstructionEngine();
		budgetMode = mode;
		InstallGovernor(AI, &engine);
		GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
		SetFireState(LIVE, 0);
		assert(settings.size() == 1);
		Finish(LIVE);
		assert(settings.size() == 1);
		ReleaseGovernor(AI);
	}
}

/* The settings of a unit lost before it is finished, or of an id's previous
 * unit, are never sent. */
void CheckKeptSettingsOfLostUnits()
{
	const SUnitDestroyedEvent destroyed{LIVE, -1, -1};
	const SUnitCapturedEvent captured{LIVE, TEAM, 2};
	const SUnitGivenEvent given{LIVE, TEAM, 2};
	const std::vector<std::pair<int, const void*>> losses = {
		{EVENT_UNIT_DESTROYED, &destroyed},
		{EVENT_UNIT_CAPTURED, &captured},
		{EVENT_UNIT_GIVEN, &given},
		{EVENT_UNIT_CREATED, &CREATED},
	};
	for (const auto& [topic, event] : losses) {
		const auto engine = ConstructionEngine();
		InstallGovernor(AI, &engine);
		const auto& total = governors.at(AI)->throttle->Total();
		GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
		SetFireState(LIVE, 0);
		SetMoveState(LIVE, 0);
		GovernorUnitEvent(AI, topic, event);
		if (topic != EVENT_UNIT_CREATED) {
			SetFireState(LIVE, 1);  // from BARb's loss handler
			assert(total.seen == 1 && total.withdrawn == 1);
			GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
		}
		SetMoveState(LIVE, 2);
		Finish(LIVE);
		assert((settings == std::vector<Setting>{{0, LIVE, COMMAND_UNIT_SET_MOVE_STATE, 2}}));
		ReleaseGovernor(AI);
	}
}

/* A unit from another team keeps its settings back only when it arrives
 * unfinished, and only in our team. */
void CheckSettingsOfReceivedUnits()
{
	const SUnitGivenEvent given{LIVE, 2, TEAM};
	const SUnitCapturedEvent captured{LIVE, 2, TEAM};
	const SUnitGivenEvent toAlly{LIVE, 2, 4};
	const std::vector<std::tuple<int, const void*, bool>> arrivals = {
		{EVENT_UNIT_GIVEN, &given, true},
		{EVENT_UNIT_CAPTURED, &captured, true},
		{EVENT_UNIT_GIVEN, &toAlly, false},
	};
	for (const auto& [topic, event, ours] : arrivals) {
		for (const bool unfinished : {false, true}) {
			const auto engine = ConstructionEngine();
			InstallGovernor(AI, &engine);
			beingBuilt = unfinished;
			GovernorUnitEvent(AI, topic, event);
			SetFireState(LIVE, 0);
			assert(settings.empty() == (ours && unfinished));
			Finish(LIVE);
			assert(settings.size() == 1 && governors.at(AI)->throttle->Total().actions == (unfinished ? 0 : 1));
			ReleaseGovernor(AI);
		}
	}
}

/* What cannot wait for the finish goes the usual way, and a kept setting it
 * replaces does not undo it later. */
void CheckSettingsThatCannotWait()
{
	auto engine = ConstructionEngine();
	InstallGovernor(AI, &engine);
	beingBuilt = false;  // spawned whole: no finish may follow
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	SetFireState(LIVE, 0);
	assert(settings.size() == 1);
	ReleaseGovernor(AI);

	engine = ConstructionEngine();
	InstallGovernor(AI, &engine);
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	Give(COMMAND_UNIT_SET_ON_OFF, SSetOnOffUnitCommand{LIVE, -1, 0, INT_MAX, true});  // another setting
	assert(sent.size() == 1);
	SetFireState(LIVE, 0);
	beingBuilt = false;  // finished, but the event is still to come
	SetFireState(LIVE, 1);
	Finish(LIVE);
	assert((settings == std::vector<Setting>{{0, LIVE, COMMAND_UNIT_SET_FIRE_STATE, 1}}));
	ReleaseGovernor(AI);

	engine = ConstructionEngine();
	InstallGovernor(AI, &engine);
	SpendBudget();
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	SetFireState(LIVE, 0);
	beingBuilt = false;
	Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, UNIT_COMMAND_OPTION_SHIFT_KEY, INT_MAX});
	SetFireState(LIVE, 1);  // behind the held order
	assert(governors.at(AI)->throttle->Held() == 2);
	Finish(LIVE);
	AdvanceTo(EIGHTH_ACTION);
	assert(settings.size() == 1 && std::get<3>(settings.front()) == 1);
	ReleaseGovernor(AI);

	engine = ConstructionEngine();
	engine.Unit_isBeingBuilt = nullptr;
	InstallGovernor(AI, &engine);
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	SetFireState(LIVE, 0);
	assert(settings.size() == 1);
	ReleaseGovernor(AI);
}

/* A kept setting joins the orders held for its unit, in turn. It can so miss
 * the finish frame, in which it would have been free. Only an order given
 * between the finish and its event is held: to an unfinished unit it is free. */
void CheckKeptSettingBehindHeldOrder()
{
	const auto engine = ConstructionEngine();
	InstallGovernor(AI, &engine);
	const auto& throttle = *governors.at(AI)->throttle;
	SpendBudget();
	GovernorUnitEvent(AI, EVENT_UNIT_CREATED, &CREATED);
	SetFireState(LIVE, 0);
	beingBuilt = false;
	Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, 0, INT_MAX});
	assert(throttle.Held() == 1 && throttle.Total().seen == 6);  // the kept setting is not in the queue yet
	AdvanceTo(30);
	Finish(LIVE);
	assert(settings.empty() && throttle.Held() == 2 && throttle.Total().seen == 7);
	AdvanceTo(SIXTH_ACTION);
	assert(settings.empty() && sent.back() == Delivery(SIXTH_ACTION, LIVE, COMMAND_UNIT_STOP));
	AdvanceTo(SIXTH_ACTION + 1);
	assert((settings == std::vector<Setting>{{SIXTH_ACTION + 1, LIVE, COMMAND_UNIT_SET_FIRE_STATE, 0}}));
	assert(sent.size() == 7 && throttle.Held() == 0 && throttle.Total().actions == 6);
	ReleaseGovernor(AI);
}

/* Whether a request for more missiles goes to the engine. */
bool StockpileSent(const SSkirmishAICallback& engine, int queued, short options = UNIT_COMMAND_OPTION_SHIFT_KEY)
{
	missilesQueued = queued;
	beingBuilt = false;
	frame = 0;
	sent.clear();
	InstallGovernor(AI, &engine);
	Give(COMMAND_UNIT_STOCKPILE, SStockpileUnitCommand{LIVE, -1, options, INT_MAX});
	if (const auto& throttle = governors.at(AI)->throttle) {
		assert(throttle->Total().seen == long(sent.size()) && throttle->Total().actions == long(sent.size()));
	}
	ReleaseGovernor(AI);
	return !sent.empty();
}

/* Requests for more missiles stop while enough are queued. Taking missiles
 * off the queue, and every request of BARbLimited, always goes through. */
void CheckStockpile()
{
	auto engine = ConstructionEngine();
	for (const int queued : {-1, 0, ENOUGH_MISSILES_QUEUED - 1}) {
		assert(StockpileSent(engine, queued));
	}
	for (const int queued : {ENOUGH_MISSILES_QUEUED, 100}) {
		assert(!StockpileSent(engine, queued));
		assert(StockpileSent(engine, queued, UNIT_COMMAND_OPTION_RIGHT_MOUSE_KEY | UNIT_COMMAND_OPTION_SHIFT_KEY));
	}
	for (const char* mode : {"off", "count"}) {
		budgetMode = mode;
		assert(StockpileSent(engine, 100));
	}
	budgetMode = "defer";
	engine.Unit_getStockpileQueued = nullptr;
	assert(StockpileSent(engine, 100));
	{
		const LimitsOnlyFolder limited;
		assert(StockpileSent(ConstructionEngine(), 100));
	}

	// A request behind a held command, or to a lost unit, takes the usual way.
	engine = ConstructionEngine();
	missilesQueued = 100;
	beingBuilt = false;
	InstallGovernor(AI, &engine);
	const auto& total = governors.at(AI)->throttle->Total();
	SpendBudget();
	Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, 0, INT_MAX});
	Give(COMMAND_UNIT_STOCKPILE, SStockpileUnitCommand{LIVE, -1, 0, INT_MAX});
	assert(governors.at(AI)->throttle->Held() == 2);
	const SUnitDestroyedEvent destroyed{LIVE, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &destroyed);
	Give(COMMAND_UNIT_STOCKPILE, SStockpileUnitCommand{LIVE, -1, 0, INT_MAX});
	assert(total.withdrawn == 3 && total.seen == 8);
	ReleaseGovernor(AI);
}

/* Gives `unit` a custom command with the given id, options and parameters. */
void GiveCustom(int unit, int commandId, short options, std::vector<float> parameters)
{
	Give(COMMAND_UNIT_CUSTOM,
		SCustomUnitCommand{unit, -1, options, INT_MAX, commandId, parameters.data(), int(parameters.size())});
}

/* With the budget spent, upkeep still goes out at once and leaves no mark on
 * its unit: the like command a player clicks, a frame later, is held. */
void CheckUpkeepIsFree()
{
	constexpr short meta = META_KEY;
	constexpr short internal = UNIT_COMMAND_OPTION_INTERNAL_ORDER;
	constexpr short shift = UNIT_COMMAND_OPTION_SHIFT_KEY;
	constexpr int repeat = CMD_REPEAT;
	static float place[] = {10, 0, 10};
	const auto fight = [](int unit, short options) {
		Give(COMMAND_UNIT_FIGHT, SFightUnitCommand{unit, -1, options, INT_MAX, place});
	};
	const auto move = [](int unit, short options) {
		Give(COMMAND_UNIT_MOVE, SMoveUnitCommand{unit, -1, options, INT_MAX, place});
	};
	const auto insert = [](int unit, short options, int insertedId, int insertedOptions) {
		GiveCustom(unit, CMD_INSERT, options, {0, float(insertedId), float(insertedOptions), 10, 0, 10});
	};
	struct Pair {
		std::function<void(int unit)> upkeep;
		std::function<void(int unit)> action;
	};
	const std::vector<Pair> pairs = {
		{[](int unit) { GiveCustom(unit, CMD_REMOVE, 0, {CMD_MOVE}); }, [](int unit) { GiveCustom(unit, repeat, 0, {1}); }},
		{[](int unit) { GiveCustom(unit, BUILD_PRIORITY_COMMAND, 0, {1}); }, [](int unit) { GiveCustom(unit, repeat, 0, {0}); }},
		{[&](int unit) { fight(unit, meta); }, [&](int unit) { fight(unit, 0); }},
		{[&](int unit) { fight(unit, meta | shift); }, [&](int unit) { fight(unit, shift); }},
		{[&](int unit) { move(unit, internal); }, [&](int unit) { move(unit, meta); }},
		{[&](int unit) { insert(unit, 0, CMD_FIGHT, meta); }, [&](int unit) { insert(unit, 0, CMD_FIGHT, 0); }},
		{[&](int unit) { insert(unit, 0, CMD_MOVE, internal); }, [&](int unit) { insert(unit, 0, CMD_MOVE, 0); }},
		{[&](int unit) { insert(unit, internal, CMD_MOVE, 0); }, [&](int unit) { insert(unit, meta, CMD_MOVE, 0); }},
		{[&](int unit) { insert(unit, 0, CMD_REMOVE, 0); }, [&](int unit) { insert(unit, 0, CMD_REPAIR, meta); }},
	};
	const auto check = [&pairs](const SSkirmishAICallback& engine) {
		for (const auto& [upkeep, action] : pairs) {
			frame = 0;
			sent.clear();
			InstallGovernor(AI, &engine);
			const auto& total = governors.at(AI)->throttle->Total();
			SpendBudget();
			upkeep(LIVE);
			assert(sent.size() == 6 && std::get<1>(sent.back()) == LIVE && total.actions == 5);
			AdvanceTo(frame + 1);
			action(LIVE);
			assert(GovernorHolds(AI, LIVE) && sent.size() == 6);
			ReleaseGovernor(AI);
		}
	};
	check(Engine());
	const LimitsOnlyFolder limited;
	check(Engine());
}

/* With the budget spent, any order to a unit still being built goes out at
 * once. The same order counts again after the finish frame. */
void CheckOrdersToUnfinishedUnits()
{
	const auto check = [] {
		const auto engine = ConstructionEngine();
		InstallGovernor(AI, &engine);
		const auto& total = governors.at(AI)->throttle->Total();
		SpendBudget();
		Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, 0, INT_MAX});
		assert(sent.back() == Delivery(BURST_SPENT, LIVE, COMMAND_UNIT_STOP) && total.actions == 5);
		AdvanceTo(30);
		Finish(LIVE);
		Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, 0, INT_MAX});
		assert(sent.back() == Delivery(30, LIVE, COMMAND_UNIT_STOP) && total.actions == 5);
		AdvanceTo(30 + SPAM_FRAMES);
		Give(COMMAND_UNIT_STOP, SStopUnitCommand{LIVE, -1, 0, INT_MAX});
		assert(GovernorHolds(AI, LIVE));
		ReleaseGovernor(AI);
	};
	check();
	const LimitsOnlyFolder limited;
	check();
}

/* Unknown command_budget fails safe to defer with a log line and a notice;
 * empty and null also play as defer without a notice. Unknown on/off options
 * fail safe to their defaults and emit one notice each right after OpenEvents. */
void CheckCommandBudgetAndEventFileOptions()
{
	namespace fs = std::filesystem;
	std::string pattern = (fs::temp_directory_path() / "reason8_test_options_XXXXXX").string();
	const fs::path root = ::mkdtemp(pattern.data());
	static std::map<std::string, const char*> currentOptions;
	static std::string currentEventDir;
	currentEventDir = (root / "events").string();

	auto makeEngine = [] {
		auto engine = Engine();
		engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) -> const char* {
			const auto found = currentOptions.find(key);
			return found == currentOptions.end() ? nullptr : found->second;
		};
		engine.DataDirs_Roots_locatePath = [](int, char* path, int size, const char*, bool, bool, bool) {
			std::snprintf(path, static_cast<std::size_t>(size), "%s", currentEventDir.c_str());
			return true;
		};
		return engine;
	};

	auto readEventText = [&]() {
		std::string text;
		if (!fs::exists(currentEventDir)) {
			return text;
		}
		for (const auto& entry : fs::directory_iterator(currentEventDir)) {
			std::ifstream file(entry.path());
			text.append(std::istreambuf_iterator<char>(file), {});
		}
		return text;
	};

	auto countOccurrences = [](const std::string& haystack, const std::string& needle) {
		std::size_t count = 0;
		for (std::size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + 1)) {
			++count;
		}
		return count;
	};

	struct BudgetCase {
		const char* value;
		Mode expectedMode;
		const char* expectedName;
		bool expectNotice;
	};
	for (const BudgetCase& run : {
			 BudgetCase{nullptr, Mode::DEFER, "defer", false},
			 BudgetCase{"", Mode::DEFER, "defer", false},
			 BudgetCase{"defer", Mode::DEFER, "defer", false},
			 BudgetCase{"count", Mode::COUNT, "count", false},
			 BudgetCase{"off", Mode::OFF, "off", false},
			 BudgetCase{"bogus", Mode::DEFER, "defer", true},
		 }) {
		fs::remove_all(currentEventDir);
		frame = 0;
		logged.clear();
		currentOptions = {{"command_budget", run.value}, {"event_file", "on"}};
		const auto engine = makeEngine();
		InstallGovernor(AI, &engine);
		assert(governors.at(AI)->mode == run.expectedMode);
		assert((governors.at(AI)->throttle != nullptr) == (run.expectedMode != Mode::OFF));
		ReleaseGovernor(AI);
		const std::string text = readEventText();
		assert(text.find(std::string(R"("kind":"governor_mode","mode":")") + run.expectedName + "\"")
			!= std::string::npos);
		const bool hasNotice = countOccurrences(text, R"("code":"command_budget_unknown")") == 1;
		const bool hasLog = std::ranges::any_of(logged, [](const std::string& line) {
			return line.find("unknown value of the AI option command_budget: bogus; playing as defer")
				!= std::string::npos;
		});
		assert(hasNotice == run.expectNotice);
		assert(hasLog == run.expectNotice);
		assert(text.find(R"("code":"event_file_unknown")") == std::string::npos);
	}

	// Unknown command_budget with event_file=off still fails safe to defer and logs to engine log with no event file.
	fs::remove_all(currentEventDir);
	frame = 0;
	logged.clear();
	currentOptions = {{"command_budget", "bogus"}, {"event_file", "off"}};
	{
		const auto engine = makeEngine();
		InstallGovernor(AI, &engine);
		assert(governors.at(AI)->mode == Mode::DEFER);
		assert(governors.at(AI)->throttle != nullptr);
		ReleaseGovernor(AI);
	}
	assert(!fs::exists(currentEventDir));
	assert(std::ranges::any_of(logged, [](const std::string& line) {
		return line.find("unknown value of the AI option command_budget: bogus; playing as defer") != std::string::npos;
	}));

	// Unknown command_budget and unknown on/off options together fail safe and emit exactly one notice each.
	fs::remove_all(currentEventDir);
	frame = 0;
	logged.clear();
	currentOptions = {
		{"command_budget", "bogus"},
		{"event_file", "maybe"},
		{"log_inputs", "yes"},
		{"reaction_delays", "nope"},
		{"team_pings", "true"},
		{"share_builders", "false"},
	};
	{
		const auto engine = makeEngine();
		InstallGovernor(AI, &engine);
		assert(governors.at(AI)->mode == Mode::DEFER);
		ReleaseGovernor(AI);
	}
	const std::string text = readEventText();
	for (const auto& [code, fragment] : std::vector<std::pair<std::string, std::string>>{
			 {"command_budget_unknown", "unknown value of the AI option command_budget: bogus; playing as defer"},
			 {"event_file_unknown", "unknown value of the AI option event_file: maybe; playing as on"},
			 {"log_inputs_unknown", "unknown value of the AI option log_inputs: yes; playing as off"},
			 {"reaction_delays_unknown", "unknown value of the AI option reaction_delays: nope; playing as on"},
			 {"team_pings_unknown", "unknown value of the AI option team_pings: true; playing as on"},
			 {"share_builders_unknown", "unknown value of the AI option share_builders: false; playing as on"},
		 }) {
		assert(countOccurrences(text, std::string(R"("code":")") + code + "\"") == 1);
		assert(text.find(fragment) != std::string::npos);
		assert(std::ranges::count_if(logged, [&](const std::string& line) {
			return line.find(fragment) != std::string::npos;
		}) == 1);
	}

	fs::remove_all(root);
}

/* The event file says which budget a game was played under, in both folders:
 * reason8/bot/budget.py checks the game against that one's caps. */
void CheckModeNamesTheBudget()
{
	namespace fs = std::filesystem;
	std::string pattern = (fs::temp_directory_path() / "reason8_test_mode_XXXXXX").string();
	const fs::path root = ::mkdtemp(pattern.data());
	const auto check = [&root] {
		const fs::path file = root / "events.jsonl";
		frame = 0;
		const auto engine = Engine();
		assert(events::OpenForTest(file.string(), 1 << 20));
		InstallGovernor(AI, &engine);
		GiveSoleControl(AI, "10-20", unified::WindowsOf(*unified::FindDifficulty("band_10_20")));
		events::CloseForTest();
		ReleaseGovernor(AI);
		std::ifstream lines(file);
		const std::string text{std::istreambuf_iterator<char>(lines), {}};
		assert(text.find(R"("kind":"governor_mode","mode":"defer","band":"30-40","revision":2,"control":"barb"})") != std::string::npos);
		assert(text.find(R"("mode":"defer","band":"10-20","revision":2,"control":"player"})") != std::string::npos);
	};
	check();
	{
		const LimitsOnlyFolder limited;
		check();
	}
	fs::remove_all(root);
}

/* BARb sets its flag from CheatingOn alone: only a folder with the marker of
 * a limits-only build takes the AI option `cheating`, whatever the folder is
 * called; Reason8 without its policy, with a corrupt one, or with an empty or
 * unreadable marker does not. No request takes it, and writes no notice. */
void CheckCheatingOn()
{
	namespace fs = std::filesystem;
	std::string pattern = (fs::temp_directory_path() / "reason8_test_governor_XXXXXX").string();
	const fs::path root = ::mkdtemp(pattern.data());
	const auto write = [&](const std::string& folder, const std::string& file, const std::string& text) {
		fs::create_directories((root / folder / file).parent_path());
		std::ofstream(root / folder / file) << text;
	};
	write("Reason8", "reason8/policy.r8onnx", "R8ONNX01");
	write("Reason8NoPolicy", "reason8/general/manifest.json", "{}");
	write("Reason8CorruptPolicy", "reason8/policy.r8onnx", "not a policy");
	write("MyLimited", CHEATING_MARKER, "BARbLimited\n");
	write("EmptyMarker", CHEATING_MARKER, "");
	fs::create_directories(root / "MarkerIsAFolder" / CHEATING_MARKER);
	const std::vector<std::pair<std::string, bool>> folders = {
		{"Reason8", false},
		{"Reason8NoPolicy", false},
		{"Reason8CorruptPolicy", false},
		{"MyLimited", true},
		{"EmptyMarker", false},
		{"MarkerIsAFolder", false},
	};
	for (const auto& [folder, honoured] : folders) {
		for (const bool requested : {false, true}) {
			aiFolder = (root / folder).string();
			frame = 0;
			const auto engine = Engine();
			InstallGovernor(AI, &engine);
			logged.clear();
			assert(CheatingOn(AI, requested) == (requested && honoured));
			const auto notices = std::ranges::count_if(
				logged, [](const std::string& line) { return line.find("cheating is ignored") != std::string::npos; });
			assert(notices == (requested && !honoured ? 1 : 0));
			ReleaseGovernor(AI);
		}
	}
	aiFolder.clear();
	assert(!CheatingOn(AI, true));  // no governor: no folder to read the marker from
	fs::remove_all(root);
}

/* A player in sole control sends the commands of a gesture it started at once, and what
 * BARb gives reaches neither the engine nor a queue. */
void CheckSoleControl()
{
	frame = 0;
	rejection = 0;
	sent.clear();
	const auto engine = Engine();
	const auto* callback = InstallGovernor(AI, &engine);
	GiveSoleControl(AI, "30-40", unified::WindowsOf(unified::DEFAULT_DIFFICULTY));
	const auto& total = governors.at(AI)->throttle->Total();

	SStopUnitCommand stop{.unitId = LIVE, .groupId = -1, .options = 0, .timeOut = 0};
	int given = LIVE;
	SSendUnitsCommand gift{.unitIds = &given, .unitIds_size = 1, .receivingTeamId = 2, .ret_sentUnits = 0};
	float place[] = {1.f, 2.f, 3.f};
	SAddPointDrawCommand point{place, ""};
	SStopUnitCommand group{.unitId = -1, .groupId = 4, .options = 0, .timeOut = 0};
	for (const auto& [topic, data] : std::initializer_list<std::pair<int, void*>>{{COMMAND_UNIT_STOP, &stop},
			 {COMMAND_SEND_UNITS, &gift}, {COMMAND_DRAWER_POINT_ADD, &point}, {COMMAND_UNIT_STOP, &group}}) {
		assert(callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, topic, data) == 0);
	}
	assert(!TransferFits(AI, LIVE, frame) && !SendTransfer(AI, LIVE, 2));
	assert(sent.empty() && total.seen == 1 && total.withdrawn == 1);
	SSendTextMessageCommand text{"", 0};
	callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_SEND_TEXT_MESSAGE, &text);
	assert(sent.size() == 1);  // no order: BARb may still ask and tell
	sent.clear();

	// outside a gesture only upkeep goes
	SFightUnitCommand upkeep{LIVE, -1, FIGHT_ON_OPTION, 0, place};
	assert(!SendPlayerCommand(AI, COMMAND_UNIT_STOP, &stop) && !SendPlayerPing(AI, place) && sent.empty());
	assert(SendPlayerCommand(AI, COMMAND_UNIT_FIGHT, &upkeep) && sent.size() == 1 && total.actions == 0);
	sent.clear();

	// a burst of gestures to the same units, each a click however little it changes
	int gestures = 0;
	const long withdrawn = total.withdrawn;
	SStopUnitCommand other = stop;
	other.options = UNIT_COMMAND_OPTION_SHIFT_KEY;  // counted apart from `stop` one by one
	for (int turn = 0; turn < 40; ++turn) {
		const bool room = PlayerHasRoom(AI, frame);
		assert(StartGesture(AI) == room);
		assert(SendPlayerCommand(AI, COMMAND_UNIT_STOP, &stop) == room);
		assert(SendPlayerCommand(AI, COMMAND_UNIT_STOP, &other) == room);
		assert(SendPlayerPing(AI, place) == room);
		gestures += room;
		AdvanceTo(frame + 1);
		assert(governors.at(AI)->throttle->Held() == 0);
	}
	assert(gestures > 0 && gestures < 40 && std::ssize(sent) == 3 * gestures);
	assert(total.actions == gestures && total.sentAtOnce == 2 * gestures + 1);
	assert(total.withdrawn == withdrawn + 2 * (40 - gestures) && total.sentLater == 0 && total.deferred == 0);
	sent.clear();
	AdvanceTo(frame + FRAMES_PER_MINUTE);
	assert(sent.empty());  // what was refused does not come later

	assert(StartGesture(AI));
	const SUnitDestroyedEvent death{LIVE, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &death);
	assert(!SendPlayerCommand(AI, COMMAND_UNIT_STOP, &stop) && sent.empty());
	stop.unitId = LOST;
	rejection = -3;
	assert(!SendPlayerCommand(AI, COMMAND_UNIT_STOP, &stop) && sent.size() == 1);
	assert(!SendPlayerCommand(AI, COMMAND_UNIT_STOP, &group));
	assert(!SendPlayerCommand(AI, COMMAND_SEND_TEXT_MESSAGE, &text) && sent.size() == 1);
	rejection = 0;
	ReleaseGovernor(AI);
}

/* The caps are the ones the player was given, not always the default band's, and the log
 * says whose. */
void CheckSoleControlUnderOtherCaps()
{
	frame = 0;
	const auto engine = Engine();
	InstallGovernor(AI, &engine);
	GiveSoleControl(AI, "below 10", {{FRAMES_PER_SECOND, 1, 0}});
	assert(StartGesture(AI) && !PlayerHasRoom(AI, 0) && !StartGesture(AI));
	assert(governors.at(AI)->throttle->Total().actions == 1);
	ReleaseGovernor(AI);
}

}  // namespace

int main()
{
	CheckSoleControl();
	CheckSoleControlUnderOtherCaps();
	CheckCheatingOn();
	CheckInterceptorClasses();
	CheckRecipients();
	CheckArmyMoveExpiry();
	CheckMoveScope();
	CheckBuildRecovery();
	CheckTransferPriority();
	CheckTransferExemptions();
	CheckTransferModes();
	CheckObserverModes();
	CheckObserverOfEveryTopic();
	CheckSettingsKeptUntilFinished();
	CheckSettingsSentAsGiven();
	CheckKeptSettingsOfLostUnits();
	CheckSettingsOfReceivedUnits();
	CheckSettingsThatCannotWait();
	CheckKeptSettingBehindHeldOrder();
	CheckStockpile();
	CheckUpkeepIsFree();
	CheckOrdersToUnfinishedUnits();
	CheckCommandBudgetAndEventFileOptions();
	CheckModeNamesTheBudget();
	const SUnitDestroyedEvent death{LOST, -1, -1};
	const SUnitCapturedEvent capture{LOST, TEAM, 2};
	const SUnitGivenEvent gift{LOST, TEAM, 2};
	const SUnitCreatedEvent reused{LOST, LIVE};
	CheckLoss(EVENT_UNIT_DESTROYED, &death);
	CheckLoss(EVENT_UNIT_CAPTURED, &capture);
	CheckLoss(EVENT_UNIT_GIVEN, &gift);
	CheckLoss(EVENT_UNIT_CREATED, &reused);
	CheckLoss(0, nullptr, -3);
	CheckLoss(0, nullptr, -5);
}
