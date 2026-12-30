/* Reason8 command governor; see Governor.h. GPL-2.0-or-later. */

#include "Governor.h"

#include "AiOptions.h"
#include "Budget.h"
#include "Events.h"
#include "Reason8Build.h"  // REASON8_ENGINE_TAG, written by ai/native/build.sh
#include "UnifiedDifficulty.h"
#include "UnitClasses.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"
#include "Sim/Misc/GlobalConstants.h"
#include "Sim/Units/CommandAI/CommandQueue.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

namespace {

enum class Mode { OFF, COUNT, DEFER };

/* The classes of the units commands go to in the minute records, from the
 * engine's classes (UnitClasses.h): every fighting or supporting mobile class
 * is army, scouts apart. */
enum Recipient { ARMY, SCOUT, BUILDER, FACTORY, COMMANDER, OTHER, RECIPIENTS };
const char* const RECIPIENT_NAMES[RECIPIENTS] = {"army", "scout", "builder", "factory", "commander", "other"};

Recipient RecipientOf(UnitClass unitClass)
{
	switch (unitClass) {
		case UnitClass::COMMANDER: return COMMANDER;
		case UnitClass::BUILDER: return BUILDER;
		case UnitClass::FACTORY: return FACTORY;
		case UnitClass::SCOUT: return SCOUT;
		case UnitClass::ASSAULT:
		case UnitClass::ANTIAIR:
		case UnitClass::SUPPORT:
		case UnitClass::AIR:
		case UnitClass::NAVAL:
			return ARMY;
		case UnitClass::DEFENCE:
		case UnitClass::STRUCTURE:
		case UnitClass::OTHER:
			break;
	}
	return OTHER;
}

/* A copy of a command struct and of the arrays it points to, so that it can
 * be sent after the caller's memory is gone. */
struct HeldCommand {
	UnitCommand command;
	bool marked = false;               // given while the AI marked its commands (MarkCommands)
	std::vector<unsigned char> bytes;  // the struct
	std::vector<float> floats;         // what its float pointer points to
	std::vector<int> ints;             // what its int pointer points to
	std::ptrdiff_t floatsAt = -1;      // offset of the float pointer in the struct
	std::ptrdiff_t intsAt = -1;        // offset of the int pointer in the struct

	/* The struct, with its pointers set to the copies. */
	void* Data()
	{
		if (floatsAt >= 0) {
			float* pointer = floats.empty() ? nullptr : floats.data();
			std::memcpy(bytes.data() + floatsAt, &pointer, sizeof(pointer));
		}
		if (intsAt >= 0) {
			int* pointer = ints.empty() ? nullptr : ints.data();
			std::memcpy(bytes.data() + intsAt, &pointer, sizeof(pointer));
		}
		return bytes.data();
	}
};

template <typename Command, typename Member>
std::ptrdiff_t OffsetOf(const Command* command, Member Command::*member)
{
	return reinterpret_cast<const unsigned char*>(&(command->*member)) - reinterpret_cast<const unsigned char*>(command);
}

template <typename Command>
UnitCommand Common(int topic, const Command& command)
{
	return {.topic = topic, .unitId = command.unitId, .options = command.options};
}

template <typename Command>
HeldCommand Plain(int topic, const void* data)
{
	HeldCommand held;
	held.command = Common(topic, *static_cast<const Command*>(data));
	held.bytes.resize(sizeof(Command));
	std::memcpy(held.bytes.data(), data, sizeof(Command));
	return held;
}

/* A command with a position: a pointer to three floats, or nullptr. */
template <typename Command>
HeldCommand WithPosition(int topic, const void* data, float* Command::*position)
{
	HeldCommand held = Plain<Command>(topic, data);
	const Command* command = static_cast<const Command*>(data);
	if (command->*position != nullptr) {
		held.floats.assign(command->*position, command->*position + 3);
	}
	held.floatsAt = OffsetOf(command, position);
	return held;
}

}  // namespace

bool IsQueuedOrder(int topic)
{
	switch (topic) {
		case COMMAND_UNIT_BUILD: case COMMAND_UNIT_STOP: case COMMAND_UNIT_MOVE: case COMMAND_UNIT_PATROL:
		case COMMAND_UNIT_FIGHT: case COMMAND_UNIT_ATTACK: case COMMAND_UNIT_ATTACK_AREA: case COMMAND_UNIT_GUARD:
		case COMMAND_UNIT_REPAIR: case COMMAND_UNIT_LOAD_UNITS: case COMMAND_UNIT_LOAD_UNITS_AREA:
		case COMMAND_UNIT_LOAD_ONTO: case COMMAND_UNIT_UNLOAD_UNITS_AREA: case COMMAND_UNIT_UNLOAD_UNIT:
		case COMMAND_UNIT_RECLAIM_UNIT: case COMMAND_UNIT_RECLAIM_AREA: case COMMAND_UNIT_RECLAIM_FEATURE:
		case COMMAND_UNIT_D_GUN: case COMMAND_UNIT_D_GUN_POS: case COMMAND_UNIT_RESTORE_AREA:
		case COMMAND_UNIT_RESURRECT: case COMMAND_UNIT_RESURRECT_AREA: case COMMAND_UNIT_CAPTURE:
		case COMMAND_UNIT_CAPTURE_AREA:
			return true;
		default:
			return false;
	}
}

namespace {

/* A copy of a unit command; false for a topic that is not a unit command. */
bool Copy(int topic, const void* data, HeldCommand& held)
{
	switch (topic) {
		case COMMAND_UNIT_BUILD: held = WithPosition(topic, data, &SBuildUnitCommand::buildPos_posF3); return true;
		case COMMAND_UNIT_STOP: held = Plain<SStopUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_WAIT: held = Plain<SWaitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_WAIT_TIME: held = Plain<STimeWaitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_WAIT_DEATH: held = Plain<SDeathWaitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_WAIT_SQUAD: held = Plain<SSquadWaitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_WAIT_GATHER: held = Plain<SGatherWaitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_MOVE: held = WithPosition(topic, data, &SMoveUnitCommand::toPos_posF3); return true;
		case COMMAND_UNIT_PATROL: held = WithPosition(topic, data, &SPatrolUnitCommand::toPos_posF3); return true;
		case COMMAND_UNIT_FIGHT: held = WithPosition(topic, data, &SFightUnitCommand::toPos_posF3); return true;
		case COMMAND_UNIT_ATTACK: held = Plain<SAttackUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_ATTACK_AREA: held = WithPosition(topic, data, &SAttackAreaUnitCommand::toAttackPos_posF3); return true;
		case COMMAND_UNIT_GUARD: held = Plain<SGuardUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_GROUP_ADD: held = Plain<SGroupAddUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_GROUP_CLEAR: held = Plain<SGroupClearUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_REPAIR: held = Plain<SRepairUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_SET_FIRE_STATE: held = Plain<SSetFireStateUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_SET_MOVE_STATE: held = Plain<SSetMoveStateUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_SET_BASE: held = WithPosition(topic, data, &SSetBaseUnitCommand::basePos_posF3); return true;
		case COMMAND_UNIT_SELF_DESTROY: held = Plain<SSelfDestroyUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_LOAD_UNITS: {
			held = Plain<SLoadUnitsUnitCommand>(topic, data);
			const auto* command = static_cast<const SLoadUnitsUnitCommand*>(data);
			if (command->toLoadUnitIds != nullptr && command->toLoadUnitIds_size > 0) {
				held.ints.assign(command->toLoadUnitIds, command->toLoadUnitIds + command->toLoadUnitIds_size);
			}
			held.intsAt = OffsetOf(command, &SLoadUnitsUnitCommand::toLoadUnitIds);
			return true;
		}
		case COMMAND_UNIT_LOAD_UNITS_AREA: held = WithPosition(topic, data, &SLoadUnitsAreaUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_LOAD_ONTO: held = Plain<SLoadOntoUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_UNLOAD_UNITS_AREA: held = WithPosition(topic, data, &SUnloadUnitsAreaUnitCommand::toPos_posF3); return true;
		case COMMAND_UNIT_UNLOAD_UNIT: held = WithPosition(topic, data, &SUnloadUnitCommand::toPos_posF3); return true;
		case COMMAND_UNIT_SET_ON_OFF: held = Plain<SSetOnOffUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_RECLAIM_UNIT: held = Plain<SReclaimUnitUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_RECLAIM_AREA: held = WithPosition(topic, data, &SReclaimAreaUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_CLOAK: held = Plain<SCloakUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_STOCKPILE: held = Plain<SStockpileUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_D_GUN: held = Plain<SDGunUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_D_GUN_POS: held = WithPosition(topic, data, &SDGunPosUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_RESTORE_AREA: held = WithPosition(topic, data, &SRestoreAreaUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_SET_REPEAT: held = Plain<SSetRepeatUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_SET_TRAJECTORY: held = Plain<SSetTrajectoryUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_RESURRECT: held = Plain<SResurrectUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_RESURRECT_AREA: held = WithPosition(topic, data, &SResurrectAreaUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_CAPTURE: held = Plain<SCaptureUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_CAPTURE_AREA: held = WithPosition(topic, data, &SCaptureAreaUnitCommand::pos_posF3); return true;
		case COMMAND_UNIT_SET_AUTO_REPAIR_LEVEL: held = Plain<SSetAutoRepairLevelUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_SET_IDLE_MODE: held = Plain<SSetIdleModeUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_RECLAIM_FEATURE: held = Plain<SReclaimFeatureUnitCommand>(topic, data); return true;
		case COMMAND_UNIT_CUSTOM: {
			held = Plain<SCustomUnitCommand>(topic, data);
			const auto* command = static_cast<const SCustomUnitCommand*>(data);
			if (command->params != nullptr && command->params_size > 0) {
				held.floats.assign(command->params, command->params + command->params_size);
			}
			held.floatsAt = OffsetOf(command, &SCustomUnitCommand::params);
			return true;
		}
		default:
			return false;
	}
}

static_assert(REMOVE_COMMAND == CMD_REMOVE && FIGHT_COMMAND == CMD_FIGHT);
static_assert(FIGHT_ON_OPTION == META_KEY && INTERNAL_OPTION == UNIT_COMMAND_OPTION_INTERNAL_ORDER);

/* Whether a unit command is upkeep (Budget.h). */
bool IsUpkeepCommand(const UnitCommand& command, const void* data)
{
	const int options = command.options;
	if (command.topic == COMMAND_UNIT_FIGHT) {
		return IsUpkeep(CMD_FIGHT, options);
	}
	if (command.topic != COMMAND_UNIT_CUSTOM) {
		return (options & INTERNAL_OPTION) != 0;
	}
	const auto* custom = static_cast<const SCustomUnitCommand*>(data);
	if (custom->cmdId == CMD_INSERT && custom->params != nullptr && custom->params_size >= 3) {
		return IsUpkeep(static_cast<int>(custom->params[1]), options | static_cast<int>(custom->params[2]));
	}
	return IsUpkeep(custom->cmdId, options);
}

/* The kind of order of a unit command (Budget.h): UPKEEP, or its topic and
 * options, the unit def of a build and the command id of a custom command, and
 * for an INSERT the inserted command's id and options, as the replay's commands
 * are told apart in reason8.analysis.apm.order_kind. */
Kind KindOf(const UnitCommand& command, const void* data)
{
	if (IsUpkeepCommand(command, data)) {
		return UPKEEP;
	}
	std::int64_t parts[4] = {command.topic, command.options, 0, 0};
	if (command.topic == COMMAND_UNIT_BUILD) {
		parts[2] = static_cast<const SBuildUnitCommand*>(data)->toBuildUnitDefId;
	} else if (command.topic == COMMAND_UNIT_CUSTOM) {
		const auto* custom = static_cast<const SCustomUnitCommand*>(data);
		parts[2] = custom->cmdId;
		if (custom->cmdId == CMD_INSERT && custom->params != nullptr && custom->params_size >= 3) {
			parts[3] = (static_cast<std::int64_t>(custom->params[1]) << 16) ^ static_cast<std::int64_t>(custom->params[2]);
		}
	}
	Kind kind = 1469598103934665603ULL;  // FNV-1a over the parts
	for (std::int64_t part : parts) {
		kind = (kind ^ static_cast<Kind>(part)) * 1099511628211ULL;
	}
	return kind;
}

constexpr int NO_GESTURE = std::numeric_limits<int>::min();

struct Governor {
	int skirmishAIId = -1;
	const SSkirmishAICallback* inner = nullptr;
	SSkirmishAICallback governed;
	Mode mode = Mode::OFF;
	bool limitsOnly = false;  // BARbLimited: BARb's own play under the limits, as BARb plays it
	int teamId = -1;
	int minute = 0;
	std::unique_ptr<Throttle<HeldCommand>> throttle;
	std::unordered_set<int> lostUnits;        // until this team acquires the id again
	std::unordered_map<int, bool> mobileDefs;   // unit def -> can move
	std::unordered_map<int, bool> economyDefs;  // unit def -> builder or factory
	std::unordered_map<int, Recipient> recipientDefs;  // unit def -> its class in the minute records
	std::map<int, long> topics;                // command topic -> commands, for the totals
	long unknownTopics = 0;                    // sent unheld: not a unit command we can copy
	std::function<void(int)> retryTransfer;
	CommandObserver observer;                  // told of every unit command sent to the engine
	CommandRejected rejected;
	bool marking = false;                      // the commands given now are marked (MarkCommands)
	bool soleControl = false;                  // a player gives every command (GiveSoleControl)
	int gestureFrame = NO_GESTURE;             // when the player's last gesture started
	bool checkEmptyWait = false;
	std::unordered_set<int> possibleWait;
	// unit under construction -> the last fire and move state given to it, kept until it is finished
	std::unordered_map<int, std::vector<HeldCommand>> unfinishedUnits;
};

/* Whether commands of BARb's code that buy nothing are kept from spending
 * actions. BARbLimited's are not: it stays the opponent earlier results were
 * measured against. */
bool SparesActions(const Governor& governor)
{
	return governor.mode == Mode::DEFER && !governor.limitsOnly;
}

/* Tells the observer of a unit command that goes to the engine now. */
void Observe(Governor& governor, const UnitCommand& command, const void* data, bool marked, int result)
{
	if (!governor.observer || data == nullptr) {
		return;
	}
	const int frame = governor.inner->Game_getCurrentFrame(governor.skirmishAIId);
	if (marked && result != 0 && governor.rejected) {
		governor.rejected(frame, command);
		return;
	}
	governor.observer(frame, command, data, marked);
}

std::unordered_map<int, Governor*> governors;

void Log(const Governor& governor, const std::string& text)
{
	const std::string line = "Reason8 governor: team " + std::to_string(governor.teamId) + ": " + text;
	governor.inner->Log_log(governor.skirmishAIId, line.c_str());
}

std::string Describe(const Tally& tally, std::size_t held)
{
	return "seen " + std::to_string(tally.seen) + ", sent at once " + std::to_string(tally.sentAtOnce)
		+ ", sent later " + std::to_string(tally.sentLater) + ", deferred " + std::to_string(tally.deferred)
		+ ", collapsed " + std::to_string(tally.collapsed) + ", withdrawn " + std::to_string(tally.withdrawn)
		+ ", expired " + std::to_string(tally.expired) + ", dropped " + std::to_string(tally.dropped)
		+ ", failed " + std::to_string(tally.failed) + ", actions " + std::to_string(tally.actions)
		+ ", worst delay " + std::to_string(tally.worstDelay) + " frames, held " + std::to_string(held);
}

/* A tally's fields in an event. */
void Fields(events::Event& event, const Tally& tally, std::size_t held)
{
	event.Int("seen", tally.seen)
		.Int("sent_at_once", tally.sentAtOnce)
		.Int("sent_later", tally.sentLater)
		.Int("deferred", tally.deferred)
		.Int("collapsed", tally.collapsed)
		.Int("withdrawn", tally.withdrawn)
		.Int("expired", tally.expired)
		.Int("dropped", tally.dropped)
		.Int("failed", tally.failed)
		.Int("actions", tally.actions)
		.Int("worst_delay", tally.worstDelay)
		.Int("held", held);
}

/* The minute's commands by the class of their unit and by priority: only the
 * classes and priorities that had any. */
void RecipientFields(events::Event& event, const Tally& tally, const std::map<SplitKey, long>& held)
{
	event.Object("by_recipient");
	for (int recipient = 0; recipient < RECIPIENTS; ++recipient) {
		bool opened = false;
		for (const bool highPriority : {false, true}) {
			const SplitKey key{recipient, highPriority};
			const auto found = tally.split.find(key);
			const auto heldNow = held.find(key);
			if (found == tally.split.end() && heldNow == held.end()) {
				continue;
			}
			if (!opened) {
				event.Object(RECIPIENT_NAMES[recipient]);
				opened = true;
			}
			const Split split = found == tally.split.end() ? Split() : found->second;
			event.Object(highPriority ? "high" : "normal")
				.Int("seen", split.seen)
				.Int("sent", split.sent)
				.Int("deferred", split.deferred)
				.Int("held", heldNow == held.end() ? 0L : heldNow->second)
				.Int("delay_frames", split.delayFrames)
				.End();
		}
		if (opened) {
			event.End();
		}
	}
	event.End();
}

void LogMinute(Governor& governor, int minute, bool part)
{
	const Tally tally = governor.throttle->TakeMinute();
	{
		events::Event event(governor.skirmishAIId, governor.teamId,
			governor.inner->Game_getCurrentFrame(governor.skirmishAIId), events::Kind::governor_minute);
		event.Int("minute", minute).Bool("part", part);
		Fields(event, tally, governor.throttle->Held());
		event.Items("action_frames", tally.actionFrames);
		RecipientFields(event, tally, governor.throttle->HeldBySplit());
	}
}

void CloseMinutes(Governor& governor, int frame)
{
	const int minute = frame / FRAMES_PER_MINUTE;
	while (governor.minute < minute) {
		LogMinute(governor, governor.minute + 1, false);
		++governor.minute;
	}
}

bool IsMobile(Governor& governor, int unitId)
{
	const int defId = governor.inner->Unit_getDef(governor.skirmishAIId, unitId);
	const auto found = governor.mobileDefs.find(defId);
	if (found != governor.mobileDefs.end()) {
		return found->second;
	}
	const bool mobile = defId >= 0 && governor.inner->UnitDef_getSpeed(governor.skirmishAIId, defId) > 0.f;
	governor.mobileDefs[defId] = mobile;
	return mobile;
}

Recipient RecipientOfUnit(Governor& governor, int unitId)
{
	const int defId = governor.inner->Unit_getDef(governor.skirmishAIId, unitId);
	const auto found = governor.recipientDefs.find(defId);
	if (found != governor.recipientDefs.end()) {
		return found->second;
	}
	const Recipient recipient
		= defId < 0 ? OTHER : RecipientOf(EngineUnitClass(governor.inner, governor.skirmishAIId, defId));
	governor.recipientDefs[defId] = recipient;
	return recipient;
}

bool IsEconomyUnit(Governor& governor, int unitId)
{
	const int defId = governor.inner->Unit_getDef(governor.skirmishAIId, unitId);
	const auto found = governor.economyDefs.find(defId);
	if (found != governor.economyDefs.end()) {
		return found->second;
	}
	const bool economy = defId >= 0
		&& (governor.inner->UnitDef_isBuilder(governor.skirmishAIId, defId)
			|| governor.inner->UnitDef_getBuildSpeed(governor.skirmishAIId, defId) > 0.f);
	governor.economyDefs[defId] = economy;
	return economy;
}

bool IsBeingBuilt(const Governor& governor, int unitId)
{
	const auto* engine = governor.inner;
	return engine->Unit_isBeingBuilt && engine->Unit_isBeingBuilt(governor.skirmishAIId, unitId);
}

/* BARb gives a unit its fire and move state when its construction starts. It
 * has no use for them until it is finished, so keep the last of each until
 * then. False when the command has to go now. */
bool KeepUntilFinished(Governor& governor, HeldCommand& held)
{
	const auto& [topic, unitId, options] = held.command;
	if (topic != COMMAND_UNIT_SET_FIRE_STATE && topic != COMMAND_UNIT_SET_MOVE_STATE) {
		return false;
	}
	const auto unfinished = governor.unfinishedUnits.find(unitId);
	if (unfinished == governor.unfinishedUnits.end()) {
		return false;
	}
	auto& settings = unfinished->second;
	const auto earlier = std::ranges::find(settings, topic, [](const HeldCommand& kept) { return kept.command.topic; });
	if (governor.throttle->Holds(unitId) || !IsBeingBuilt(governor, unitId)) {
		if (earlier != settings.end()) {
			settings.erase(earlier);  // or it would undo this newer one at the finish
		}
		return false;
	}
	if (earlier == settings.end()) {
		settings.push_back(std::move(held));
	} else {
		*earlier = std::move(held);
	}
	return true;
}

/* BARb asks every missile unit for 100 more missiles every 5 s, for ever. With
 * this many still to be made, another request changes nothing. */
constexpr int ENOUGH_MISSILES_QUEUED = 5;

bool AlreadyStockpiling(const Governor& governor, const UnitCommand& command)
{
	const auto& [topic, unitId, options] = command;
	const auto* engine = governor.inner;
	return topic == COMMAND_UNIT_STOCKPILE
		&& (options & UNIT_COMMAND_OPTION_RIGHT_MOUSE_KEY) == 0  // which takes missiles off the queue
		&& !governor.lostUnits.contains(unitId) && !governor.throttle->Holds(unitId)
		&& engine->Unit_getStockpileQueued
		&& engine->Unit_getStockpileQueued(governor.skirmishAIId, unitId) >= ENOUGH_MISSILES_QUEUED;
}

/* A second controller could have a WAIT in flight outside this governor.
 * Recoil returns -1 for spectators and unused player slots. Its AI count
 * includes remote AIs, but Team_hasAIController sees only local ones. */
bool SoleController(const Governor& governor)
{
	const auto* engine = governor.inner;
	const int id = governor.skirmishAIId;
	if (!engine->Game_getPlayerTeam || !engine->Game_getTeams || !engine->Team_hasAIController
			|| !engine->getNumSkirmishAIs || governor.teamId < 0) {
		return false;
	}
	for (int player = 0; player < MAX_PLAYERS; ++player) {
		if (engine->Game_getPlayerTeam(id, player) == governor.teamId) {
			return false;
		}
	}
	// In this Recoil build unused AI slots look like team zero, except
	// slot zero which starts at -1. It can confirm team zero even when
	// the first AI is stock BARb. A local governor also confirms it.
	int teamsWithAI = engine->SkirmishAI_getTeamId(0) == 0 ? 1 : 0;
	for (const auto& entry : governors) {
		if (entry.second->teamId == 0) {
			teamsWithAI = 1;
		}
	}
	const int teams = engine->Game_getTeams(id);
	for (int team = 1; team < teams; ++team) {
		teamsWithAI += engine->Team_hasAIController(id, team);
	}
	return governor.teamId < teams && engine->Team_hasAIController(id, governor.teamId)
		&& teamsWithAI == engine->getNumSkirmishAIs(id);
}

bool IsWait(int commandId)
{
	return commandId >= CMD_WAIT && commandId <= CMD_GATHERWAIT;
}

/* False also when the engine cannot tell whether the unit moves. */
bool IsStationary(const Governor& governor, int unitId)
{
	const auto* engine = governor.inner;
	const int id = governor.skirmishAIId;
	const int def = engine->Unit_getDef(id, unitId);
	return def > 0 && engine->UnitDef_isAbleToMove && engine->UnitDef_getSpeed
		&& (!engine->UnitDef_isAbleToMove(id, def) || engine->UnitDef_getSpeed(id, def) <= 0.f);
}

/* Most commands of a building's queue looked through for a WAIT. */
constexpr int MAX_QUEUE_SCAN = 64;

/* Whether the queue a wait removal reads holds no WAIT. A factory's is its
 * build queue, seldom empty, so a building's queue is looked through. */
bool QueueHasNoWait(const Governor& governor, int unitId)
{
	const auto* engine = governor.inner;
	const int id = governor.skirmishAIId;
	if (!engine->Unit_CurrentCommand_getType || !engine->Unit_getCurrentCommands || !engine->Unit_CurrentCommand_getId) {
		return false;
	}
	// Recoil reports zero commands even for a missing queue (type -1).
	const int type = engine->Unit_CurrentCommand_getType(id, unitId);
	if (type != CCommandQueue::CommandQueueType && type != CCommandQueue::BuildQueueType) {
		return false;
	}
	const int commands = engine->Unit_getCurrentCommands(id, unitId);
	if (commands < 0 || commands > MAX_QUEUE_SCAN) {
		return false;
	}
	for (int index = 0; index < commands; ++index) {
		if (IsWait(engine->Unit_CurrentCommand_getId(id, unitId, index))) {
			return false;
		}
	}
	return true;
}

/* Remember waits at submission, before the throttle can hold them. Even
 * after dispatch an empty queue cannot rule out a wait in transit. Keep
 * the mark across frames and id reuse, and treat unfamiliar INSERTs as uncertain. */
bool EmptyWaitCleanup(Governor& governor, int toId, int commandId, const UnitCommand& command, const void* data)
{
	const int topic = command.topic;
	const auto* custom = topic == COMMAND_UNIT_CUSTOM ? static_cast<const SCustomUnitCommand*>(data) : nullptr;
	// An inserted movement waypoint cannot introduce a WAIT.
	if (custom && custom->cmdId == CMD_INSERT && custom->params_size == 6
		&& custom->params && custom->params[1] == CMD_MOVE) {
		return false;
	}
	if ((topic >= COMMAND_UNIT_WAIT && topic <= COMMAND_UNIT_WAIT_GATHER)
			|| (custom && (custom->cmdId == CMD_INSERT || IsWait(custom->cmdId)))) {
		const int unit = command.unitId;
		if (unit < 0) {
			governor.checkEmptyWait = false;  // a group wait has no single owner
		} else {
			governor.possibleWait.insert(unit);
		}
		return false;
	}
	// CCircuitUnit::RemoveWait on task assignment. WaitTask's bulk removal
	// reads its parameters from a nonempty queue. RecruitTask removes builds.
	if (!custom || custom->cmdId != CMD_REMOVE || toId != COMMAND_TO_ID_ENGINE || commandId != -1
			|| custom->unitId < 0 || custom->groupId != -1 || custom->timeOut != INT_MAX
			|| custom->options != (UNIT_COMMAND_OPTION_ALT_KEY | UNIT_COMMAND_OPTION_CONTROL_KEY)
			|| custom->params_size != 1 || !custom->params || custom->params[0] != CMD_WAIT) {
		return false;
	}
	const int unit = custom->unitId;
	const auto* engine = governor.inner;
	const int id = governor.skirmishAIId;
	if (governor.possibleWait.contains(unit) || governor.throttle->Holds(unit)
			|| !engine->Unit_getTeam || engine->Unit_getTeam(id, unit) != governor.teamId) {
		return false;
	}
	if (SparesActions(governor) && IsStationary(governor, unit)) {
		return QueueHasNoWait(governor, unit) && SoleController(governor);
	}
	// Recoil reports zero commands even for a missing queue (type -1).
	if (!engine->Unit_CurrentCommand_getType || engine->Unit_CurrentCommand_getType(id, unit) != CCommandQueue::CommandQueueType
			|| !engine->Unit_getCurrentCommands || engine->Unit_getCurrentCommands(id, unit) != 0) {
		return false;
	}
	const int def = engine->Unit_getDef(id, unit);
	return def > 0 && engine->UnitDef_isAbleToMove && engine->UnitDef_isAbleToMove(id, def)
		&& engine->UnitDef_getSpeed && engine->UnitDef_getSpeed(id, def) > 0.f && SoleController(governor);
}

/* Who and what a unit command counts for in the minute records. */
struct Accounted {
	Recipient recipient;
	bool highPriority;
};

Accounted AccountFor(Governor& governor, const UnitCommand& command, int frame)
{
	CloseMinutes(governor, frame);
	++governor.topics[command.topic];
	return {.recipient = RecipientOfUnit(governor, command.unitId),
		.highPriority = command.topic == COMMAND_UNIT_BUILD || IsEconomyUnit(governor, command.unitId)};
}

/* Whether a command that is not to one unit still changes what the team's units do or
 * what its allies see. */
bool ActsForTheTeam(int topic)
{
	switch (topic) {
		case COMMAND_DRAWER_POINT_ADD:
		case COMMAND_DRAWER_LINE_ADD:
		case COMMAND_DRAWER_POINT_REMOVE:
		case COMMAND_SEND_RESOURCES:
		case COMMAND_SEND_UNITS:
			return true;
		default:
			return false;
	}
}

/* A command of BARb's while a player has sole control: it goes nowhere. BARb's wrapper
 * throws on any other answer than 0. */
int KeepBack(Governor& governor, int toId, int commandId, int topic, void* data)
{
	HeldCommand held;
	if (data == nullptr || !Copy(topic, data, held)) {
		return ActsForTheTeam(topic)
			? 0
			: governor.inner->Engine_handleCommand(governor.skirmishAIId, toId, commandId, topic, data);
	}
	if (held.command.unitId >= 0 && governor.throttle) {
		const int frame = governor.inner->Game_getCurrentFrame(governor.skirmishAIId);
		const auto [recipient, highPriority] = AccountFor(governor, held.command, frame);
		governor.throttle->WithdrawSubmission(recipient, highPriority);
	}
	return 0;
}

int CALLING_CONV GovernedHandleCommand(int skirmishAIId, int toId, int commandId, int topic, void* data)
{
	Governor& governor = *governors.at(skirmishAIId);
	if (governor.soleControl) {
		return KeepBack(governor, toId, commandId, topic, data);
	}
	HeldCommand held;
	if (data == nullptr || !Copy(topic, data, held)) {
		return governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
	}
	const UnitCommand command = held.command;  // `held` is moved from below
	if (governor.mode == Mode::OFF) {
		const int result = governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
		if (command.unitId >= 0) {  // as in the other modes, not a group's
			Observe(governor, command, data, governor.marking, result);
		}
		return result;
	}
	if (governor.checkEmptyWait && EmptyWaitCleanup(governor, toId, commandId, command, data)) {
		return 0;
	}
	held.marked = governor.marking;
	if (command.unitId < 0) {  // a group command: BARb gives none
		++governor.unknownTopics;
		return governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
	}
	if (SparesActions(governor) && (AlreadyStockpiling(governor, command) || KeepUntilFinished(governor, held))) {
		return 0;
	}
	const int frame = governor.inner->Game_getCurrentFrame(skirmishAIId);
	const auto [recipient, highPriority] = AccountFor(governor, command, frame);
	if (governor.lostUnits.contains(command.unitId)) {
		governor.throttle->WithdrawSubmission(recipient, highPriority);
		return 0;
	}
	// Orders to a factory add to its queue even without shift, so only a mobile
	// unit's orders replace each other.
	const bool collapsible = IsQueuedOrder(topic) && IsMobile(governor, command.unitId);
	const bool supersedes = collapsible && (command.options & UNIT_COMMAND_OPTION_SHIFT_KEY) == 0;
	// Recoil replaces the live route even when the new MOVE will time out
	// immediately. Only direct army moves in defer mode get this deadline.
	const bool directArmyMove = governor.mode == Mode::DEFER && topic == COMMAND_UNIT_MOVE
		&& supersedes && !highPriority;
	const int deadline = directArmyMove ? static_cast<const SMoveUnitCommand*>(data)->timeOut : NO_DEADLINE;
	return governor.throttle->Submit(
		frame, command.unitId, KindOf(command, data), supersedes, collapsible, std::move(held), highPriority, deadline, recipient);
}

/* Sends a unit command to the engine and tells the observer. */
int Send(Governor& governor, HeldCommand& held)
{
	void* data = held.Data();
	const int result = governor.inner->Engine_handleCommand(
		governor.skirmishAIId, COMMAND_TO_ID_ENGINE, -1, held.command.topic, data);
	Observe(governor, held.command, data, held.marked, result);
	return result;
}

/* The throttle of a governor that counts or defers: only one that defers has windows. */
std::unique_ptr<Throttle<HeldCommand>> MakeThrottle(Governor& governor, const std::vector<Window>& windows)
{
	return std::make_unique<Throttle<HeldCommand>>(
		ActionCounter(governor.mode == Mode::DEFER ? windows : std::vector<Window>(),
			[&governor](int unitId) { return IsBeingBuilt(governor, unitId); }),
		[&governor](HeldCommand& held) { return Send(governor, held); });
}

/* The unit was just finished: gives it the settings kept for this frame, in
 * the order their kinds were first given. */
void SendKeptSettings(Governor& governor, int unitId)
{
	auto unit = governor.unfinishedUnits.extract(unitId);
	if (unit.empty()) {
		return;
	}
	const bool marking = governor.marking;
	for (HeldCommand& setting : unit.mapped()) {
		governor.marking = setting.marked;
		GovernedHandleCommand(governor.skirmishAIId, COMMAND_TO_ID_ENGINE, -1, setting.command.topic, setting.Data());
	}
	governor.marking = marking;
}

/* A unit starts being the team's, new or from another team. */
void FollowConstruction(Governor& governor, int unitId)
{
	governor.unfinishedUnits.erase(unitId);
	if (SparesActions(governor) && IsBeingBuilt(governor, unitId)) {
		governor.unfinishedUnits.try_emplace(unitId);
	}
}

Mode ParseCommandBudget(const char* value, bool& valid)
{
	if (value == nullptr || *value == '\0' || std::string_view(value) == "defer") {
		valid = true;
		return Mode::DEFER;
	}
	const std::string_view text(value);
	if (text == "count") {
		valid = true;
		return Mode::COUNT;
	}
	if (text == "off") {
		valid = true;
		return Mode::OFF;
	}
	valid = false;
	return Mode::DEFER;
}

Mode ModeFromOptions(int skirmishAIId, const SSkirmishAICallback* inner, bool& valid, std::string& rawValue)
{
	const char* value = inner->SkirmishAI_OptionValues_getValueByKey(skirmishAIId, "command_budget");
	rawValue = value == nullptr ? "" : value;
	return ParseCommandBudget(value, valid);
}

/* A directory or an empty file at the marker's path opens on Linux but holds
 * no line: neither counts. */
bool MarkerReadable(const std::string& path)
{
	std::ifstream marker(path);
	std::string line;
	return static_cast<bool>(std::getline(marker, line));
}

/* Whether the AI's folder holds CHEATING_MARKER, as BARbLimited's alone does. */
bool IsLimitsOnly(int skirmishAIId, const SSkirmishAICallback* inner)
{
	const char* folder = inner->SkirmishAI_Info_getValueByKey(skirmishAIId, SKIRMISH_AI_PROPERTY_DATA_DIR);
	return folder != nullptr && MarkerReadable(std::string(folder) + "/" + CHEATING_MARKER);
}

/* The AI starts: the event file opened by the first AI of the process, in the
 * engine's writable data directory, where its log and demos are. */
void OpenEvents(const Governor& governor, const std::string& running, const std::string& builtFor, int frame)
{
	const SSkirmishAICallback* inner = governor.inner;
	const int id = governor.skirmishAIId;
	events::Start start;
	start.skirmishAIId = id;
	start.teamId = governor.teamId;
	start.frame = frame;
	const char* shortName = inner->SkirmishAI_Info_getValueByKey(id, "shortName");
	start.shortName = shortName == nullptr ? "" : shortName;
	start.engine = running;
	start.builtFor = builtFor;
	const char* option = inner->SkirmishAI_OptionValues_getValueByKey(id, "event_file");
	bool validEventFile = true;
	start.wanted = ParseOnOffOption(option, true, validEventFile);
	if (start.wanted) {
		char located[4096] = {0};
		if (inner->DataDirs_Roots_locatePath(id, located, sizeof(located), events::DIRECTORY, true, true, true)) {
			start.directory = located;
		}
	}
	for (const char* key : {"command_budget", "reaction_delays", "skill", "batch_cap", "army_control", "general_retreat",
			"general_retreat_cut", "general_explore", "team_pings", "share_builders", "log_inputs", "event_file",
			"unified_player"}) {
		const char* value = inner->SkirmishAI_OptionValues_getValueByKey(id, key);
		if (value != nullptr) {
			start.options.emplace_back(key, value);
		}
	}
	const std::string said = events::Open(start);
	if (!said.empty()) {
		inner->Log_log(id, ("Reason8 library: team " + std::to_string(governor.teamId) + ": " + said).c_str());
	}
}

struct OnOffOptionSpec {
	const char* key;
	const char* noticeCode;
	bool defaultOn;
};

/* Emits one engine log line and one *_unknown notice per AI for each on/off
 * option whose value is neither empty, "on", nor "off". Subsystems read the
 * same options purely through ParseOnOffOption without repeating notices. */
void ReportUnknownOnOffOptions(const Governor& governor, int frame)
{
	constexpr OnOffOptionSpec OPTIONS[] = {
		{"event_file", "event_file_unknown", true},
		{"log_inputs", "log_inputs_unknown", false},
		{"reaction_delays", "reaction_delays_unknown", true},
		{"team_pings", "team_pings_unknown", true},
		{"share_builders", "share_builders_unknown", true},
	};
	const SSkirmishAICallback* inner = governor.inner;
	const int id = governor.skirmishAIId;
	for (const OnOffOptionSpec& spec : OPTIONS) {
		const char* value = inner->SkirmishAI_OptionValues_getValueByKey(id, spec.key);
		bool valid = true;
		ParseOnOffOption(value, spec.defaultOn, valid);
		if (valid) {
			continue;
		}
		const std::string text = std::string("unknown value of the AI option ") + spec.key + ": " + value
			+ "; playing as " + (spec.defaultOn ? "on" : "off");
		inner->Log_log(id, ("Reason8 library: team " + std::to_string(governor.teamId) + ": " + text).c_str());
		events::Event(id, governor.teamId, frame, events::Kind::notice)
			.Str("code", spec.noticeCode)
			.Str("text", text);
	}
}

/* Whose commands go to the engine: the ones of BARb and the models built on it, or
 * the ones of a player in sole control. */
void WriteMode(const Governor& governor, int frame, std::string_view band)
{
	static const char* MODES[] = {"off", "count", "defer"};
	events::Event(governor.skirmishAIId, governor.teamId, frame, events::Kind::governor_mode)
		.Str("mode", MODES[static_cast<int>(governor.mode)])
		.Str("band", band)
		.Int("revision", BUDGET_REVISION)
		.Str("control", governor.soleControl ? "player" : "barb");
}

}  // namespace

const SSkirmishAICallback* InstallGovernor(int skirmishAIId, const SSkirmishAICallback* inner)
{
	Governor* governor = new Governor();
	governor->skirmishAIId = skirmishAIId;
	governor->inner = inner;
	bool validBudget = true;
	std::string rawBudget;
	governor->mode = ModeFromOptions(skirmishAIId, inner, validBudget, rawBudget);
	governor->limitsOnly = IsLimitsOnly(skirmishAIId, inner);
	governor->teamId = inner->SkirmishAI_getTeamId(skirmishAIId);
	governors[skirmishAIId] = governor;

	const char* engine = inner->Engine_Version_getNormal(skirmishAIId);
	const std::string running = engine == nullptr ? "" : engine;
	const std::string builtFor = REASON8_ENGINE_TAG;
	// Recheck the controller table and queue callbacks before enabling on another engine.
	constexpr bool knownEngine = std::string_view(REASON8_ENGINE_TAG) == "2026.09.03";
	governor->checkEmptyWait = knownEngine && governor->mode == Mode::DEFER && running == builtFor;
	const std::string library = "Reason8 library: team " + std::to_string(governor->teamId) + ": built for engine "
		+ builtFor + ", running in engine " + running;
	inner->Log_log(skirmishAIId, library.c_str());
	const int frame = inner->Game_getCurrentFrame(skirmishAIId);
	OpenEvents(*governor, running, builtFor, frame);
	ReportUnknownOnOffOptions(*governor, frame);
	if (!validBudget) {
		const std::string text = "unknown value of the AI option command_budget: " + rawBudget + "; playing as defer";
		Log(*governor, text);
		events::Event(skirmishAIId, governor->teamId, frame, events::Kind::notice)
			.Str("code", "command_budget_unknown")
			.Str("text", text);
	}
	if (!running.starts_with(builtFor)) {
		const std::string mismatch = "Reason8 library: team " + std::to_string(governor->teamId)
			+ ": engine mismatch, rebuild the library for engine " + running;
		inner->Log_log(skirmishAIId, mismatch.c_str());
		events::Event(skirmishAIId, governor->teamId, frame, events::Kind::notice)
			.Str("code", "engine_mismatch")
			.Str("text", "rebuild the library for engine " + running);
	}

	WriteMode(*governor, frame, unified::DEFAULT_DIFFICULTY.band);
	std::memcpy(&governor->governed, inner, sizeof(SSkirmishAICallback));
	governor->governed.Engine_handleCommand = GovernedHandleCommand;
	if (governor->mode == Mode::OFF) {
		return &governor->governed;  // every command passes at once, seen by the observer
	}
	governor->throttle = MakeThrottle(*governor, unified::WindowsOf(unified::DEFAULT_DIFFICULTY));
	return &governor->governed;
}

void GiveSoleControl(int skirmishAIId, std::string_view band, const std::vector<Window>& windows)
{
	Governor& governor = *governors.at(skirmishAIId);
	governor.soleControl = true;
	if (governor.throttle) {
		governor.throttle = MakeThrottle(governor, windows);
	}
	WriteMode(governor, governor.inner->Game_getCurrentFrame(skirmishAIId), band);
}

bool PlayerHasRoom(int skirmishAIId, int frame)
{
	const Governor& governor = *governors.at(skirmishAIId);
	return !governor.throttle || governor.throttle->HasRoom(frame);
}

bool StartGesture(int skirmishAIId)
{
	Governor& governor = *governors.at(skirmishAIId);
	const int frame = governor.inner->Game_getCurrentFrame(skirmishAIId);
	if (!PlayerHasRoom(skirmishAIId, frame)) {
		return false;
	}
	if (governor.throttle) {
		CloseMinutes(governor, frame);
		governor.throttle->Charge(frame);
	}
	governor.gestureFrame = frame;
	return true;
}

bool SendPlayerCommand(int skirmishAIId, int topic, const void* data)
{
	Governor& governor = *governors.at(skirmishAIId);
	HeldCommand held;
	if (data == nullptr || !Copy(topic, data, held) || held.command.unitId < 0) {
		return false;
	}
	held.marked = true;
	const UnitCommand command = held.command;  // `held` is moved from below
	const int frame = governor.inner->Game_getCurrentFrame(skirmishAIId);
	const bool isAllowed = governor.gestureFrame == frame || KindOf(command, data) == UPKEEP;
	if (!governor.throttle) {
		return isAllowed && Send(governor, held) == 0;
	}
	const auto [recipient, highPriority] = AccountFor(governor, command, frame);
	if (!isAllowed || governor.lostUnits.contains(command.unitId)) {
		governor.throttle->WithdrawSubmission(recipient, highPriority);
		return false;
	}
	return governor.throttle->SendCharged(std::move(held), recipient, highPriority) == 0;
}

bool SendPlayerPing(int skirmishAIId, float* position)
{
	const Governor& governor = *governors.at(skirmishAIId);
	if (governor.gestureFrame != governor.inner->Game_getCurrentFrame(skirmishAIId)) {
		return false;
	}
	SAddPointDrawCommand command{position, ""};
	return governor.inner->Engine_handleCommand(
			   skirmishAIId, COMMAND_TO_ID_ENGINE, -1, COMMAND_DRAWER_POINT_ADD, &command)
		== 0;
}

void UpdateGovernor(int skirmishAIId, int frame)
{
	events::Update(frame);  // at the start of a frame, before the AIs decide
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end() || !found->second->throttle) {
		return;
	}
	CloseMinutes(*found->second, frame);
	if (found->second->retryTransfer) {
		found->second->retryTransfer(frame);
	}
	found->second->throttle->Update(frame);
}

void BuildRecovery::TrySend(int skirmishAIId, int unitId)
{
	Governor& governor = *governors.at(skirmishAIId);
	const auto* engine = governor.inner;
	const int frame = engine->Game_getCurrentFrame(skirmishAIId);
	if (tag <= 0 || frame > deadline || governor.lostUnits.contains(unitId)
		|| engine->Unit_getTeam(skirmishAIId, unitId) != governor.teamId
		|| engine->Unit_getCurrentCommands(skirmishAIId, unitId) <= 0
		|| engine->Unit_CurrentCommand_getTag(skirmishAIId, unitId, 0) != tag
		|| engine->Unit_CurrentCommand_getId(skirmishAIId, unitId, 0) != expectedCommand) {
		tag = 0;
		return;
	}

	// Without ALT, Recoil inserts before this exact tag, or ignores the
	// request if the build disappeared in transit. Its 24-bit tags fit a
	// float exactly. Never let a recovery enter the ordinary deferred list.
	float commandParameters[] = {static_cast<float>(tag), CMD_MOVE, 0, x, y, z};
	// SHIFT also prevents BuilderCAI from stopping a new project before
	// it checks whether the tagged order still exists.
	SCustomUnitCommand command{unitId, -1, UNIT_COMMAND_OPTION_SHIFT_KEY, deadline, CMD_INSERT, commandParameters, 6};
	if (governor.throttle && (governor.throttle->Holds(unitId)
		|| !governor.throttle->Fits(unitId, frame, KindOf(Common(COMMAND_UNIT_CUSTOM, command), &command)))) {
		return;
	}
	// Recoil doesn't copy the INSERT deadline to the waypoint. Limit
	// its distance to what this unit could travel in the original second.
	const int def = engine->Unit_getDef(skirmishAIId, unitId);
	const float reach = def > 0 ? engine->UnitDef_getSpeed(skirmishAIId, def) : 0.f;
	const int buildTag = tag;
	tag = 0;
	if (reach <= 0.f) {
		return;
	}
	float position[3];
	engine->Unit_getPos(skirmishAIId, unitId, position);
	const float distance = std::hypot(x - position[0], z - position[2]);
	if (distance <= 0.f) {
		return;
	}
	if (distance > reach) {
		for (int axis = 0; axis < 3; ++axis) {
			commandParameters[axis + 3] = position[axis]
				+ (commandParameters[axis + 3] - position[axis]) * (reach / distance);
		}
	}
	if (GovernedHandleCommand(skirmishAIId, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_CUSTOM, &command) == 0) {
		sentTag = buildTag;
	}
}

void SetTransferRetry(int skirmishAIId, std::function<void(int)> retry)
{
	const auto found = governors.find(skirmishAIId);
	if (found != governors.end()) {
		found->second->retryTransfer = std::move(retry);
	}
}

bool TransferFits(int skirmishAIId, int unitId, int frame)
{
	const Governor& governor = *governors.at(skirmishAIId);
	if (governor.soleControl) {
		return false;
	}
	const SStopUnitCommand stop{unitId, -1, 0, std::numeric_limits<int>::max()};
	return !governor.throttle || governor.throttle->Fits(unitId, frame, KindOf(Common(COMMAND_UNIT_STOP, stop), &stop));
}

bool SendTransfer(int skirmishAIId, int unitId, int recipient)
{
	Governor& governor = *governors.at(skirmishAIId);
	const int frame = governor.inner->Game_getCurrentFrame(skirmishAIId);
	if (!TransferFits(skirmishAIId, unitId, frame) || governor.lostUnits.contains(unitId)
		|| governor.inner->Unit_getTeam(skirmishAIId, unitId) != governor.teamId) {
		return false;
	}
	// while the unit is still the team's
	const Recipient unitClass = RecipientOfUnit(governor, unitId);
	const bool highPriority = IsEconomyUnit(governor, unitId);
	// The engine reads the id synchronously and sends STOP before sharing.
	// Never queue the pointer or send a second STOP through the wrapper.
	SSendUnitsCommand command{};
	command.unitIds = &unitId;
	command.unitIds_size = 1;
	command.receivingTeamId = recipient;
	governor.inner->Engine_handleCommand(skirmishAIId, COMMAND_TO_ID_ENGINE, -1, COMMAND_SEND_UNITS, &command);
	if (command.ret_sentUnits < 1) {
		return false;
	}
	const SStopUnitCommand stop{unitId, -1, 0, std::numeric_limits<int>::max()};
	bool counted = false;
	if (governor.throttle) {
		CloseMinutes(governor, frame);
		++governor.topics[COMMAND_UNIT_STOP];
		counted = governor.throttle->RecordTransferStop(
			unitId, frame, KindOf(Common(COMMAND_UNIT_STOP, stop), &stop), unitClass, highPriority);
	}
	Observe(governor, Common(COMMAND_UNIT_STOP, stop), &stop, false, 0);
	Log(governor, "transfer STOP for unit " + std::to_string(unitId) + " to team " + std::to_string(recipient)
		+ " at frame " + std::to_string(frame) + (counted ? " counted" : " uncharged"));
	return true;
}

void GovernorUnitEvent(int skirmishAIId, int topic, const void* data)
{
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end() || !found->second->throttle) {
		return;
	}
	Governor& governor = *found->second;
	if (topic == EVENT_UNIT_FINISHED) {
		const int unitId = static_cast<const SUnitFinishedEvent*>(data)->unit;
		governor.throttle->Finished(unitId, governor.inner->Game_getCurrentFrame(skirmishAIId));
		SendKeptSettings(governor, unitId);
		return;
	}
	if (governor.mode != Mode::DEFER) {
		return;
	}
	// Both transfer events can also be about an ally's unit. An incoming
	// transfer restores control without cancelling the new owner's orders.
	auto transferOut = [&](const auto& event) {
		if (event.newTeamId == governor.teamId) {
			governor.lostUnits.erase(event.unitId);
			FollowConstruction(governor, event.unitId);
			if (SparesActions(governor) && IsStationary(governor, event.unitId)) {
				governor.possibleWait.insert(event.unitId);  // a WAIT its former owner may have given
			}
			return -1;
		}
		return event.oldTeamId == governor.teamId ? event.unitId : -1;
	};
	int unitId;
	switch (topic) {
		case EVENT_UNIT_DESTROYED:
			unitId = static_cast<const SUnitDestroyedEvent*>(data)->unit;
			break;
		case EVENT_UNIT_CREATED:
			// A reused id must not inherit orders from its previous occupant.
			unitId = static_cast<const SUnitCreatedEvent*>(data)->unit;
			break;
		case EVENT_UNIT_CAPTURED:
			unitId = transferOut(*static_cast<const SUnitCapturedEvent*>(data));
			break;
		case EVENT_UNIT_GIVEN:
			unitId = transferOut(*static_cast<const SUnitGivenEvent*>(data));
			break;
		default:
			return;
	}
	if (unitId < 0) {
		return;
	}
	if (topic == EVENT_UNIT_CREATED) {
		governor.lostUnits.erase(unitId);
		FollowConstruction(governor, unitId);
	} else {
		governor.unfinishedUnits.erase(unitId);
		// BARb's loss handler can still issue commands while removing the old task.
		governor.lostUnits.insert(unitId);
	}
	if (governor.throttle->Holds(unitId)) {
		CloseMinutes(governor, governor.inner->Game_getCurrentFrame(skirmishAIId));
		governor.throttle->Withdraw(unitId);
	}
}

bool GovernorHolds(int skirmishAIId, int unitId)
{
	const auto found = governors.find(skirmishAIId);
	return found != governors.end() && found->second->throttle && found->second->throttle->Holds(unitId);
}

int GovernorWithdrawOrders(int skirmishAIId, int unitId)
{
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end() || !found->second->throttle || !found->second->throttle->Holds(unitId)) {
		return 0;
	}
	CloseMinutes(*found->second, found->second->inner->Game_getCurrentFrame(skirmishAIId));
	return found->second->throttle->WithdrawOrders(unitId);
}

void ReleaseGovernor(int skirmishAIId)
{
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end()) {
		return;
	}
	Governor* governor = found->second;
	if (governor->throttle) {
		const int frame = governor->inner->Game_getCurrentFrame(skirmishAIId);
		CloseMinutes(*governor, frame);
		LogMinute(*governor, governor->minute + 1, true);
		Log(*governor, "total to frame " + std::to_string(frame) + ": "
			+ Describe(governor->throttle->Total(), governor->throttle->Held()));
		events::Event total(skirmishAIId, governor->teamId, frame, events::Kind::governor_total);
		Fields(total, governor->throttle->Total(), governor->throttle->Held());
		total.Object("by_topic");
		for (const auto& [topic, count] : governor->topics) {
			total.Int(std::to_string(topic).c_str(), count);
		}
		total.End().Int("not_governed", governor->unknownTopics);
	}
	events::Close(skirmishAIId, governor->teamId, governor->inner->Game_getCurrentFrame(skirmishAIId));
	governors.erase(found);
	delete governor;
}

void MarkCommands(int skirmishAIId, bool on)
{
	const auto found = governors.find(skirmishAIId);
	if (found != governors.end()) {
		found->second->marking = on;
	}
}

void SetCommandObserver(int skirmishAIId, CommandObserver observer, CommandRejected rejected)
{
	const auto found = governors.find(skirmishAIId);
	if (found != governors.end()) {
		found->second->observer = std::move(observer);
		found->second->rejected = std::move(rejected);
	}
}

const SSkirmishAICallback* EngineCallback(int skirmishAIId)
{
	const auto found = governors.find(skirmishAIId);
	return found == governors.end() ? nullptr : found->second->inner;
}

bool CheatingOn(int skirmishAIId, bool requested)
{
	if (!requested) {
		return false;
	}
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end()) {
		return false;  // no folder was read for the marker: Reason8's default
	}
	const Governor& governor = *found->second;
	if (governor.limitsOnly) {
		return true;
	}
	const std::string text = "the AI option cheating is ignored: Reason8 sees only what its team sees";
	Log(governor, text);
	events::Event(skirmishAIId, governor.teamId, governor.inner->Game_getCurrentFrame(skirmishAIId), events::Kind::notice)
		.Str("code", "cheating_ignored")
		.Str("text", text);
	return false;
}

}  // namespace reason8
