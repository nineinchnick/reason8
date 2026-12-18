/* Reason8 command governor; see Governor.h. GPL-2.0-or-later. */

#include "Governor.h"

#include "Budget.h"
#include "Events.h"
#include "Reason8Build.h"  // REASON8_ENGINE_TAG, written by ai/native/build.sh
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
	int topic = 0;
	bool marked = false;               // given while the AI marked its commands (MarkCommands)
	std::vector<unsigned char> bytes;  // the struct
	std::vector<float> floats;         // what its float pointer points to
	std::vector<int> ints;             // what its int pointer points to
	std::ptrdiff_t floatsAt = -1;      // offset of the float pointer in the struct
	std::ptrdiff_t intsAt = -1;        // offset of the int pointer in the struct
	int target = -1;                   // the unit it is aimed at, if any (TargetOf)
	unsigned targetChanges = 0;        // and its changes when the AI gave it (Governor::unitChanges)
	bool ownTarget = false;            // a reclaim: aimed at a unit of the team, and only while it is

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
HeldCommand Plain(int topic, const void* data)
{
	HeldCommand held;
	held.topic = topic;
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

/* The wrapper has no area repair, so the player gives one as a custom command
 * with the engine's CMD_REPAIR id; it replaces a queue as a repair does. */
bool IsCustomRepair(int topic, const void* data)
{
	return topic == COMMAND_UNIT_CUSTOM && static_cast<const SCustomUnitCommand*>(data)->cmdId == CMD_REPAIR;
}

/* The unit a command is aimed at: the one it repairs, guards, attacks,
 * captures, reclaims or boards, given by its struct or, as a custom command,
 * by its one parameter. None for one aimed at a place or at nothing. */
std::optional<int> TargetOf(int topic, const void* data)
{
	switch (topic) {
		case COMMAND_UNIT_REPAIR: return static_cast<const SRepairUnitCommand*>(data)->toRepairUnitId;
		case COMMAND_UNIT_GUARD: return static_cast<const SGuardUnitCommand*>(data)->toGuardUnitId;
		case COMMAND_UNIT_ATTACK: return static_cast<const SAttackUnitCommand*>(data)->toAttackUnitId;
		case COMMAND_UNIT_CAPTURE: return static_cast<const SCaptureUnitCommand*>(data)->toCaptureUnitId;
		case COMMAND_UNIT_RECLAIM_UNIT: return static_cast<const SReclaimUnitUnitCommand*>(data)->toReclaimUnitId;
		case COMMAND_UNIT_LOAD_ONTO: return static_cast<const SLoadOntoUnitCommand*>(data)->transporterUnitId;
		case COMMAND_UNIT_D_GUN: return static_cast<const SDGunUnitCommand*>(data)->toAttackUnitId;
		case COMMAND_UNIT_CUSTOM: {
			const auto* custom = static_cast<const SCustomUnitCommand*>(data);
			const bool aimed = custom->cmdId == CMD_REPAIR || custom->cmdId == CMD_GUARD || custom->cmdId == CMD_ATTACK
				|| custom->cmdId == CMD_CAPTURE || custom->cmdId == CMD_RECLAIM || custom->cmdId == CMD_LOAD_ONTO;
			if (!aimed || custom->params == nullptr || custom->params_size != 1) {
				return std::nullopt;
			}
			return static_cast<int>(custom->params[0]);
		}
		default:
			return std::nullopt;
	}
}

/* The engine's id of the command a unit command puts in the unit's queue, as
 * Unit_CurrentCommand_getId gives it (toInternalUnitCommandTopic of the
 * engine's AISCommands.cpp): none for one that sets a state of the unit,
 * stops it or takes a command out of its queue. */
std::optional<int> QueuedCommandId(int topic, const void* data)
{
	switch (topic) {
		case COMMAND_UNIT_BUILD: return -static_cast<const SBuildUnitCommand*>(data)->toBuildUnitDefId;
		case COMMAND_UNIT_WAIT: return CMD_WAIT;
		case COMMAND_UNIT_WAIT_TIME: return CMD_TIMEWAIT;
		case COMMAND_UNIT_WAIT_DEATH: return CMD_DEATHWAIT;
		case COMMAND_UNIT_WAIT_SQUAD: return CMD_SQUADWAIT;
		case COMMAND_UNIT_WAIT_GATHER: return CMD_GATHERWAIT;
		case COMMAND_UNIT_MOVE: return CMD_MOVE;
		case COMMAND_UNIT_PATROL: return CMD_PATROL;
		case COMMAND_UNIT_FIGHT: return CMD_FIGHT;
		case COMMAND_UNIT_ATTACK: case COMMAND_UNIT_ATTACK_AREA: return CMD_ATTACK;
		case COMMAND_UNIT_GUARD: return CMD_GUARD;
		case COMMAND_UNIT_REPAIR: return CMD_REPAIR;
		case COMMAND_UNIT_LOAD_UNITS: case COMMAND_UNIT_LOAD_UNITS_AREA: return CMD_LOAD_UNITS;
		case COMMAND_UNIT_LOAD_ONTO: return CMD_LOAD_ONTO;
		case COMMAND_UNIT_UNLOAD_UNITS_AREA: return CMD_UNLOAD_UNITS;
		case COMMAND_UNIT_UNLOAD_UNIT: return CMD_UNLOAD_UNIT;
		case COMMAND_UNIT_RECLAIM_UNIT: case COMMAND_UNIT_RECLAIM_FEATURE: case COMMAND_UNIT_RECLAIM_AREA:
			return CMD_RECLAIM;
		case COMMAND_UNIT_D_GUN: case COMMAND_UNIT_D_GUN_POS: return CMD_MANUALFIRE;
		case COMMAND_UNIT_RESTORE_AREA: return CMD_RESTORE;
		case COMMAND_UNIT_RESURRECT: case COMMAND_UNIT_RESURRECT_AREA: return CMD_RESURRECT;
		case COMMAND_UNIT_CAPTURE: case COMMAND_UNIT_CAPTURE_AREA: return CMD_CAPTURE;
		case COMMAND_UNIT_CUSTOM: {
			const auto* custom = static_cast<const SCustomUnitCommand*>(data);
			if (custom->cmdId == CMD_INSERT) {  // the inserted command's id, after its position
				if (custom->params == nullptr || custom->params_size < 2) {
					return std::nullopt;
				}
				return static_cast<int>(custom->params[1]);
			}
			if (custom->cmdId == CMD_REMOVE || custom->cmdId == CMD_STOP) {
				return std::nullopt;
			}
			return custom->cmdId;
		}
		default:
			return std::nullopt;
	}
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

/* The kind of order of a unit command (Budget.h): its topic and options, the
 * unit def of a build and the command id of a custom command, and for an
 * INSERT the inserted command's id and options, as the replay's commands are
 * told apart in reason8.analysis.apm.order_kind. */
Kind KindOf(int topic, const void* data)
{
	const auto* common = static_cast<const SStopUnitCommand*>(data);
	std::int64_t parts[4] = {topic, common->options, 0, 0};
	if (topic == COMMAND_UNIT_BUILD) {
		parts[2] = static_cast<const SBuildUnitCommand*>(data)->toBuildUnitDefId;
	} else if (topic == COMMAND_UNIT_CUSTOM) {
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

struct Governor {
	int skirmishAIId = -1;
	const SSkirmishAICallback* inner = nullptr;
	SSkirmishAICallback governed;
	Mode mode = Mode::OFF;
	int teamId = -1;
	int minute = 0;
	std::unique_ptr<Throttle<HeldCommand>> throttle;
	std::unordered_set<int> lostUnits;        // until this team acquires the id again
	std::unordered_map<int, unsigned> unitChanges;  // by unit id: how often it was created, lost or moved team
	std::unordered_map<int, bool> mobileDefs;   // unit def -> can move
	std::unordered_map<int, bool> economyDefs;  // unit def -> builder or factory
	std::unordered_map<int, Recipient> recipientDefs;  // unit def -> its class in the minute records
	std::map<int, long> topics;                // command topic -> commands, for the totals
	long unknownTopics = 0;                    // sent unheld: not a unit command we can copy
	std::function<void(int)> retryTransfer;
	std::unordered_map<int, std::vector<SentCommand>> sentCommands;  // by unit: its latest commands that fill a queue
	CommandObserver observer;                  // told of every unit command sent to the engine
	CommandRejected rejected;
	bool marking = false;                      // the commands given now are marked (MarkCommands)
	bool checkEmptyWait = false;
	std::unordered_set<int> possibleWait;
};

/* Adds `command` to a unit's latest commands, dropping those sent more than
 * SENT_COMMAND_FRAMES before it and the oldest beyond SENT_COMMANDS_KEPT. */
void Keep(std::vector<SentCommand>& commands, SentCommand command)
{
	std::erase_if(commands, [&](const SentCommand& kept) { return command.frame - kept.frame > SENT_COMMAND_FRAMES; });
	if (commands.size() >= SENT_COMMANDS_KEPT) {
		commands.erase(commands.begin());
	}
	commands.push_back(command);
}

/* Tells the observer of a unit command that goes to the engine now, and
 * keeps one the engine took (GovernorSentCommands). */
void Observe(Governor& governor, int topic, const void* data, bool marked, int result)
{
	if (data == nullptr) {
		return;
	}
	const int frame = governor.inner->Game_getCurrentFrame(governor.skirmishAIId);
	const std::optional<int> queued = QueuedCommandId(topic, data);
	if (result == 0 && queued) {
		// every unit command struct starts with the unit's id
		Keep(governor.sentCommands[static_cast<const SStopUnitCommand*>(data)->unitId], {frame, *queued});
	}
	if (!governor.observer) {
		return;
	}
	if (marked && result != 0 && governor.rejected) {
		governor.rejected(frame, topic, data);
		return;
	}
	governor.observer(frame, topic, data, marked);
}

std::unordered_map<int, Governor*> governors;

void Log(const Governor& governor, const std::string& text)
{
	const std::string line = "Reason8 governor: team " + std::to_string(governor.teamId) + ": " + text;
	governor.inner->Log_log(governor.skirmishAIId, line.c_str());
}

/* A unit was created, lost or moved team: an id held commands target may be
 * another unit's now, or no longer the team's. */
void CountChange(Governor& governor, int topic, const void* data)
{
	switch (topic) {
		case EVENT_UNIT_DESTROYED: {
			const int unit = static_cast<const SUnitDestroyedEvent*>(data)->unit;
			++governor.unitChanges[unit];
			break;
		}
		case EVENT_UNIT_CREATED: ++governor.unitChanges[static_cast<const SUnitCreatedEvent*>(data)->unit]; break;
		case EVENT_UNIT_CAPTURED: ++governor.unitChanges[static_cast<const SUnitCapturedEvent*>(data)->unitId]; break;
		case EVENT_UNIT_GIVEN: ++governor.unitChanges[static_cast<const SUnitGivenEvent*>(data)->unitId]; break;
		case EVENT_ENEMY_DESTROYED: ++governor.unitChanges[static_cast<const SEnemyDestroyedEvent*>(data)->enemy]; break;
		case EVENT_ENEMY_CREATED: ++governor.unitChanges[static_cast<const SEnemyCreatedEvent*>(data)->enemy]; break;
		default: break;
	}
}

/* Whether a held command aimed at a unit may still go to the engine: its
 * target is the unit it was when the AI gave it, as far as the team has heard,
 * and a reclaim's still the team's. A deferred command could otherwise repair
 * or attack a unit that took over the id of a dead one, or reclaim a
 * structure given to an ally since. The team hears of its own units, of
 * enemies that die or appear in sight or on radar, and of allied units an
 * allied Reason8 passes on (GovernorTargetLost); an enemy that died unseen
 * is not known to be gone. A command aimed at no unit passes. */
bool StillAimed(Governor& governor, const HeldCommand& held)
{
	if (held.target < 0) {
		return true;
	}
	const auto changes = governor.unitChanges.find(held.target);
	const unsigned now = changes == governor.unitChanges.end() ? 0 : changes->second;
	const bool same = now == held.targetChanges;
	if (same && (!held.ownTarget || governor.inner->Unit_getTeam(governor.skirmishAIId, held.target) == governor.teamId)) {
		return true;
	}
	int unit = -1;  // every unit command struct starts with the unit's id
	std::memcpy(&unit, held.bytes.data(), sizeof(unit));
	Log(governor, "not sending a command to unit " + std::to_string(unit) + " aimed at unit "
		+ std::to_string(held.target) + ": " + (same ? "no longer the team's" : "no longer the unit it was when given"));
	return false;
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

/* Remember waits at submission, before the throttle can hold them. Even
 * after dispatch an empty queue cannot rule out a wait in transit. Keep
 * the mark across frames and id reuse, and treat unfamiliar INSERTs as uncertain. */
bool EmptyWaitCleanup(Governor& governor, int toId, int commandId, int topic, const void* data)
{
	const auto* custom = topic == COMMAND_UNIT_CUSTOM ? static_cast<const SCustomUnitCommand*>(data) : nullptr;
	// An inserted movement waypoint cannot introduce a WAIT.
	if (custom && custom->cmdId == CMD_INSERT && custom->params_size == 6
		&& custom->params && custom->params[1] == CMD_MOVE) {
		return false;
	}
	if ((topic >= COMMAND_UNIT_WAIT && topic <= COMMAND_UNIT_WAIT_GATHER)
			|| (custom && (custom->cmdId == CMD_INSERT || (custom->cmdId >= CMD_WAIT && custom->cmdId <= CMD_GATHERWAIT)))) {
		const int unit = static_cast<const SStopUnitCommand*>(data)->unitId;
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
	// Recoil reports zero commands even for a missing queue (type -1).
	if (governor.possibleWait.contains(unit) || governor.throttle->Holds(unit)
			|| !engine->Unit_getTeam || engine->Unit_getTeam(id, unit) != governor.teamId
			|| !engine->Unit_CurrentCommand_getType || engine->Unit_CurrentCommand_getType(id, unit) != CCommandQueue::CommandQueueType
			|| !engine->Unit_getCurrentCommands || engine->Unit_getCurrentCommands(id, unit) != 0) {
		return false;
	}
	const int def = engine->Unit_getDef(id, unit);
	return def > 0 && engine->UnitDef_isAbleToMove && engine->UnitDef_isAbleToMove(id, def)
		&& engine->UnitDef_getSpeed && engine->UnitDef_getSpeed(id, def) > 0.f && SoleController(governor);
}

int CALLING_CONV GovernedHandleCommand(int skirmishAIId, int toId, int commandId, int topic, void* data)
{
	Governor& governor = *governors.at(skirmishAIId);
	HeldCommand held;
	if (data == nullptr || !Copy(topic, data, held)) {
		return governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
	}
	if (governor.mode == Mode::OFF) {
		const int result = governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
		if (static_cast<const SStopUnitCommand*>(data)->unitId >= 0) {  // as in the other modes, not a group's
			Observe(governor, topic, data, governor.marking, result);
		}
		return result;
	}
	if (governor.checkEmptyWait && EmptyWaitCleanup(governor, toId, commandId, topic, data)) {
		return 0;
	}
	held.marked = governor.marking;
	if (const std::optional<int> target = TargetOf(topic, data); target && *target >= 0) {
		held.target = *target;
		held.targetChanges = governor.unitChanges[*target];
		held.ownTarget = topic == COMMAND_UNIT_RECLAIM_UNIT;
	}
	// Every unit command struct starts with `int unitId; int groupId; short options;`.
	const auto* common = static_cast<const SStopUnitCommand*>(data);
	if (common->unitId < 0) {  // a group command: BARb gives none
		++governor.unknownTopics;
		return governor.inner->Engine_handleCommand(skirmishAIId, toId, commandId, topic, data);
	}
	const int frame = governor.inner->Game_getCurrentFrame(skirmishAIId);
	CloseMinutes(governor, frame);
	++governor.topics[topic];
	const bool highPriority = topic == COMMAND_UNIT_BUILD || IsEconomyUnit(governor, common->unitId);
	const Recipient recipient = RecipientOfUnit(governor, common->unitId);
	if (governor.lostUnits.contains(common->unitId)) {
		governor.throttle->WithdrawSubmission(recipient, highPriority);
		return 0;
	}
	// Orders to a factory add to its queue even without shift, so only a mobile
	// unit's orders replace each other.
	const bool collapsible = (IsQueuedOrder(topic) || IsCustomRepair(topic, data)) && IsMobile(governor, common->unitId);
	const bool supersedes = collapsible && (common->options & UNIT_COMMAND_OPTION_SHIFT_KEY) == 0;
	// Recoil replaces the live route even when the new MOVE will time out
	// immediately. Only direct army moves in defer mode get this deadline.
	const bool directArmyMove = governor.mode == Mode::DEFER && topic == COMMAND_UNIT_MOVE
		&& supersedes && !highPriority;
	const int deadline = directArmyMove ? static_cast<const SMoveUnitCommand*>(data)->timeOut : NO_DEADLINE;
	return governor.throttle->Submit(
		frame, common->unitId, KindOf(topic, data), supersedes, collapsible, std::move(held), highPriority, deadline, recipient);
}

Mode ModeFromOptions(int skirmishAIId, const SSkirmishAICallback* inner)
{
	const char* value = inner->SkirmishAI_OptionValues_getValueByKey(skirmishAIId, "command_budget");
	if (value == nullptr || std::strcmp(value, "defer") == 0) {
		return Mode::DEFER;
	}
	if (std::strcmp(value, "count") == 0) {
		return Mode::COUNT;
	}
	return Mode::OFF;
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
	start.wanted = option == nullptr || std::strcmp(option, "off") != 0;
	if (start.wanted) {
		char located[4096] = {0};
		if (inner->DataDirs_Roots_locatePath(id, located, sizeof(located), events::DIRECTORY, true, true, true)) {
			start.directory = located;
		}
	}
	for (const char* key : {"command_budget", "reaction_delays", "skill", "batch_cap", "army_control", "clamp_game_time",
			"general_retreat", "general_retreat_cut", "team_pings", "share_builders",
			"log_inputs", "event_file"}) {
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

}  // namespace

const SSkirmishAICallback* InstallGovernor(int skirmishAIId, const SSkirmishAICallback* inner)
{
	Governor* governor = new Governor();
	governor->skirmishAIId = skirmishAIId;
	governor->inner = inner;
	governor->mode = ModeFromOptions(skirmishAIId, inner);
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
	if (!running.starts_with(builtFor)) {
		const std::string mismatch = "Reason8 library: team " + std::to_string(governor->teamId)
			+ ": engine mismatch, rebuild the library for engine " + running;
		inner->Log_log(skirmishAIId, mismatch.c_str());
		events::Event(skirmishAIId, governor->teamId, frame, events::Kind::notice)
			.Str("code", "engine_mismatch")
			.Str("text", "rebuild the library for engine " + running);
	}

	static const char* MODES[] = {"off", "count", "defer"};
	events::Event(skirmishAIId, governor->teamId, frame, events::Kind::governor_mode)
		.Str("mode", MODES[static_cast<int>(governor->mode)])
		.Str("band", "30-40");
	std::memcpy(&governor->governed, inner, sizeof(SSkirmishAICallback));
	governor->governed.Engine_handleCommand = GovernedHandleCommand;
	if (governor->mode == Mode::OFF) {
		return &governor->governed;  // every command passes at once, seen by the observer
	}
	std::vector<Window> windows;
	if (governor->mode == Mode::DEFER) {
		windows = Band30To40();
	}
	governor->throttle = std::make_unique<Throttle<HeldCommand>>(
		ActionCounter(windows),
		[governor](HeldCommand& held) {
			void* data = held.Data();
			const int result = governor->inner->Engine_handleCommand(
				governor->skirmishAIId, COMMAND_TO_ID_ENGINE, -1, held.topic, data);
			Observe(*governor, held.topic, data, held.marked, result);
			return result;
		},
		[governor](const HeldCommand& held) { return StillAimed(*governor, held); });
	return &governor->governed;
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
		|| !governor.throttle->Fits(unitId, frame, KindOf(COMMAND_UNIT_CUSTOM, &command)))) {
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
	const SStopUnitCommand stop{unitId, -1, 0, std::numeric_limits<int>::max()};
	return !governor.throttle || governor.throttle->Fits(unitId, frame, KindOf(COMMAND_UNIT_STOP, &stop));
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
			unitId, frame, KindOf(COMMAND_UNIT_STOP, &stop), unitClass, highPriority);
	}
	Observe(governor, COMMAND_UNIT_STOP, &stop, false, 0);
	Log(governor, "transfer STOP for unit " + std::to_string(unitId) + " to team " + std::to_string(recipient)
		+ " at frame " + std::to_string(frame) + (counted ? " counted" : " uncharged"));
	return true;
}

/* A unit created, destroyed, captured or given, to or from the team: the
 * commands sent to its id before were another unit's, or another player's,
 * in every mode. */
void ForgetSentCommands(Governor& governor, int topic, const void* data)
{
	switch (topic) {
		case EVENT_UNIT_CREATED: governor.sentCommands.erase(static_cast<const SUnitCreatedEvent*>(data)->unit); break;
		case EVENT_UNIT_DESTROYED: governor.sentCommands.erase(static_cast<const SUnitDestroyedEvent*>(data)->unit); break;
		case EVENT_UNIT_CAPTURED: governor.sentCommands.erase(static_cast<const SUnitCapturedEvent*>(data)->unitId); break;
		case EVENT_UNIT_GIVEN: governor.sentCommands.erase(static_cast<const SUnitGivenEvent*>(data)->unitId); break;
		default: break;
	}
}

void GovernorUnitEvent(int skirmishAIId, int topic, const void* data)
{
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end()) {
		return;
	}
	Governor& governor = *found->second;
	ForgetSentCommands(governor, topic, data);
	if (!governor.throttle) {
		return;
	}
	if (topic == EVENT_UNIT_FINISHED) {
		governor.throttle->Finished(static_cast<const SUnitFinishedEvent*>(data)->unit,
			governor.inner->Game_getCurrentFrame(skirmishAIId));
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
			return -1;
		}
		return event.oldTeamId == governor.teamId ? event.unitId : -1;
	};
	CountChange(governor, topic, data);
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
	} else {
		// BARb's loss handler can still issue commands while removing the old task.
		governor.lostUnits.insert(unitId);
	}
	if (governor.throttle->Holds(unitId)) {
		CloseMinutes(governor, governor.inner->Game_getCurrentFrame(skirmishAIId));
		governor.throttle->Withdraw(unitId);
	}
}

void GovernorTargetLost(int skirmishAIId, int unitId)
{
	const auto found = governors.find(skirmishAIId);
	if (found != governors.end()) {
		++found->second->unitChanges[unitId];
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

std::span<const SentCommand> GovernorSentCommands(int skirmishAIId, int unitId)
{
	const auto governor = governors.find(skirmishAIId);
	if (governor == governors.end()) {
		return {};
	}
	const auto sent = governor->second->sentCommands.find(unitId);
	if (sent == governor->second->sentCommands.end()) {
		return {};
	}
	// Keep drops old commands only when the unit is given a new one
	const int frame = governor->second->inner->Game_getCurrentFrame(skirmishAIId);
	const auto recent = std::ranges::find_if(sent->second, [&](const SentCommand& command) {
		return frame - command.frame <= SENT_COMMAND_FRAMES;
	});
	return {recent, sent->second.end()};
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

namespace {

/* A directory or an empty file at the marker's path opens on Linux but holds
 * no line: neither counts. */
bool MarkerReadable(const std::string& path)
{
	std::ifstream marker(path);
	std::string line;
	return static_cast<bool>(std::getline(marker, line));
}

}  // namespace

bool CheatingOn(int skirmishAIId, bool requested)
{
	if (!requested) {
		return false;
	}
	const auto found = governors.find(skirmishAIId);
	if (found == governors.end()) {
		return false;  // no folder to read the marker from: Reason8's default
	}
	const Governor& governor = *found->second;
	const char* folder = governor.inner->SkirmishAI_Info_getValueByKey(skirmishAIId, SKIRMISH_AI_PROPERTY_DATA_DIR);
	if (folder != nullptr && MarkerReadable(std::string(folder) + "/" + CHEATING_MARKER)) {
		return true;  // BARbLimited: BARb's own play under the limits, as BARb plays it
	}
	const std::string text = "the AI option cheating is ignored: Reason8 sees only what its team sees";
	Log(governor, text);
	events::Event(skirmishAIId, governor.teamId, governor.inner->Game_getCurrentFrame(skirmishAIId), events::Kind::notice)
		.Str("code", "cheating_ignored")
		.Str("text", text);
	return false;
}

}  // namespace reason8
