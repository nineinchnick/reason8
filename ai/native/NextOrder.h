/* Reason8 next order: the bot, as one player, decides the next order for a
 * builder that has nothing to do, as a person notices an idle builder and
 * gives it something to do (ADR 0007), and gives the engine's commands for it
 * itself (ADR 0008). For BARb's AngelScript scripts. GPL-2.0-or-later. */

#ifndef REASON8_NEXT_ORDER_H
#define REASON8_NEXT_ORDER_H

#include "OwnOrders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

class asIScriptEngine;
namespace circuit {
class CCircuitAI;
}

namespace reason8 {

/* A unit after its idle event, as the state export and `bot check` read it. */
struct Idle {
	int since;     // the frame of its idle event
	int busyFrom;  // the frame of the first order since, -1 for none

	void Ordered(int frame)
	{
		if (busyFrom < 0) {
			busyFrom = frame;
		}
	}

	/* Whether it is idle in the state before `frame`. */
	bool CountsAt(int frame) const { return since < frame && (busyFrom < 0 || busyFrom >= frame); }
};

/* A commander fires its D-gun while it carries out an order of ours, with
 * BARb's own action (CDGunAction), as on BARb's builder tasks. That action
 * gives the engine a manual fire without shift, which clears the unit's queue:
 * what is left of the order is given again once the shot is over. */
constexpr int MANUAL_FIRE_COMMAND_ID = 105;
/* CDGunAction lets a shot expire after 5 s. The engine clears the queue even
 * for a shot that reaches it too late to fire. */
constexpr int D_GUN_EXPIRES_FRAMES = 5 * 30;

/* Decoy commanders and other armed builders have a manual weapon too. */
inline bool FiresDGun(bool isCommander, bool hasDGun)
{
	return isCommander && hasDGun;
}

/* A command in a unit's queue, with its first parameters. */
struct QueuedCommand {
	int id = 0;
	int parameterCount = 0;
	std::array<float, 3> parameters{};
};

inline bool HasDGunQueued(const std::vector<QueuedCommand>& queued)
{
	return std::ranges::find(queued, MANUAL_FIRE_COMMAND_ID, &QueuedCommand::id) != queued.end();
}

inline bool IsQueuedAs(const OwnOrder& order, const QueuedCommand& queued, int unitLimit)
{
	if (queued.id == 0 || queued.id != order.commandId) {
		return false;
	}
	const auto& parameters = queued.parameters;
	switch (order.command) {
		case Command::BUILD:
			return queued.parameterCount == 3 && SiteCommand{queued.id, parameters[0], parameters[2]}.Matches(order);
		case Command::HELP_BUILD:
		case Command::REPAIR:
		case Command::RECLAIM_UNIT:
		case Command::GUARD:
			return queued.parameterCount == 1 && parameters[0] == order.targetId;
		case Command::RECLAIM:
		case Command::RESURRECT:
			return queued.parameterCount == 1 && parameters[0] == unitLimit + order.targetId;
		case Command::FIGHT:
		case Command::WAIT:
			break;
	}
	return false;
}

/* The first order of a batch still in its unit's queue (0 for `first`), none
 * when the queue holds none of them. */
inline std::optional<std::size_t> FirstOrderQueued(const OwnOrder& first, const std::vector<OwnOrder>& batch,
	const std::vector<QueuedCommand>& queued, int unitLimit)
{
	for (std::size_t position = 0; position <= batch.size(); ++position) {
		const OwnOrder& order = position == 0 ? first : batch[position - 1];
		if (std::ranges::any_of(queued, [&](const auto& command) { return IsQueuedAs(order, command, unitLimit); })) {
			return position;
		}
	}
	return std::nullopt;
}

/* The order of a batch at `position`, 0 for the first. */
inline const OwnOrder& OrderAt(const OwnOrder& first, const std::vector<OwnOrder>& batch, std::size_t position)
{
	return position == 0 ? first : batch[position - 1];
}

/* The order of a batch that its builder is on. */
struct OrderUnderWay {
	std::optional<std::size_t> position;  // none when the queue shows none of them
	int resurrected = -1;  // the unit a resurrection made, while the builder repairs it
};

/* The first order still in the queue, or the resurrection before it. The
 * engine puts a repair of the new unit in the place of a finished
 * resurrection's command: no order has that command, and the next order of the
 * batch, perhaps far away, would pass for the one the builder is on. */
inline OrderUnderWay CurrentOrderOf(const OwnOrder& first, const std::vector<OwnOrder>& batch,
	const std::vector<QueuedCommand>& queued, int unitLimit)
{
	const std::optional<std::size_t> firstQueued = FirstOrderQueued(first, batch, queued, unitLimit);
	const OrderUnderWay asQueued{.position = firstQueued};
	if (queued.empty() || queued.front().id != EngineCommandId(Command::REPAIR, 0) || queued.front().parameterCount != 1
		|| (firstQueued.has_value() && IsQueuedAs(OrderAt(first, batch, *firstQueued), queued.front(), unitLimit))) {
		return asQueued;
	}
	for (std::size_t before = firstQueued.value_or(batch.size() + 1); before > 0; --before) {
		if (OrderAt(first, batch, before - 1).command == Command::RESURRECT) {
			return {.position = before - 1, .resurrected = static_cast<int>(queued.front().parameters[0])};
		}
	}
	return asQueued;
}

/* The ground a structure stands on, in map units. */
struct Footprint {
	float x = 0.f;
	float z = 0.f;
	float halfX = 0.f;
	float halfZ = 0.f;
};

/* The footprint of a structure of `xSquares` by `zSquares` engine squares (8 map
 * units each) that faces `facing`: east and west turn it on its side. */
inline Footprint FootprintAt(float x, float z, int xSquares, int zSquares, int facing)
{
	const bool sideways = facing % 2 == 1;
	return {.x = x, .z = z, .halfX = 4.f * static_cast<float>(sideways ? zSquares : xSquares),
		.halfZ = 4.f * static_cast<float>(sideways ? xSquares : zSquares)};
}

/* Where a builder stands, and how far from there the middle of a structure can
 * be for it to work on it. */
struct BuildReach {
	float x = 0.f;
	float z = 0.f;
	float range = 0.f;

	bool Covers(float structureX, float structureZ) const
	{
		return std::hypot(structureX - x, structureZ - z) <= range;
	}
};

/* Whether a builder whose build command for the site `ordered` is still queued
 * can be at work on a structure of that type on `standing`. The engine lets it
 * join any unfinished one whose footprint overlaps the site's, a teammate's too
 * (CBuilder::StartBuild). It keeps the command until the structure is at full
 * health, so a finished one that was damaged is repaired first
 * (CBuilder::UpdateBuild). A builder that was not at work on a finished one
 * there loses its command at once, and cannot be mistaken for one that is.
 *
 * That its site is in range is not enough. The engine lets a builder join a
 * structure that lies just out of its range, and then does nothing, neither
 * building nor dropping the command (CBuilder::UpdateBuild). */
inline bool IsWorkedOnFrom(const BuildReach& builder, const Footprint& ordered, const Footprint& standing,
	bool isUnfinished, bool isDamaged)
{
	return (isUnfinished || isDamaged) && builder.Covers(standing.x, standing.z)
		&& std::abs(ordered.x - standing.x) < ordered.halfX + standing.halfX
		&& std::abs(ordered.z - standing.z) < ordered.halfZ + standing.halfZ;
}

/* What is seen of a builder and the place or target of an order of its batch. */
struct WorkSeen {
	bool inReach = false;       // near enough, with a margin, to be working on a target
	bool inBuildRange = false;  // where the engine lets it build at the site
	bool needsWork = false;     // a structure there that it reaches is unfinished or damaged (IsWorkedOnFrom)
	bool clearsSite = false;    // it reclaims a feature that stands on the site
};

/* Whether a builder works on `order`. Standing near is enough for a job: its
 * target is there, and reclaiming one shows nothing until it is over. For a
 * structure it is not: the engine can refuse to start it without dropping the
 * command. A frame in range counts although it does not grow: the builder
 * waits for metal or energy. */
inline bool WorksOn(const OwnOrder& order, const WorkSeen& seen)
{
	if (!order.IsStructure()) {
		return seen.inReach;
	}
	return seen.clearsSite || (seen.needsWork && seen.inBuildRange);
}

/* Whether a builder works on the order it is on, `current` by CurrentOrderOf.
 * One it only happens to stand near while an earlier one is stuck does not
 * count. When its queue shows none of them, as when the game's Lua has moved
 * a site, any may be the one. */
template <typename See>
bool WorksOnCurrentOrder(const OwnOrder& first, const std::vector<OwnOrder>& batch, const OrderUnderWay& current,
	See&& see)
{
	const auto works = [&](const OwnOrder& order) { return WorksOn(order, see(order)); };
	if (current.position.has_value()) {
		return works(OrderAt(first, batch, *current.position));
	}
	return works(first) || std::ranges::any_of(batch, works);
}

/* Whether a commander on `order` may look for a D-gun target. A shot replaces
 * the commands the governor still holds for the unit and those on their way,
 * so it waits until the order's own were seen in the queue. */
inline bool MayDGun(const OwnOrder& order, std::optional<std::size_t> firstQueued, bool dGunQueued, bool held)
{
	if (dGunQueued || held) {
		return false;
	}
	return order.command == Command::WAIT || (order.arrived && firstQueued.has_value());
}

/* How far a commander looks for a D-gun target during one order. */
enum class DGunReach {
	SIGHT,   // it walks up to an enemy it sees
	WEAPON,  // only to one in the weapon's range
	NONE,
};

/* The reach after a shot that took the queue. An enemy the commander cannot
 * get to stays in sight: without a limit, it would leave its work for it again
 * and again until each shot expires. */
inline DGunReach ReachAfterShot(DGunReach reach, bool wentOff)
{
	if (wentOff) {
		return DGunReach::SIGHT;
	}
	return reach == DGunReach::SIGHT ? DGunReach::WEAPON : DGunReach::NONE;
}

/* What the engine tells of a job's target. */
struct JobTarget {
	bool exists = false;
	bool ofTeam = false;
	bool beingBuilt = false;
	bool damaged = false;
	bool resurrectable = false;
};

/* Whether a job is still to be done, as when its target was a candidate
 * (JobTargets): the engine takes orders for targets that need nothing any more. */
inline bool IsJobLeft(Command command, const JobTarget& target)
{
	switch (command) {
		case Command::HELP_BUILD: return target.exists && target.beingBuilt;
		case Command::REPAIR: return target.exists && !target.beingBuilt && target.damaged;
		case Command::RECLAIM_UNIT:
		case Command::GUARD: return target.exists && target.ofTeam;
		case Command::RECLAIM: return target.exists;
		case Command::RESURRECT: return target.exists && target.resurrectable;
		case Command::BUILD:
		case Command::FIGHT:
		case Command::WAIT: return true;  // no target
	}
	return true;
}

/* One D-gun shot fired in the middle of an order, from the command given to
 * its end. */
class DGunShot {
public:
	enum class Step {
		NOTHING,
		WITHDRAW,    // the governor held it until it expired: take it back
		GIVE_AGAIN,  // it is over and cleared the queue
	};

	/* What is seen of the commander at one frame. */
	struct Seen {
		int frame = 0;
		bool held = false;       // the governor holds a command of it
		bool queued = false;     // the shot is in its queue
		bool reloading = false;  // the D-gun went off a moment ago
		std::optional<std::size_t> firstQueued = std::nullopt;  // the first order still in its queue
	};

	void Fired(int frame, std::size_t firstQueued)
	{
		*this = {};
		state = State::ON_ITS_WAY;
		firedFrame = frame;
		firstLeft = firstQueued;
	}

	/* The engine finished a manual fire of the unit, perhaps within the frame
	 * it arrived in. */
	void Finished(int frame)
	{
		if (state == State::ON_ITS_WAY) {
			Cleared(frame);
		}
	}

	bool Active() const { return state != State::NONE; }
	bool OnItsWay() const { return state == State::ON_ITS_WAY; }
	/* The engine took the shot: until the order is given again, an empty queue
	 * says nothing of the order. */
	bool ClearedQueue() const { return state == State::CLEARED_QUEUE; }
	/* Whether the ends of `order` wait for the shot. A wait has no command that
	 * replaces a shot still on its way, so it lasts until the shot is over. */
	bool Suspends(const OwnOrder& order) const
	{
		return ClearedQueue() || (Active() && order.command == Command::WAIT);
	}
	int ClearedFrame() const { return clearedFrame; }
	bool WentOff() const { return wentOff; }
	std::size_t FirstLeft() const { return firstLeft; }

	/* Called at every frame while Active. */
	Step Follow(const Seen& seen)
	{
		wentOff = wentOff || seen.reloading;
		if (seen.queued) {
			if (state == State::ON_ITS_WAY) {
				Cleared(seen.frame);
			}
			return Step::NOTHING;
		}
		if (state == State::CLEARED_QUEUE) {
			state = State::NONE;
			return Step::GIVE_AGAIN;
		}
		firstLeft = seen.firstQueued.value_or(firstLeft);  // the unit works on until the shot arrives
		if (seen.held) {
			return seen.frame - firedFrame < D_GUN_EXPIRES_FRAMES ? Step::NOTHING : Step::WITHDRAW;
		}
		if (letGoFrame < 0) {
			letGoFrame = seen.frame;
		}
		if (seen.frame - letGoFrame >= LOST_FRAMES) {
			state = State::NONE;  // the engine refused it, its target gone: the queue is as it was
		}
		return Step::NOTHING;
	}

private:
	enum class State { NONE, ON_ITS_WAY, CLEARED_QUEUE };

	void Cleared(int frame)
	{
		state = State::CLEARED_QUEUE;
		clearedFrame = frame;
	}

	State state = State::NONE;
	int firedFrame = 0;
	int letGoFrame = -1;
	int clearedFrame = 0;
	bool wentOff = false;
	std::size_t firstLeft = 0;
};

/* A shot that is over is no progress of the order it interrupted, nor is the
 * way the commander, now at (x, z), walked for it: the time without progress
 * goes on from where it stood when the shot took the queue. */
inline void LeaveOutShot(OwnOrder& order, const DGunShot& shot, int frame, float x, float z)
{
	order.progressFrame += frame - shot.ClearedFrame();
	order.lastX = x;
	order.lastZ = z;
}

/* The units an ended order counts towards the player's next reaction delay.
 * An order that ended at once took none of the player's attention: a job that
 * found nothing to do counts only the structures its batch finished. */
inline int AttentionUsed(const OwnOrder& first, const std::vector<OwnOrder>& batch, End end, int finishedSites,
	bool endedAtOnce)
{
	return endedAtOnce ? finishedSites : ReactionUnits(first, batch, end, finishedSites);
}

/* Registers, for the scripts of one AI, the global functions
 *
 *   bool Reason8ModelOrders()
 *       whether the model decides the next order for each idle builder for
 *       the whole game: whenever the AI's folder has the policy and it can
 *       be read; without it BARb decides
 *   IUnitTask@ Reason8GiveOrder(CCircuitUnit@ builder)
 *       consults the model (Model.h) about the idle builder or factory,
 *       masks, holds back the answers it could not carry out lately and
 *       chooses (Choice.h, OrderBook.h); chooses the place or target among
 *       those the game allows (PlacesAndTargets.h), drawing the choice again
 *       without an order that cannot be given; and returns the task that
 *       gives the engine's commands for it and follows it to its end
 *       (OwnOrders.h). The task is of BARb's player-controlled type, so
 *       BARb's managers leave the unit alone until the order ends; then the
 *       unit is idle in its manager again. When no answer reaches the
 *       threshold for the first order, the library can try answers in
 *       rank order before making the unit wait. For a later order this
 *       ends the batch. When the model has no answers for the unit, the
 *       function returns null and BARb decides for it
 *   void Reason8UsualSpot(float x, float z)
 *       a metal spot players of the AI's map and position usually take, in
 *       their order: extractors go there first
 *   void Reason8BarbOrdered(CCircuitUnit@ builder, IUnitTask@ task)
 *       BARb gave a unit the model has no answers for `task`: an order of the
 *       bot for the model's order history all the same, unless the unit keeps
 *       the task it is on
 *   void Reason8SetStart(const string& in position, const string& in role)
 *       the team's start position and its role, for the model's inputs
 *   void Reason8Seat(const string& in position, float x, float z, const string& in role)
 *       a start position of the AI's map and its role: the seats of the team,
 *       for sharing second-tier builders (SharingLive.h)
 *
 * The model is the neural policy (Policy.h, ADR 0006, ADR 0008), read from
 * reason8/policy.r8onnx in the AI's folder when the AI starts: it decides
 * the answer, its target, metal spot or place and facing, and whether another
 * order of the batch follows, from the decision table's inputs and the units,
 * features and metal spots the team has (LiveEntities.h). Without a readable
 * policy the library logs why and leaves every order to BARb. Every line goes
 * to the engine log with the prefix "Reason8 next order: team <id>: ". */
void RegisterNextOrder(asIScriptEngine* engine, circuit::CCircuitAI* circuit);

/* Called on every frame of an AI before it handles it: the economy the model's
 * inputs read is that of the last whole second, as the state export has it. */
void NextOrderUpdate(int skirmishAIId, int frame);

/* Called with every idle event of an AI's own units: the idle build power of
 * the model's inputs. */
void NextOrderUnitIdle(int skirmishAIId, int unitId);

/* Called with every command-finished event of an AI's own units, before the
 * AI handles it, with the event's topic of the command: the command of an
 * order was with its unit. */
void NextOrderCommandFinished(int skirmishAIId, int unitId, int commandTopic);

/* Called with every unit-created event of an AI: what a build order of the
 * bot's started. */
void NextOrderUnitCreated(int skirmishAIId, int unitId, int builderId);

/* Finish the exact structure started at a planned site. A move requested by
 * BARb or a player only interrupts construction if it replaces the queue. */
void NextOrderUnitFinished(int skirmishAIId, int unitId);
/* True for a construction batch, including when a stale failure must be
 * ignored. Only unrelated tasks may use BARb's queue-replacing move. */
bool NextOrderRecoverBuild(int skirmishAIId, int unitId, float x, float y, float z, int deadline);
void NextOrderPlayerCommand(int skirmishAIId, int unitId, int topic);

/* Called with every unit-captured event of an AI, before the AI handles it:
 * the engine is moving one of its units to another team, given away or
 * captured, and the order of the unit ends as given, not destroyed. */
void NextOrderUnitCaptured(int skirmishAIId, int unitId);

/* Called with every unit-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed unit while its death script runs. */
void NextOrderUnitDestroyed(int skirmishAIId, int unitId);

/* Called with every enemy-destroyed event of an AI, before the AI handles it:
 * the engine keeps listing a destroyed enemy while its death script runs. */
void NextOrderEnemyDestroyed(int skirmishAIId, int enemyId);

/* Called when an enemy enters or leaves the AI's ally team's sight: tracks
 * spotted enemy extractors on metal spots even after they leave sight. */
void NextOrderEnemyEnterLOS(int skirmishAIId, int enemyId);
void NextOrderEnemyLeaveLOS(int skirmishAIId, int enemyId);

/* The frames of the team and its allies that the engine's friendly list leaves
 * out (FriendlyFrames.h), for BARb's own list of friendly units; valid until
 * the next call. None while the model does not decide: BARb, and BARbLimited
 * with it, then plays on the list it always had. */
std::span<const int> NextOrderFriendlyFrames(int skirmishAIId);

/* Whether that last list has the unit, for BARb's influence map to leave out. */
bool NextOrderAddedFrame(int skirmishAIId, int unitId);

}  // namespace reason8

#endif  // REASON8_NEXT_ORDER_H
