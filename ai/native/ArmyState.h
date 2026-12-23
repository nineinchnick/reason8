/* Reason8 army state: the threats to the team and the army model's inputs,
 * from what the team sees in the game, as the army table defines them from
 * the re-simulated replays (reason8.analysis.army, reason8.context.army,
 * reason8.context.army_loader, reason8.army.samples). GPL-2.0-or-later.
 *
 *   - ThreatBook: the threats, a run of events of one kind with no gap of a
 *     minute; open from the first event to 30 s after the latest, at most 2
 *     minutes; a decision every 5 s while open.
 *   - HurtLog: the team's units hurt by an enemy (its first hit by each enemy
 *     team, a drop of a mobile unit's health between snapshots, its loss), the
 *     events of the economy, front, away and commander threats.
 *   - OrderLog: every command the team gave its army as the table's steps (one
 *     kind of command in a frame, a repeat to the same lead unit folded in), a
 *     unit's current order and the group the bot could keep.
 *   - EnemyMemory: the enemy the team saw and does not see now, where it last
 *     saw it.
 *   - FillArmyInputs: one decision point's inputs, the entities nearest the
 *     threat, as reason8.army.samples.entity_fields encodes them.
 *
 * Nothing here needs the engine: ArmyAnswers.cpp reads the game, and
 * test_army_state.cpp tests the rest. */

#ifndef REASON8_ARMY_STATE_H
#define REASON8_ARMY_STATE_H

#include "ArmyModel.h"
#include "GeneralInputs.h"
#include "LiveEntities.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8 {

namespace army {

constexpr int SECOND = 30;
/* A threat begins when nothing of its kind happened to the player for this
 * long (reason8.analysis.army.EPISODE_GAP). */
constexpr int EPISODE_GAP = 60 * SECOND;
/* An enemy seen this close to one of the player's structures is near its base. */
constexpr float NEAR_BASE = 1200.f;
/* A unit hurt this close to one of its player's structures is hurt at home (the front). */
constexpr float HOME = 1500.f;
/* Enemy army in sight within this of the player's structures, worth at least this
 * much metal, is massing against the player, looked at every MASSING_STEP. */
constexpr float MASSING_RADIUS = 2500.f;
constexpr float MASSING_METAL = 1500.f;
constexpr int MASSING_STEP = 5 * SECOND;
/* A drop of a mobile unit's health between snapshots counts as damage from this
 * many percent. */
constexpr int HEALTH_DROP = 3;
/* The state export sums damage between teams over this many frames. */
constexpr int DAMAGE_FRAMES = 30;
/* A threat is open from its first event until this long after its last one, at
 * most OPEN_LONGEST after its first; a model decides every DECISION_STEP while it
 * is open (reason8.context.army). */
constexpr int OPEN_AFTER = 30 * SECOND;
constexpr int OPEN_LONGEST = 120 * SECOND;
constexpr int DECISION_STEP = 5 * SECOND;
/* Open threats whose latest events lie this close are one enemy presence, one
 * threat to answer (reason8.context.army.MERGE_RADIUS). */
constexpr float MERGE_RADIUS = 800.f;
/* The enemy army seen within this of a threat is its size; the own army within
 * AROUND_THREAT. */
constexpr float THREAT_REACH = NEAR_BASE;
constexpr float AROUND_THREAT = 1000.f;
/* Own units hurt this recently are among the inputs. */
constexpr int RECENT_HURT = 30 * SECOND;
/* A unit destroyed with no destroyer named, crashed or blown up by its owner, is
 * lost to the enemy when an enemy hurt it this recently
 * (reason8.analysis.army.HIT_BEFORE). */
constexpr int HIT_BEFORE = 30 * SECOND;
/* A mobile enemy unit is remembered this long after it left sight and radar; a
 * structure as long as the game lasts. */
constexpr int REMEMBER_MOBILE = 120 * SECOND;
/* The engine goes on listing a destroyed unit until its death script ends, a
 * frame to a few seconds; an enemy the team saw destroyed is left out of what
 * it sees for at most this long. The window is an approximation, not an
 * engine guarantee: a new unit the engine gives the dead one's id within it
 * stays hidden until the window ends. */
constexpr int DYING_FRAMES = 10 * SECOND;
/* A step joins the group of an earlier step, used at most GROUP_WINDOW before,
 * whose units it shares at least GROUP_OVERLAP of. */
constexpr int GROUP_WINDOW = 60 * SECOND;
constexpr double GROUP_OVERLAP = 0.5;
/* Gestures to the same lead unit with the same command at most this many frames
 * apart are one step. */
constexpr int REPEAT_FRAMES = 6;

/* The kinds of threats (reason8.context.army_loader.THREAT_KINDS). */
enum Kind { SIGHTED, MASSING, ECONOMY, FRONT, AWAY, COMMANDER };
inline const char* const KIND_NAMES[THREAT_KINDS] = {"sighted", "massing", "economy", "front", "away", "commander"};

/* The classes of unit types (reason8.analysis.unit_classes), by their index in
 * the army model's file. */
struct Classes {
	int commander = -1;
	int scout = -1;
	int defence = -1;
	int other = -1;
	std::vector<bool> army;     // scouts, raiders, assault, artillery, anti-air, support, air, naval
	std::vector<bool> economy;  // builders, factories, other structures

	static Classes From(const std::vector<std::string>& names)
	{
		Classes found;
		found.army.assign(names.size(), false);
		found.economy.assign(names.size(), false);
		for (std::size_t index = 0; index < names.size(); ++index) {
			const std::string& name = names[index];
			const int at = static_cast<int>(index);
			if (name == "commander") found.commander = at;
			if (name == "scout") found.scout = at;
			if (name == "defence") found.defence = at;
			if (name == "other") found.other = at;
			found.army[index] = name == "scout" || name == "raider" || name == "assault" || name == "artillery"
				|| name == "antiair" || name == "support" || name == "air" || name == "naval";
			found.economy[index] = name == "builder" || name == "factory" || name == "structure";
		}
		return found;
	}

	bool IsArmy(int unitClass) const
	{
		return unitClass >= 0 && unitClass < static_cast<int>(army.size()) && army[unitClass];
	}
	bool IsEconomy(int unitClass) const
	{
		return unitClass >= 0 && unitClass < static_cast<int>(economy.size()) && economy[unitClass];
	}
};

/* The kind of threat a hurt unit of class `unitClass` makes, its nearest own
 * finished structure `nearest` away; -1 for none (reason8.analysis.army.threat_events). */
inline int HurtKind(const Classes& classes, int unitClass, float nearest)
{
	if (unitClass == classes.commander) {
		return COMMANDER;
	}
	if (classes.IsEconomy(unitClass)) {
		return ECONOMY;
	}
	if (classes.IsArmy(unitClass) || unitClass == classes.defence) {
		return nearest <= HOME ? FRONT : AWAY;
	}
	return -1;
}

/* Whether an enemy of class `unitClass` entering sight or radar near the base
 * makes a sighting: army or a commander, not a scout. */
inline bool SightingClass(const Classes& classes, int unitClass)
{
	return (classes.IsArmy(unitClass) || unitClass == classes.commander) && unitClass != classes.scout;
}

/* A rounded number as NumPy's np.round and the samples' byte keep it. */
inline std::uint8_t Byte(double value)
{
	if (std::isnan(value)) {
		return 0;
	}
	return static_cast<std::uint8_t>(std::clamp<double>(std::nearbyint(value), 0, 255));
}

}  // namespace army

/* One threat: its kind and every event of it so far, in time. */
struct Threat {
	int id = -1;
	int kind = -1;
	std::vector<int> frames;
	std::vector<float> xs, zs;

	int First() const { return frames.front(); }
	int Last() const { return frames.back(); }
	/* How many of its events happened at or before `frame`. */
	int KnownAt(int frame) const
	{
		return static_cast<int>(std::upper_bound(frames.begin(), frames.end(), frame) - frames.begin());
	}
	/* Whether it is open at `frame`, by the events known then. */
	bool OpenAt(int frame) const
	{
		const int known = KnownAt(frame);
		if (known == 0) {
			return false;
		}
		return frame <= std::min(frames[known - 1] + army::OPEN_AFTER, First() + army::OPEN_LONGEST);
	}
	/* Whether the event at `frame`, just added, is now its first: one learned late
	 * that happened before the first known. */
	bool StartsAt(int frame) const { return frames.size() > 1 && frames[0] == frame && frames[1] > frame; }
	/* Whether no event can join it after `frame`: the next of its kind starts another. */
	bool Over(int frame) const { return frame - Last() > army::EPISODE_GAP; }
};

/* The threats to a team, by the events of each kind (reason8.analysis.army
 * .threat_events): an event within EPISODE_GAP of the last of its kind continues
 * that threat, any other starts one. */
class ThreatBook {
public:
	/* Adds an event; the threat it belongs to, and whether it begins one. */
	std::pair<const Threat*, bool> Add(int kind, int frame, float x, float z)
	{
		const auto current = currentOfKind.find(kind);
		if (current != currentOfKind.end()) {
			Threat* threat = Find(current->second);
			if (threat != nullptr && frame - threat->Last() <= army::EPISODE_GAP) {
				// in time; an event known late (a health drop) goes where it happened
				const auto at = std::upper_bound(threat->frames.begin(), threat->frames.end(), frame) - threat->frames.begin();
				threat->frames.insert(threat->frames.begin() + at, frame);
				threat->xs.insert(threat->xs.begin() + at, x);
				threat->zs.insert(threat->zs.begin() + at, z);
				return {threat, false};
			}
		}
		Threat threat;
		threat.id = nextId++;
		threat.kind = kind;
		threat.frames.push_back(frame);
		threat.xs.push_back(x);
		threat.zs.push_back(z);
		threats.push_back(threat);
		currentOfKind[kind] = threat.id;
		return {&threats.back(), true};
	}

	Threat* Find(int id)
	{
		for (Threat& threat : threats) {
			if (threat.id == id) {
				return &threat;
			}
		}
		return nullptr;
	}

	const std::deque<Threat>& All() const { return threats; }

	/* Forgets the threats that are over at `frame` and closed; their ids. */
	std::vector<int> Prune(int frame)
	{
		std::vector<int> gone;
		for (auto threat = threats.begin(); threat != threats.end();) {
			if (threat->Over(frame) && !threat->OpenAt(frame)) {
				gone.push_back(threat->id);
				if (currentOfKind[threat->kind] == threat->id) {
					currentOfKind.erase(threat->kind);
				}
				threat = threats.erase(threat);
			} else {
				++threat;
			}
		}
		return gone;
	}

private:
	std::deque<Threat> threats;
	std::map<int, int> currentOfKind;
	int nextId = 0;
};

/* The weapon the engine names for a unit a builder reclaimed
 * (CSolidObject::DAMAGE_RECLAIMED, negated). */
constexpr int RECLAIMED_WEAPON = -12;

/* How a unit of the team was damaged or destroyed, as the engine tells an AI: it
 * names the attacker only when the team has it in sight or on radar. */
struct Harm {
	bool attackerNamed = false;
	bool attackerAlly = false;  // the team's own or an ally's, when named
	int weaponDefId = -1;       // below zero: no weapon (a crash, a reclaim, water)
	bool explosion = false;     // a unit's death or self-destruct explosion
};

/* Whether damage is an enemy's hit as the state export writes hits. The export
 * names every attacker, in the team's sight or not. An explosion's attacker is
 * the exploding unit, which the game no longer names once it is gone: the
 * export wrote no destroyer for any unit a chain of a team's own exploding
 * buildings destroyed. So an unnamed weapon is an enemy's out of sight unless
 * it is a death or self-destruct explosion. (The export puts such damage to a
 * unit's last enemy attacker, whose team has hit the unit already, so no hit is
 * added, though the team's damage sums grow.) */
inline bool EnemyHit(const Harm& harm)
{
	if (harm.attackerNamed) {
		return !harm.attackerAlly;
	}
	return harm.weaponDefId >= 0 && !harm.explosion;
}

/* Whether a destroyed unit of the team was lost to the enemy as the army table
 * counts it (reason8.analysis.army.hurt_events and lost_to_the_enemy): never
 * when reclaimed; when its destroyer is named, by whose it is; when an unnamed
 * weapon is an enemy's (EnemyHit); otherwise when an enemy hurt it within
 * HIT_BEFORE (`hurtBefore`). */
inline bool LostToTheEnemy(const Harm& harm, bool hurtBefore)
{
	if (harm.weaponDefId == RECLAIMED_WEAPON) {
		return false;
	}
	if (harm.attackerNamed) {
		return !harm.attackerAlly;
	}
	return EnemyHit(harm) || hurtBefore;
}

/* A unit of the team hurt by an enemy (reason8.analysis.army.hurt_events). */
struct HurtEvent {
	enum How { HIT, DAMAGED, LOST };
	int frame = 0;
	int unitId = -1;
	float x = 0.f;
	float z = 0.f;
	int unitClass = -1;
	bool moves = false;
	How how = HIT;
};

/* The team's units hurt by an enemy: a unit's first hit by each enemy team, a
 * drop of a mobile unit's health between snapshots while an enemy damaged the
 * team, and its loss; the last RECENT_HURT of them kept for the inputs. */
class HurtLog {
public:
	/* A unit of the team was hit by `attackerTeam` (-1 when the team cannot tell
	 * whose weapon it was): whether it is its first hit by that team. */
	bool FirstHit(int unitId, int attackerTeam) { return hitBy[unitId].insert(attackerTeam).second; }

	/* An enemy damaged the team at `frame`: the state export writes it with the
	 * sums of the DAMAGE_FRAMES ending at the next whole one. */
	void TeamDamaged(int frame)
	{
		const int written = (frame + army::DAMAGE_FRAMES - 1) / army::DAMAGE_FRAMES * army::DAMAGE_FRAMES;
		if (damageWritten.empty() || damageWritten.back() < written) {
			damageWritten.push_back(written);
		}
	}

	/* A snapshot at `frame` of the team's finished mobile units' health in
	 * percent: the units whose health dropped HEALTH_DROP or more since the
	 * snapshot before, with the frame of the first damage of the team by an enemy
	 * written after that snapshot (none: no event). */
	std::vector<std::pair<int, int>> Snapshot(int frame, const std::vector<std::pair<int, int>>& health)
	{
		std::vector<std::pair<int, int>> dropped;
		std::unordered_map<int, Health> now;
		for (const auto& [unitId, percent] : health) {
			const auto before = lastHealth.find(unitId);
			if (before != lastHealth.end() && before->second.percent - percent >= army::HEALTH_DROP) {
				const auto first = std::upper_bound(damageWritten.begin(), damageWritten.end(), before->second.frame);
				if (first != damageWritten.end() && *first <= frame) {
					dropped.emplace_back(unitId, *first);
				}
			}
			now[unitId] = {frame, percent};
		}
		lastHealth = std::move(now);
		while (!damageWritten.empty() && damageWritten.front() < frame - army::OPEN_LONGEST) {
			damageWritten.pop_front();
		}
		return dropped;
	}

	void Add(const HurtEvent& event)
	{
		if (event.how != HurtEvent::LOST) {
			int& last = lastHurt[event.unitId];
			last = std::max(last, event.frame);
		}
		const auto at = std::upper_bound(recent.begin(), recent.end(), event.frame,
			[](int frame, const HurtEvent& other) { return frame < other.frame; });
		recent.insert(at, event);
		// as Recent does: a bot that follows threats without answering them never asks
		while (recent.front().frame <= recent.back().frame - army::RECENT_HURT - army::OPEN_LONGEST) {
			recent.pop_front();
		}
	}

	/* A unit is gone: its hits start again under a new life of its id. */
	void Forget(int unitId)
	{
		hitBy.erase(unitId);
		lastHealth.erase(unitId);
		lastHurt.erase(unitId);
	}

	/* Whether an enemy hurt the unit within HIT_BEFORE before `frame`, as
	 * reason8.analysis.army.lost_to_the_enemy asks of a loss with no destroyer. */
	bool HurtWithin(int unitId, int frame) const
	{
		const auto last = lastHurt.find(unitId);
		return last != lastHurt.end() && frame - last->second <= army::HIT_BEFORE;
	}

	/* The events of the last RECENT_HURT up to `frame`, as ArmyGame.at keeps them. */
	std::vector<HurtEvent> Recent(int frame)
	{
		while (!recent.empty() && recent.front().frame <= frame - army::RECENT_HURT - army::OPEN_LONGEST) {
			recent.pop_front();
		}
		std::vector<HurtEvent> found;
		for (const HurtEvent& event : recent) {
			if (event.frame > frame - army::RECENT_HURT && event.frame <= frame) {
				found.push_back(event);
			}
		}
		return found;
	}

private:
	struct Health {
		int frame = 0;
		int percent = 0;
	};
	std::unordered_map<int, std::set<int>> hitBy;
	std::unordered_map<int, Health> lastHealth;
	std::unordered_map<int, int> lastHurt;  // the frame of a unit's last hit or damage by an enemy
	std::deque<int> damageWritten;
	std::deque<HurtEvent> recent;
};

/* A unit's current order: the last step that went to it. */
struct CurrentOrder {
	int order = -1;  // an index of ORDER_COMMANDS, OTHER_ORDER, -1 for none
	float x = std::numeric_limits<float>::quiet_NaN();  // NaN without a place
	float z = std::numeric_limits<float>::quiet_NaN();
	int frame = -1;
	int group = -1;
};

/* One command the team gave, as the replay records it. */
struct GivenCommand {
	int unitId = -1;
	int command = -1;   // the engine's command id
	bool shift = false;
	int order = army::OTHER_ORDER;  // what it is among ORDER_COMMANDS
	bool hasPlace = false;           // its point: its place or its target's place
	float x = 0.f;
	float z = 0.f;
	bool placed = false;             // the point is the command's own place, averaged over a gesture
};

/* The team's commands to its army as the army table's steps
 * (reason8.context.army.gesture_table, army_steps, with_groups): the commands of
 * one command and shift in a frame are a gesture; a gesture to at least one army
 * unit is a step unless it repeats the step before (the same command to the
 * same lead unit, the lowest id, within REPEAT_FRAMES of it). Each army unit's
 * current order is the last step that went to it; a step joins the group used
 * within GROUP_WINDOW whose units it shares most, by at least GROUP_OVERLAP. */
class OrderLog {
public:
	/* A command sent at `frame` to `unitId`, an army unit of the team or not. */
	void Command(int frame, const GivenCommand& command, bool isArmy)
	{
		if (frame != pendingFrame) {
			Flush();
			pendingFrame = frame;
		}
		// gestures in the order of their first command, as the table takes them by `seq`
		const std::pair<int, bool> key{command.command, command.shift};
		auto slot = pendingIndex.find(key);
		if (slot == pendingIndex.end()) {
			slot = pendingIndex.emplace(key, pending.size()).first;
			pending.emplace_back(key, Gesture());
		}
		Gesture& gesture = pending[slot->second].second;
		if (gesture.units.empty()) {
			gesture.order = command.order;
		}
		gesture.units.insert(command.unitId);  // a unit twice in a gesture counts once
		if (isArmy) {
			gesture.armyUnits.insert(command.unitId);
		}
		if (command.hasPlace) {
			if (command.placed) {
				gesture.placeX += command.x;
				gesture.placeZ += command.z;
				++gesture.places;
			} else if (!gesture.hasTarget) {
				gesture.hasTarget = true;  // the first command's target, as the table's first params
				gesture.targetX = command.x;
				gesture.targetZ = command.z;
			}
		}
	}

	/* Turns the gestures of frames before `frame` into steps: call before reading
	 * the orders at a frame before it. */
	void FlushBefore(int frame)
	{
		if (pendingFrame >= 0 && pendingFrame < frame) {
			Flush();
		}
	}

	/* Turns the gestures of the last frame into steps. */
	void Flush()
	{
		for (auto& [key, gesture] : pending) {
			if (gesture.armyUnits.empty()) {
				continue;
			}
			const int lead = *gesture.units.begin();
			const bool repeat = lastStep.frame >= 0 && lastStep.command == key.first && lastStep.lead == lead
				&& pendingFrame - lastGestureFrame <= army::REPEAT_FRAMES;
			lastGestureFrame = pendingFrame;
			if (repeat) {
				continue;  // a held button: the step it repeats stays the units' order
			}
			lastStep.frame = pendingFrame;
			lastStep.command = key.first;
			lastStep.lead = lead;
			CurrentOrder order;
			order.order = gesture.order;
			order.frame = pendingFrame;
			if (gesture.places > 0) {
				order.x = static_cast<float>(gesture.placeX / gesture.places);
				order.z = static_cast<float>(gesture.placeZ / gesture.places);
			} else if (gesture.hasTarget) {
				order.x = gesture.targetX;
				order.z = gesture.targetZ;
			}
			order.group = JoinGroup(gesture.armyUnits, pendingFrame);
			for (int unitId : gesture.armyUnits) {
				current[unitId] = order;
			}
			++steps;
		}
		pending.clear();
		pendingIndex.clear();
	}

	/* A unit's current order at `frame` (none when its last step is later). */
	CurrentOrder Of(int unitId, int frame) const
	{
		const auto found = current.find(unitId);
		if (found == current.end() || found->second.frame > frame) {
			return CurrentOrder();
		}
		return found->second;
	}

	void Forget(int unitId) { current.erase(unitId); }
	long Steps() const { return steps; }

private:
	struct Gesture {
		int order = army::OTHER_ORDER;
		std::set<int> units;      // every unit of the team it went to
		std::set<int> armyUnits;  // the army units among them
		double placeX = 0.0, placeZ = 0.0;
		int places = 0;
		bool hasTarget = false;
		float targetX = 0.f, targetZ = 0.f;
	};
	struct Group {
		int id = -1;
		std::set<int> units;
		int frame = 0;
	};

	int JoinGroup(const std::set<int>& units, int frame)
	{
		while (!groups.empty() && frame - groups.front().frame > army::GROUP_WINDOW) {
			groups.pop_front();  // used too long ago to be joined: never again
		}
		std::size_t best = groups.size();
		double bestOverlap = 0.0;
		for (std::size_t index = 0; index < groups.size(); ++index) {
			const Group& group = groups[index];
			if (frame - group.frame > army::GROUP_WINDOW) {
				continue;
			}
			std::size_t shared = 0;
			for (int unit : units) {
				shared += group.units.contains(unit);
			}
			const double overlap = static_cast<double>(shared) / static_cast<double>(units.size() + group.units.size() - shared);
			if (overlap > bestOverlap) {
				best = index;
				bestOverlap = overlap;
			}
		}
		if (best < groups.size() && bestOverlap >= army::GROUP_OVERLAP) {
			Group joined = groups[best];
			joined.units = units;
			joined.frame = frame;
			groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(best));
			groups.push_back(joined);  // kept in the order of their last use
			return joined.id;
		}
		groups.push_back({nextGroup++, units, frame});
		return groups.back().id;
	}

	int pendingFrame = -1;
	std::vector<std::pair<std::pair<int, bool>, Gesture>> pending;
	std::map<std::pair<int, bool>, std::size_t> pendingIndex;
	struct {
		int frame = -1;
		int command = -1;
		int lead = -1;
	} lastStep;
	int lastGestureFrame = -1;
	std::unordered_map<int, CurrentOrder> current;
	std::deque<Group> groups;
	int nextGroup = 0;
	long steps = 0;
};

/* The enemy the team saw and does not see now, at the last place it saw it
 * (reason8.context.army_loader.ArmyGame.remembered): structures always (for a
 * model of state format 8, until the team sees their place without them:
 * ForgetGone), mobile units for REMEMBER_MOBILE. The type is the one the
 * engine gave while the team last had the unit in sight or on radar: the
 * engine gives it in sight, and on radar while contact is unbroken since a
 * sighting. A mobile unit found again on radar after it left both is a blip of
 * no type, as the engine shows it. A structure keeps the type it was once seen
 * with, as a player sees its ghost, which the engine does not show an AI. One
 * the team saw destroyed is not remembered (Destroyed). */
class EnemyMemory {
public:
	struct Remembered {
		int unitId = -1;
		int defId = -1;  // -1 unless the engine gave it (Seen)
		float x = 0.f;
		float z = 0.f;
		int until = 0;   // the frame it left sight and radar
		bool moves = true;
		bool underWater = false;  // when last in sight (SeenUnderWater)
		int from = 0;    // the frame its last unbroken stretch of sight or radar began
	};

	/* An enemy in sight or on radar at `frame`, at (x, z); `defId` the type the
	 * engine gives it then (Unit_getDef), -1 for none. */
	void Seen(int unitId, int frame, float x, float z, int defId, bool moves)
	{
		if (Dying(unitId, frame)) {
			return;  // the engine still lists a destroyed unit for a frame or more
		}
		Entry& entry = entries[unitId];
		if (!entry.visible) {
			entry.from = frame;
		}
		entry.visible = true;
		entry.x = x;
		entry.z = z;
		entry.frame = frame;
		if (defId >= 0) {
			entry.defId = defId;
			entry.moves = moves;
			if (moves) {
				ghosts.erase(unitId);
			} else {
				ghosts[unitId].defId = defId;
			}
			return;
		}
		const auto ghost = ghosts.find(unitId);
		if (ghost == ghosts.end()) {
			entry.defId = -1;
			entry.moves = true;
			return;
		}
		entry.defId = ghost->second.defId;
		entry.moves = false;
		entry.underWater = ghost->second.underWater;
	}

	/* Whether `unitId`, in sight as Seen was told, is under water: the engine
	 * shows such a unit only where sonar covers it too, so where it stood is not
	 * seen by sight alone (ForgetGone). Kept with a structure's ghost, and set
	 * anew at every sighting, since the engine gives the id of a unit that died
	 * unseen to another. */
	void SeenUnderWater(int unitId, bool underWater)
	{
		const auto entry = entries.find(unitId);
		if (entry != entries.end()) {
			entry->second.underWater = underWater;
		}
		const auto ghost = ghosts.find(unitId);
		if (ghost != ghosts.end()) {
			ghost->second.underWater = underWater;
		}
	}

	/* The enemies in sight or radar at `frame` are `present`: the others it saw
	 * are remembered from then on; a remembered one seen again is visible again. */
	template <typename Set>
	void Present(const Set& present, int frame)
	{
		for (auto& [unitId, entry] : entries) {
			if (entry.visible && !present.contains(unitId)) {
				entry.visible = false;
				entry.until = frame;
			}
		}
		// a unit that died in sight may drop out of sight and radar and come back while its
		// death script runs: its record ends with its window only, as the general's does
		// (EnemySightings::Admitted)
		std::erase_if(dying, [frame](const auto& entry) { return frame - entry.second > army::DYING_FRAMES; });
	}

	/* The team saw the enemy destroyed, which the engine tells it of one in its
	 * sight or on its radar: it is gone and not remembered, as the table has no
	 * unit whose sight ended with its life. Also one the memory holds as no
	 * longer seen, should the engine have stopped listing it before its end.
	 * The engine goes on listing a destroyed unit
	 * until it is deleted, a frame or more later: for DYING_FRAMES, Seen leaves
	 * it out. */
	void Destroyed(int unitId, int frame)
	{
		entries.erase(unitId);
		ghosts.erase(unitId);
		dying[unitId] = frame;
	}

	/* Forgets a unit that is no enemy: one the team now sees is Gaia's, or one
	 * that became its own or an ally's. */
	void Forget(int unitId)
	{
		entries.erase(unitId);
		ghosts.erase(unitId);
	}

	/* Whether the team saw the unit destroyed and the engine may still list it
	 * at `frame`: not after DYING_FRAMES, when a unit under the id is taken
	 * for another. */
	bool Dying(int unitId, int frame) const
	{
		const auto found = dying.find(unitId);
		return found != dying.end() && frame - found->second <= army::DYING_FRAMES;
	}

	/* Forgets the remembered structures out of sight since `before` or earlier
	 * whose place `inSight(x, z)` (or `inSight(x, z, defId, underWater)`, for a
	 * rule that needs the ground the structure stands on) says the team sees,
	 * handing them to `forgotten` by unit id when given, as the table forgets a
	 * structure destroyed out of sight at the first coverage grid of state
	 * format 8 after its death that has its square in sight. The team cannot
	 * know of that death and takes the structure for gone, since it is not
	 * where the team looks; that also forgets one that still stands unseen
	 * there, cloaked. */
	template <typename InSight>
	void ForgetGone(int before, InSight inSight, std::vector<Remembered>* forgotten = nullptr)
	{
		for (auto entry = entries.begin(); entry != entries.end();) {
			const Entry& seen = entry->second;
			if (seen.visible || seen.moves || seen.until > before) {
				entry = std::next(entry);
				continue;
			}
			bool gone = false;
			if constexpr (std::is_invocable_v<InSight, float, float, int, bool>) {
				gone = inSight(seen.x, seen.z, seen.defId, seen.underWater);
			} else {
				gone = inSight(seen.x, seen.z);
			}
			if (!gone) {
				entry = std::next(entry);
				continue;
			}
			if (forgotten != nullptr) {
				forgotten->push_back({entry->first, seen.defId, seen.x, seen.z, seen.until, seen.moves, seen.underWater, seen.from});
			}
			entry = entries.erase(entry);
		}
		if (forgotten != nullptr) {
			std::ranges::sort(*forgotten, {}, &Remembered::unitId);
		}
	}

	/* Where the team last saw `unitId` and its type (-1 unless the engine gave it),
	 * into `seen`; false for a unit it never saw. */
	bool Find(int unitId, Remembered& seen) const
	{
		const auto found = entries.find(unitId);
		if (found == entries.end()) {
			return false;
		}
		seen = {unitId, found->second.defId, found->second.x, found->second.z, found->second.until, found->second.moves, found->second.underWater, found->second.from};
		return true;
	}

	/* The enemies remembered at `frame`, by unit id: the same memory gives the
	 * same list whatever order its units came in. */
	std::vector<Remembered> At(int frame)
	{
		std::vector<Remembered> found;
		for (auto entry = entries.begin(); entry != entries.end();) {
			const Entry& seen = entry->second;
			if (!seen.visible && seen.moves && frame - seen.until > army::REMEMBER_MOBILE) {
				entry = entries.erase(entry);
				continue;
			}
			if (!seen.visible && seen.until <= frame) {
				found.push_back({entry->first, seen.defId, seen.x, seen.z, seen.until, seen.moves, seen.underWater, seen.from});
			}
			++entry;
		}
		std::ranges::sort(found, {}, &Remembered::unitId);
		return found;
	}

	std::size_t Size() const { return entries.size(); }

private:
	struct Entry {
		bool visible = false;
		int defId = -1;
		bool moves = true;  // unknown types move, as radar blips are taken to
		float x = 0.f;
		float z = 0.f;
		int frame = 0;
		int from = 0;
		int until = 0;
		bool underWater = false;  // SeenUnderWater
	};
	struct Ghost {
		int defId = -1;
		bool underWater = false;
	};
	std::unordered_map<int, Entry> entries;
	// the type of each enemy structure once in sight, its ghost, kept when its place is
	// forgotten, until the team sees it destroyed or it stops being an enemy. The table
	// keeps a type for one life of a unit, and a life ends at a change of owner too, of
	// which the engine tells the team nothing between two enemies. So the type passes
	// on wrongly in two cases the library cannot tell: a structure that dies unseen and
	// whose id the engine gives a new enemy unit, and a structure one enemy gives
	// another out of sight
	std::unordered_map<int, Ghost> ghosts;
	std::unordered_map<int, int> dying;  // seen destroyed, and perhaps still listed by the engine: the frame
};

/* Forgets the structures the team finds gone at `coverage`'s last sample, as the
 * tables do (structures_seen_gone): out of sight before the sample, in a square in
 * sight at it. The tables know the structure died; the team knows only that it
 * does not see the structure where it stood, so the ground it stood on must be in
 * sight too (`groundInSight(x, z, defId, underWater)`, the engine's sight map at
 * that sample, and its sonar map for a structure under water).
 * A square's middle in sight does not show the whole square, and the engine gives
 * an AI an enemy's middle where the export records its base, so the ground is
 * the structure's whole footprint around the place the team knows. This only
 * comes near what the team can know: a destroyed structure by the edge of a
 * square or of what the team sees can be forgotten later than the tables forget
 * it, and a standing one is forgotten when the team does not see it on ground in
 * sight, cloaked, stealthy to sonar or jammed under water. */
template <typename GroundInSight>
void ForgetGoneInSight(EnemyMemory& memory, const general::Coverage& coverage, GroundInSight groundInSight,
	std::vector<EnemyMemory::Remembered>* forgotten = nullptr)
{
	memory.ForgetGone(
		coverage.SampleFrame() - 1,
		[&coverage, &groundInSight](float x, float z, int defId, bool underWater) {
			return coverage.InSight(x, z) && groundInSight(x, z, defId, underWater);
		},
		forgotten);
}

/* The entities of a decision point as the army table's view has them
 * (reason8.context.army_loader.ArmyView), before they are encoded. */
struct ArmyEntities {
	struct ArmyUnit {
		int id = -1;
		int type = -1;
		float x = 0.f;
		float z = 0.f;
		int health = army::HEALTH_UNKNOWN;
		CurrentOrder order;
	};
	struct Enemy {
		int id = -1;
		int type = -1;
		float x = 0.f;
		float z = 0.f;
		int health = army::HEALTH_UNKNOWN;
		bool inSight = false;
		bool moves = true;
	};
	struct Hurt {
		int id = -1;
		int unitClass = -1;
		float x = 0.f;
		float z = 0.f;
		int ageFrames = 0;
		bool lost = false;
		bool moves = false;
	};
	struct Remembered {
		int id = -1;
		int type = -1;
		float x = 0.f;
		float z = 0.f;
		int ageFrames = 0;
		bool moves = true;
	};
	struct Ally {
		int id = -1;
		int type = -1;
		float x = 0.f;
		float z = 0.f;
		int health = army::HEALTH_UNKNOWN;
	};
	std::vector<ArmyUnit> army;
	std::vector<Enemy> enemies;
	std::vector<Hurt> hurt;
	std::vector<Remembered> remembered;
	std::vector<Ally> allies;
};

/* Which entity each slot of a decision's inputs holds: the own army units the
 * units head chooses among, and every group's ids for the log. */
struct ArmySlots {
	float centreX = 0.f;  // the threat's latest event, every offset's origin
	float centreZ = 0.f;
	std::array<std::vector<int>, army::GROUPS> ids;
};

/* The kept groups of the units in their slots, numbered in the order they first
 * come; -1 for none or beyond MAX_KEPT_GROUPS (reason8.army.samples.kept_groups). */
inline std::vector<int> KeptGroups(const std::vector<int>& groups)
{
	std::vector<int> found(groups.size(), -1);
	std::map<int, int> numbers;
	for (std::size_t index = 0; index < groups.size(); ++index) {
		const int group = groups[index];
		if (group < 0) {
			continue;
		}
		auto known = numbers.find(group);
		if (known == numbers.end()) {
			if (static_cast<int>(numbers.size()) >= army::MAX_KEPT_GROUPS) {
				continue;
			}
			known = numbers.emplace(group, static_cast<int>(numbers.size())).first;
		}
		found[index] = known->second;
	}
	return found;
}

/* The offset of `value` from `centre` as the samples keep it (_clip16 of a
 * float32 difference). */
inline std::int16_t OffsetFrom(float value, float centre)
{
	return network::Offset(static_cast<double>(value - centre));
}

/* The indices of the `limit` entities nearest to any of `places`, nearest first
 * (reason8.army.samples._nearest_any); to (x, z) when `places` is empty. */
template <typename Entity>
std::vector<int> NearestAny(
	const std::vector<Entity>& entities, float x, float z, const std::vector<std::pair<float, float>>& places, int limit)
{
	if (places.empty()) {
		return Nearest(entities, x, z, limit);
	}
	std::vector<double> squared(entities.size(), std::numeric_limits<double>::infinity());
	for (std::size_t index = 0; index < entities.size(); ++index) {
		for (const auto& [placeX, placeZ] : places) {
			const double dx = static_cast<double>(entities[index].x) - placeX;
			const double dz = static_cast<double>(entities[index].z) - placeZ;
			squared[index] = std::min(squared[index], dx * dx + dz * dz);
		}
	}
	std::vector<int> order(entities.size());
	std::iota(order.begin(), order.end(), 0);
	std::ranges::stable_sort(order, [&](int a, int b) { return squared[a] < squared[b]; });
	if (static_cast<int>(order.size()) > limit) {
		order.resize(limit);
	}
	return order;
}

/* The groups of places joined by links of at most MERGE_RADIUS (single
 * linkage), numbered from 0 in the order of their first member
 * (reason8.context.army.merge_places). */
inline std::vector<int> MergePlaces(const std::vector<std::pair<float, float>>& places)
{
	const int count = static_cast<int>(places.size());
	std::vector<int> group(count);
	std::iota(group.begin(), group.end(), 0);
	for (int first = 0; first < count; ++first) {
		for (int second = first + 1; second < count; ++second) {
			const double distance = std::hypot(static_cast<double>(places[first].first) - places[second].first,
				static_cast<double>(places[first].second) - places[second].second);
			if (distance <= army::MERGE_RADIUS) {
				const int keep = std::min(group[first], group[second]);
				const int old = std::max(group[first], group[second]);
				for (int& value : group) {
					if (value == old) {
						value = keep;
					}
				}
			}
		}
	}
	std::map<int, int> numbers;
	std::vector<int> found(count);
	for (int index = 0; index < count; ++index) {
		found[index] = numbers.emplace(group[index], static_cast<int>(numbers.size())).first->second;
	}
	return found;
}

/* The entities of a decision point into `inputs` and `slots`, placed relative to
 * (centreX, centreZ): in each group up to its limit, the nearest to it, or for a
 * moment to any of the open threats' `places`, at the state frame `stateFrame`
 * (reason8.army.samples.entity_fields). */
inline void FillArmyEntities(ArmyInputs& inputs, ArmySlots& slots, float centreX, float centreZ, const ArmyEntities& entities,
	int stateFrame, const std::vector<std::pair<float, float>>& places = {})
{
	slots.centreX = centreX;
	slots.centreZ = centreZ;
	for (auto& ids : slots.ids) {
		ids.clear();
	}
	const std::vector<int> army = NearestAny(entities.army, centreX, centreZ, places, army::MAX_ARMY);
	inputs.counts[army::GROUP_ARMY] = static_cast<int>(army.size());
	std::vector<int> groups;
	for (int slot = 0; slot < static_cast<int>(army.size()); ++slot) {
		const ArmyEntities::ArmyUnit& unit = entities.army[army[slot]];
		slots.ids[army::GROUP_ARMY].push_back(unit.id);
		inputs.armyType[slot] = static_cast<std::int16_t>(unit.type);
		inputs.armyDx[slot] = OffsetFrom(unit.x, centreX);
		inputs.armyDz[slot] = OffsetFrom(unit.z, centreZ);
		inputs.armyHealth[slot] = static_cast<std::uint8_t>(std::clamp(unit.health, 0, army::HEALTH_UNKNOWN));
		const CurrentOrder& order = unit.order;
		inputs.armyOrder[slot] = static_cast<std::int8_t>(order.order);
		const bool hasPlace = order.order >= 0 && std::isfinite(order.x);
		inputs.armyOrderDx[slot] = hasPlace ? OffsetFrom(order.x, centreX) : 0;
		inputs.armyOrderDz[slot] = hasPlace ? OffsetFrom(order.z, centreZ) : 0;
		inputs.armyOrderAge[slot] = order.frame >= 0 && order.order >= 0
			? army::Byte(static_cast<double>(stateFrame - order.frame) / army::SECOND)
			: 255;
		groups.push_back(order.order >= 0 ? order.group : -1);
	}
	const std::vector<int> kept = KeptGroups(groups);
	for (std::size_t slot = 0; slot < kept.size(); ++slot) {
		inputs.armyGroup[slot] = static_cast<std::int8_t>(kept[slot]);
	}

	const std::vector<int> enemies = NearestAny(entities.enemies, centreX, centreZ, places, army::MAX_ENEMIES);
	inputs.counts[army::GROUP_ENEMIES] = static_cast<int>(enemies.size());
	for (int slot = 0; slot < static_cast<int>(enemies.size()); ++slot) {
		const ArmyEntities::Enemy& enemy = entities.enemies[enemies[slot]];
		slots.ids[army::GROUP_ENEMIES].push_back(enemy.id);
		inputs.enemiesType[slot] = static_cast<std::int16_t>(enemy.type);
		inputs.enemiesDx[slot] = OffsetFrom(enemy.x, centreX);
		inputs.enemiesDz[slot] = OffsetFrom(enemy.z, centreZ);
		inputs.enemiesHealth[slot] = static_cast<std::uint8_t>(std::clamp(enemy.health, 0, army::HEALTH_UNKNOWN));
		inputs.enemiesFlags[slot] = static_cast<std::uint8_t>((enemy.inSight ? army::IN_SIGHT : 0) | (enemy.moves ? army::MOVES : 0));
	}

	const std::vector<int> hurt = NearestAny(entities.hurt, centreX, centreZ, places, army::MAX_HURT);
	inputs.counts[army::GROUP_HURT] = static_cast<int>(hurt.size());
	for (int slot = 0; slot < static_cast<int>(hurt.size()); ++slot) {
		const ArmyEntities::Hurt& event = entities.hurt[hurt[slot]];
		slots.ids[army::GROUP_HURT].push_back(event.id);
		inputs.hurtClass[slot] = static_cast<std::int8_t>(event.unitClass);
		inputs.hurtDx[slot] = OffsetFrom(event.x, centreX);
		inputs.hurtDz[slot] = OffsetFrom(event.z, centreZ);
		inputs.hurtAge[slot] = army::Byte(static_cast<double>(event.ageFrames) / army::SECOND);
		inputs.hurtFlags[slot] = static_cast<std::uint8_t>((event.lost ? army::LOST : 0) | (event.moves ? army::MOVES : 0));
	}

	const std::vector<int> remembered = NearestAny(entities.remembered, centreX, centreZ, places, army::MAX_REMEMBERED);
	inputs.counts[army::GROUP_REMEMBERED] = static_cast<int>(remembered.size());
	for (int slot = 0; slot < static_cast<int>(remembered.size()); ++slot) {
		const ArmyEntities::Remembered& enemy = entities.remembered[remembered[slot]];
		slots.ids[army::GROUP_REMEMBERED].push_back(enemy.id);
		inputs.rememberedType[slot] = static_cast<std::int16_t>(enemy.type);
		inputs.rememberedDx[slot] = OffsetFrom(enemy.x, centreX);
		inputs.rememberedDz[slot] = OffsetFrom(enemy.z, centreZ);
		inputs.rememberedAge[slot] = army::Byte(static_cast<double>(enemy.ageFrames) / (army::SECOND * army::REMEMBERED_AGE_UNIT));
		inputs.rememberedFlags[slot] = static_cast<std::uint8_t>(enemy.moves ? army::MOVES : 0);
	}

	const std::vector<int> allies = NearestAny(entities.allies, centreX, centreZ, places, army::MAX_ALLIES);
	inputs.counts[army::GROUP_ALLIES] = static_cast<int>(allies.size());
	for (int slot = 0; slot < static_cast<int>(allies.size()); ++slot) {
		const ArmyEntities::Ally& ally = entities.allies[allies[slot]];
		slots.ids[army::GROUP_ALLIES].push_back(ally.id);
		inputs.alliesType[slot] = static_cast<std::int16_t>(ally.type);
		inputs.alliesDx[slot] = OffsetFrom(ally.x, centreX);
		inputs.alliesDz[slot] = OffsetFrom(ally.z, centreZ);
		inputs.alliesHealth[slot] = static_cast<std::uint8_t>(std::clamp(ally.health, 0, army::HEALTH_UNKNOWN));
	}
}

/* The enemy and own army near a threat, before they are encoded
 * (reason8.context.army.threat_size). */
struct ThreatSize {
	float enemyMetal = 0.f;
	int enemyUnits = 0;
	int enemyRadar = 0;
	int ownArmyUnits = 0;
	float ownArmyMetal = 0.f;
};

/* The bot's reaction delays to threats (army_reactions.json): quantiles of the
 * seconds to a player's first answer, by kind and skill band. */
class ThreatReactions {
public:
	/* Reads the file's text; false with `error` set when it is not one. */
	bool Read(const std::string& text, double skill, std::string& error)
	{
		Json::Value document;
		Json::CharReaderBuilder builder;
		std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
		std::string errors;
		if (!reader->parse(text.data(), text.data() + text.size(), &document, &errors)) {
			error = "cannot read the reaction delays: " + errors;
			return false;
		}
		try {
			const Json::Value& reactions = document["reactions"];
			for (int kind = 0; kind < army::THREAT_KINDS; ++kind) {
				const Json::Value& bands = reactions[army::KIND_NAMES[kind]];
				for (const std::string& name : bands.getMemberNames()) {
					const Json::Value& band = bands[name];
					const double low = band["low"].isNull() ? -std::numeric_limits<double>::infinity() : band["low"].asDouble();
					const double high = band["high"].isNull() ? std::numeric_limits<double>::infinity() : band["high"].asDouble();
					if (!(skill >= low && skill < high) && !(std::isnan(skill) && name == "30-40")) {
						continue;
					}
					quantiles[kind].clear();
					for (const Json::Value& value : band["quantiles"]) {
						quantiles[kind].push_back(value.asDouble());
					}
					bandName = name;
				}
			}
		} catch (const std::exception& exception) {
			error = std::string("malformed reaction delays: ") + exception.what();
			return false;
		}
		return true;
	}

	/* A delay in frames for a threat of `kind`, the quantile `draw` in [0, 1) picks. */
	int Draw(int kind, double draw) const
	{
		if (kind < 0 || kind >= army::THREAT_KINDS || quantiles[kind].empty()) {
			return 0;
		}
		const auto& values = quantiles[kind];
		const std::size_t index = std::min(values.size() - 1, static_cast<std::size_t>(draw * values.size()));
		return static_cast<int>(std::lround(values[index] * army::SECOND));
	}

	const std::string& Band() const { return bandName; }

private:
	std::array<std::vector<double>, army::THREAT_KINDS> quantiles;
	std::string bandName;
};

}  // namespace reason8

#endif  // REASON8_ARMY_STATE_H
