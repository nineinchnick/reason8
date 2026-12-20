/* The stretches a team's builders stand idle, as the policy's samples have
 * them (reason8/policy/sql/idle_builders.sql): from an idle event, from a
 * builder's whole queue emptying, or from its arrival with an empty queue when
 * another team gives it, until its queue holds a command the player gave
 * (ExportedQueues). The
 * library follows them for the policy's builder_idle and builder_idle_seconds
 * and for when it asks whether the player leaves a builder idle.
 * GPL-2.0-or-later. */

#ifndef REASON8_IDLE_STRETCHES_H
#define REASON8_IDLE_STRETCHES_H

#include "Governor.h"  // SentCommand

#include <algorithm>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

/* The option the engine gives the commands it queues itself (INTERNAL_ORDER). */
constexpr short INTERNAL_ORDER_OPTION = 8;

/* How many of a queue's `count` commands the engine queued itself, with
 * `optionsOf(index)` the options of each. */
template <typename OptionsOf>
int EngineCommands(int count, OptionsOf optionsOf)
{
	int engines = 0;
	for (int index = 0; index < count; ++index) {
		if ((optionsOf(index) & INTERNAL_ORDER_OPTION) != 0) {
			++engines;
		}
	}
	return engines;
}

/* How long after a unit is finished or given a queue that fills counts as
 * filled by the orders it came with: in the frame of its finished or given
 * event or the next, as the samples take them (ARRIVAL_FRAMES of
 * reason8.policy.memory_views_sql). The library's looks share the export's
 * frames: a queue the export writes in a frame the library sees in that
 * frame's update. */
constexpr int ARRIVAL_FRAMES = 1;

/* A look at a unit's queue: its commands, how many of them the engine queued
 * itself, and what could have filled it. */
struct QueueLook {
	int frame = 0;
	int count = 0;
	int engines = 0;
	int front = 0;  // the command ids of its first and last commands, when it has any
	int back = 0;
	int frontTag = 0;  // and the engine's tags of them, which tell one command from another of its id
	int backTag = 0;
	std::span<const SentCommand> sent = {};  // the player's latest commands to the unit (GovernorSentCommands)
	bool everyFill = false;                   // a factory, whose filled queue the samples always count
};

/* Each unit's queue length as the samples count it. They take the queue as
 * the state export last wrote it: the export reads a unit's queue when a
 * command is given to it or done, and when it is finished, idle or given. The
 * engine queues some commands of its own without any of these, chiefly the
 * move that takes a unit out of a factory's blocked exit, and the export sees
 * them only when such an event comes next. Of a mobile builder's lines, one
 * that fills an empty queue counts only when the player caused it: a command
 * of theirs, or the orders a unit comes with when it is finished or given.
 * Synced Lua, such as BAR's "Builder buggeroff", gives idle builders moves no
 * player gave, which the export writes and the library is not told of; the
 * lines after such a fill count from the first the player caused. A line that
 * empties the queue begins a stretch only when the run of lines it ends
 * counted, or when an idle line comes with it: emptying a queue the player
 * never filled tells them nothing (idle_builders.sql). Every command of the
 * player is the library's, which knows when it sent it. */
class ExportedQueues {
public:
	/* An event that makes the export read the unit's queue: a command done,
	 * the unit finished, idle or given. */
	void Looked(int unitId) { looked.insert(unitId); }

	/* The unit was finished or given at `frame`: its queue holds the orders it
	 * came with. */
	void Arrived(int unitId, int frame) { arrived[unitId] = frame; }

	/* The queue as the samples count it at the look, kept. */
	int Seen(int unitId, const QueueLook& look)
	{
		const int exported = Exported(unitId, look);
		lengths[unitId] = exported;
		const std::optional<SentCommand> reached = Reached(unitId, look);
		const int length = Counted(unitId, look, exported, reached.has_value());
		if (reached) {
			Use(unitId, *reached, look.frame);
		}
		queues[unitId] = QueueOf(look);
		if (length > 0) {
			counting.insert(unitId);
		} else if (exported == 0) {
			counting.erase(unitId);
		}
		return length;
	}

	/* As Seen, without keeping it. */
	int Of(int unitId, const QueueLook& look) const
	{
		return Counted(unitId, look, Exported(unitId, look), Reached(unitId, look).has_value());
	}

	/* Every unit's queue was seen after the events so far: they count no more. */
	void Read() { looked.clear(); }

	void Gone(int unitId)
	{
		lengths.erase(unitId);
		looked.erase(unitId);
		arrived.erase(unitId);
		counting.erase(unitId);
		used.erase(unitId);
		queues.erase(unitId);
	}

private:
	/* The length as the export last wrote it. */
	int Exported(int unitId, const QueueLook& look) const
	{
		const auto last = lengths.find(unitId);
		if (last == lengths.end() || look.count > look.engines || looked.contains(unitId)) {
			return look.count;
		}
		return last->second;
	}

	/* `exported` as the samples count it: a fill only when caused, by a
	 * command of the player that reached the queue at this look (`commanded`)
	 * or the orders the unit came with, and what follows it once one of its
	 * lines was. */
	int Counted(int unitId, const QueueLook& look, int exported, bool commanded) const
	{
		if (exported == 0 || look.everyFill || counting.contains(unitId)) {
			return exported;
		}
		const auto arrival = arrived.find(unitId);
		const bool caused = commanded || (arrival != arrived.end() && look.frame - arrival->second <= ARRIVAL_FRAMES);
		return caused ? exported : 0;
	}

	/* The player's command that reached the queue at this look: one of their
	 * latest, newest first, not found in the queue before, first or last in
	 * the queue, which is not the queue of the last look. A command reaches
	 * the queue frames after it was sent, and until then the queue holds what
	 * it held or what the engine or Lua put in it, perhaps a move no player
	 * gave; the engine may also drop a command it took, so an earlier one can
	 * be the one in the queue. */
	std::optional<SentCommand> Reached(int unitId, const QueueLook& look) const
	{
		const auto last = queues.find(unitId);
		if (look.count == 0 || (last != queues.end() && last->second == QueueOf(look))) {
			return std::nullopt;
		}
		const auto usedHere = used.find(unitId);
		for (auto command = look.sent.rbegin(); command != look.sent.rend(); ++command) {
			if (look.frame - command->frame > SENT_COMMAND_FRAMES) {
				break;
			}
			if (command->commandId != look.front && command->commandId != look.back) {
				continue;
			}
			if (usedHere != used.end() && std::ranges::find(usedHere->second, *command) != usedHere->second.end()) {
				continue;
			}
			return *command;
		}
		return std::nullopt;
	}

	/* The command reached the queue: it fills no other. */
	void Use(int unitId, SentCommand command, int frame)
	{
		std::vector<SentCommand>& commands = used[unitId];
		std::erase_if(commands, [&](const SentCommand& old) { return frame - old.frame > SENT_COMMAND_FRAMES; });
		commands.push_back(command);
	}

	struct Queue {
		int count = 0;
		int front = 0;
		int back = 0;
		int frontTag = 0;
		int backTag = 0;
		bool operator==(const Queue&) const = default;
	};

	static Queue QueueOf(const QueueLook& look) { return {look.count, look.front, look.back, look.frontTag, look.backTag}; }

	std::unordered_map<int, int> lengths;  // by unit: its queue as the export last wrote it
	std::unordered_set<int> looked;        // units with an event the export reads their queue on
	std::unordered_map<int, int> arrived;  // by unit: the frame it was finished or given
	std::unordered_set<int> counting;      // units whose queue holds a run of lines the samples count
	std::unordered_map<int, Queue> queues;  // by unit: its queue at the last look
	std::unordered_map<int, std::vector<SentCommand>> used;  // by unit: its latest commands that reached its queue
};

/* Whether a unit handed to the team was finished. */
enum class Built {
	finished,
	under_construction,
};

class IdleStretches {
public:
	/* The unit is idle from `frame` (an idle event, a factory's last unit
	 * finished). A second while it stands idle goes on the same stretch, as the
	 * samples join stretches that meet. An idle event in the frame a factory
	 * gave the unit orders begins it a frame later (LeftFactory). Otherwise, for a
	 * mobile builder, one in a frame its queue filled from empty begins none
	 * while it still holds commands: the samples put a frame's queue line after
	 * its idle line, so the unit ends the frame busy, whichever the library
	 * heard first. The caller looks at the queue at the idle event first. */
	void Began(int unitId, int frame)
	{
		const auto exit = factoryExits.find(unitId);
		if (exit != factoryExits.end() && exit->second.ordersAt.value_or(exit->second.finished) == frame) {
			if (since.try_emplace(unitId, frame + 1).second) {
				exit->second.idleFrom = frame + 1;
			}
			return;
		}
		const auto busy = busyAt.find(unitId);
		if (busy != busyAt.end() && busy->second == frame) {
			return;
		}
		since.try_emplace(unitId, frame);
	}

	/* A factory finished the unit at `frame`. The samples let a queue written
	 * in a frame outweigh an idle event in it, so provisionally start the
	 * stretch a frame later. A factory with no orders to give (an air
	 * constructor's, without a rally point) writes no queue, and the stretch
	 * goes back to the idle event's frame there (QueueSeen). */
	void LeftFactory(int unitId, int frame)
	{
		auto& exit = factoryExits[unitId];
		exit = {.finished = frame};
		DelayIdleAtExit(unitId, frame, exit);
	}

	/* A helper can finish the unit a frame before the factory releases it.
	 * The orders at release can already be gone by the next update. */
	void FactoryOrdersSeen(int unitId, int frame)
	{
		const auto found = factoryExits.find(unitId);
		if (found == factoryExits.end()) {
			return;
		}
		FactoryExit& exit = found->second;
		if (exit.ordersAt || frame < exit.finished || frame - exit.finished > ARRIVAL_FRAMES) {
			return;
		}
		exit.ordersAt = frame;
		DelayIdleAtExit(unitId, frame, exit);
	}

	/* The unit was handed to the team at `frame` with `length` commands (as
	 * the export has them, ExportedQueues) in its queue: idle for its new player from
	 * then when they are none; otherwise idle once they are done, as any
	 * builder's emptied queue begins a stretch. One handed over before it was
	 * finished, of any kind, begins none: the samples take a unit's finish
	 * within each of its lives, and its first stretch comes after it. */
	void Received(int unitId, int frame, int length, Built built)
	{
		Gone(unitId);
		if (built == Built::under_construction) {
			return;
		}
		lengths[unitId] = length;
		if (length == 0) {
			since[unitId] = frame;
		}
	}

	/* The unit's whole queue holds `length` commands at `frame`. A command ends
	 * its stretch; in the frame the stretch began, only a mobile builder's
	 * queue filled from empty does, as the samples put the frame's queue line
	 * after its idle line, and never in the frame after a factory released the
	 * unit, when the export writes the factory's orders leaving its queue. An
	 * order rejected before it stood in the queue does not end it. For a
	 * builder whose emptied queue begins a stretch in the samples
	 * (`emptyingBegins`, a mobile builder they count idle), a queue that held
	 * commands when last seen and holds none begins one, with or without an
	 * idle event. */
	void QueueSeen(int unitId, int frame, int length, bool emptyingBegins)
	{
		const auto last = lengths.find(unitId);
		const bool filled = emptyingBegins && length > 0 && (last == lengths.end() || last->second == 0);
		if (filled) {
			busyAt[unitId] = frame;
		} else if (const auto busy = busyAt.find(unitId); length == 0 && busy != busyAt.end() && busy->second == frame) {
			busyAt.erase(busy);  // emptied again in the frame: its latest look counts
		}
		const auto stretch = since.find(unitId);
		const auto factory = factoryExits.find(unitId);
		const bool leavingFactory = factory != factoryExits.end() && factory->second.idleFrom == frame;
		if (leavingFactory && !factory->second.ordersAt && length == 0
			&& stretch != since.end() && stretch->second == frame) {
			stretch->second = frame - 1;  // the factory gave it no orders
		}
		const bool ends = stretch != since.end() && length > 0
			&& (stretch->second < frame || (stretch->second == frame && filled && !leavingFactory));
		if (ends) {
			since.erase(stretch);
		}
		if (!emptyingBegins) {
			return;
		}
		const bool emptied = last != lengths.end() && last->second > 0 && length == 0;
		lengths[unitId] = length;
		if (emptied) {
			Began(unitId, frame);
		}
	}

	/* The unit is no longer the team's: dead, or given away. */
	void Gone(int unitId)
	{
		since.erase(unitId);
		lengths.erase(unitId);
		factoryExits.erase(unitId);
		busyAt.erase(unitId);
	}

	/* The frame the unit's stretch began; none when it is not idle. */
	std::optional<int> Since(int unitId) const
	{
		const auto stretch = since.find(unitId);
		return stretch == since.end() ? std::nullopt : std::optional(stretch->second);
	}

	/* The units standing idle now, in no order. */
	std::vector<int> Units() const
	{
		std::vector<int> units;
		units.reserve(since.size());
		for (const auto& [unitId, _] : since) {
			units.push_back(unitId);
		}
		return units;
	}

private:
	struct FactoryExit {
		int finished = 0;
		std::optional<int> ordersAt = std::nullopt;
		std::optional<int> idleFrom = std::nullopt;
	};

	/* The idle callback can precede the factory's callback in the same frame. */
	void DelayIdleAtExit(int unitId, int frame, FactoryExit& exit)
	{
		const auto stretch = since.find(unitId);
		if (stretch != since.end() && stretch->second == frame) {
			stretch->second = frame + 1;
			exit.idleFrom = frame + 1;
		}
	}

	std::unordered_map<int, int> since;    // by unit: the frame its stretch began
	std::unordered_map<int, int> lengths;  // by builder whose emptying begins a stretch: its queue when last seen
	std::unordered_map<int, FactoryExit> factoryExits;  // by unit a factory finished
	std::unordered_map<int, int> busyAt;       // by mobile builder: the frame its queue last filled from empty
};

}  // namespace reason8

#endif  // REASON8_IDLE_STRETCHES_H
