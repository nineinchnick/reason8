/* Reason8 command budget: counts a team's unit commands as actions, the way
 * docs/research/apm.md counts a player's (one action for each kind of order in
 * a frame, ADR 0004), and holds back the commands that
 * would take more actions than the budget of ADR 0004 allows, to send them
 * later in order. Knows nothing of the engine, so test_budget.cpp can run it
 * alone. GPL-2.0-or-later. */

#ifndef REASON8_BUDGET_H
#define REASON8_BUDGET_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8 {

constexpr int NO_DEADLINE = std::numeric_limits<int>::max();
constexpr int FRAMES_PER_SECOND = 30;
constexpr int FRAMES_PER_MINUTE = 60 * FRAMES_PER_SECOND;
/* A command counts only if one of its units got no command in this many
 * frames before, as in BAR's APM gadget and reason8.analysis.apm. */
constexpr int SPAM_FRAMES = 7;

/* A kind of order: the command, the unit it builds, its options and for
 * movement the destination cell (Governor.cpp makes it from a command).
 * Every kind in a frame is one action, however many units it goes to. */
using Kind = std::uint64_t;

/* The kind of every upkeep command: never an action, and no mark on its unit. */
constexpr Kind UPKEEP = 0;

/* The engine's command ids, BAR's id for a builder's priority and the option
 * bits that tell upkeep. Governor.cpp checks them against the engine's own. */
constexpr int REMOVE_COMMAND = 2;
constexpr int MOVE_COMMAND = 10;
constexpr int PATROL_COMMAND = 15;
constexpr int FIGHT_COMMAND = 16;
constexpr int DESTINATION_CELL_SIZE = 1024;
constexpr int BUILD_PRIORITY_COMMAND = 34571;
constexpr int FIGHT_ON_OPTION = 4;  // the engine's META_KEY
constexpr int INTERNAL_OPTION = 8;

/* Whether a command is the upkeep that players leave to widgets, by the same
 * closed set as reason8.analysis.apm.is_upkeep: queue clean-up, a builder's
 * priority, the fight that keeps an idle construction turret working, and any
 * order flagged internal. The command alone tells, never its sender or unit,
 * so that a player's replay and the bot are counted alike. For an INSERT,
 * give the inserted command's id and both commands' options. */
constexpr bool IsUpkeep(int commandId, int options)
{
	return commandId == REMOVE_COMMAND || commandId == BUILD_PRIORITY_COMMAND
		|| (commandId == FIGHT_COMMAND && (options & FIGHT_ON_OPTION) != 0)
		|| (options & INTERNAL_OPTION) != 0;
}

constexpr Kind NonUpkeepKind(Kind hash)
{
	return hash == UPKEEP ? 1 : hash;
}

inline Kind WithDestination(Kind kind, int commandId, const float* point)
{
	if (kind == UPKEEP || (commandId != MOVE_COMMAND && commandId != PATROL_COMMAND && commandId != FIGHT_COMMAND)
			|| !point || !std::isfinite(point[0]) || !std::isfinite(point[2])) {
		return kind;
	}
	// Keep cells outside the map distinct. Even a finite float can exceed the range of an integer.
	for (int axis : {0, 2}) {
		const double cell = std::floor(static_cast<double>(point[axis]) / DESTINATION_CELL_SIZE);
		kind = (kind ^ std::hash<double>{}(cell)) * 1099511628211ULL;
	}
	return NonUpkeepKind(kind);
}

struct Window {
	int frames;      // length of the window
	int cap;         // most actions in any window of that length
	int untilFrame;  // the window applies while it ends before this frame; 0 = always
};

/* Which caps and counting the governor plays under, logged with its mode.
 * Raise it when either changes: reason8/bot/budget.py keeps the caps of the
 * earlier ones, so that saved games are still checked against their own. */
constexpr int BUDGET_REVISION = 3;

/* ADR 0004, skill band 30-40: any 1 s, any 10 s, any 60 s (27 in the first two
 * minutes, 69 after) and any 5 minutes. BARbLimited plays under the same. */
inline std::vector<Window> Band30To40()
{
	return {
		{1 * FRAMES_PER_SECOND, 9, 0},
		{10 * FRAMES_PER_SECOND, 33, 0},
		{FRAMES_PER_MINUTE, 27, 2 * FRAMES_PER_MINUTE},
		{FRAMES_PER_MINUTE, 69, 0},
		{5 * FRAMES_PER_MINUTE, 321, 0},
	};
}

/* Which commands count as actions, and whether one more fits the budget.
 *
 * A command counts when no command of its kind has counted in its frame yet,
 * and one of its units got no command in the 7 frames before that frame;
 * commands of the same frame mark their units from the next frame on, so a
 * move and a shift-queued move to one unit in one frame are two actions, as
 * the two clicks they take. As in BAR's gadget, commands to a unit still being
 * built (`isBeingBuilt`) or in the frame it was finished (`Finished`) do not
 * count: the settings an AI gives a new unit at once. Nor does UPKEEP.
 *
 * Every window is kept exactly, and spending is paced too: each window also
 * has a small burst bucket (up to 5 tokens, or a quarter of its cap when
 * smaller) and refills at `(cap - size) / frames`. Keeping `size + refill ==
 * cap` guarantees the bucket can never overspend a sliding window (avoiding
 * minute-long stalls under saturation) while capping `size` at 5 keeps
 * sustained throughput at 98% of the 5-minute cap. An action needs a whole
 * token in every bucket. So bursts stay well under the short windows' caps:
 * docs/research/command-governor.md lists them. */
class ActionCounter {
public:
	using IsBeingBuilt = std::function<bool(int unitId)>;

	explicit ActionCounter(std::vector<Window> windows, IsBeingBuilt isBeingBuilt = {})
		: windows(std::move(windows)), isBeingBuilt(std::move(isBeingBuilt))
	{
		for (const Window& window : this->windows) {
			longest = std::max(longest, window.frames);
			Bucket bucket;
			bucket.size = std::min(5.0, std::max(1.0, window.cap / 4.0));
			const double refill = window.cap > bucket.size ? window.cap - bucket.size : window.cap;
			bucket.perFrame = refill / window.frames;
			bucket.tokens = bucket.size;
			buckets.push_back(bucket);
		}
	}

	/* Whether a command of `kind` to `unitId` sent at `frame` would count as
	 * an action. */
	bool Counts(int unitId, int frame, Kind kind) const
	{
		if (kind == UPKEEP || (frame == currentFrame && countedKinds.contains(kind))) {
			return false;
		}
		if (frame == finishedFrame && finishedThisFrame.contains(unitId)) {
			return false;
		}
		return IgnoredUntil(unitId, frame) <= frame && !(isBeingBuilt && isBeingBuilt(unitId));
	}

	/* `unitId` was finished at `frame`: its commands in that frame are free. */
	void Finished(int unitId, int frame)
	{
		if (frame != finishedFrame) {
			finishedThisFrame.clear();
			finishedFrame = frame;
		}
		finishedThisFrame.insert(unitId);
	}

	/* Whether one more action at `frame` stays within every window, and its
	 * pace. */
	bool Fits(int frame) const
	{
		for (std::size_t index = 0; index < windows.size(); ++index) {
			const Window& window = windows[index];
			if (!Applies(window, frame)) {
				continue;
			}
			if (InWindow(frame, window.frames) + 1 > window.cap || buckets[index].At(frame) < 1.0 - 1e-9) {
				return false;
			}
		}
		return true;
	}

	/* Records a command of `kind` sent to `unitId` at `frame`; true when it
	 * was an action. */
	bool Record(int unitId, int frame, Kind kind)
	{
		if (kind == UPKEEP) {
			return false;
		}
		Advance(frame);
		const bool counted = Counts(unitId, frame, kind);
		markedThisFrame.insert(unitId);
		if (counted) {
			countedKinds.insert(kind);
			actionFrames.push_back(frame);
			while (!actionFrames.empty() && actionFrames.front() <= frame - longest) {
				actionFrames.pop_front();
			}
			for (std::size_t index = 0; index < windows.size(); ++index) {
				if (Applies(windows[index], frame)) {
					Bucket& bucket = buckets[index];
					bucket.tokens = bucket.At(frame) - 1.0;
					bucket.frame = frame;
				}
			}
		}
		return counted;
	}

private:
	struct Bucket {
		double size = 1.0;
		double perFrame = 0.0;
		double tokens = 1.0;
		int frame = 0;  // when `tokens` was taken

		double At(int when) const { return std::min(size, tokens + (when - frame) * perFrame); }
	};

	/* The first frame a command to `unitId` counts again, as seen from `frame`. */
	int IgnoredUntil(int unitId, int frame) const
	{
		if (frame != currentFrame && markedThisFrame.contains(unitId)) {
			return currentFrame + SPAM_FRAMES;
		}
		const auto ignored = ignoredUntil.find(unitId);
		return ignored == ignoredUntil.end() ? frame : ignored->second;
	}

	/* Moves on to `frame`: the marks of the frame before take effect. */
	void Advance(int frame)
	{
		if (frame == currentFrame) {
			return;
		}
		for (int unitId : markedThisFrame) {
			ignoredUntil[unitId] = currentFrame + SPAM_FRAMES;
		}
		markedThisFrame.clear();
		countedKinds.clear();
		currentFrame = frame;
	}

	static bool Applies(const Window& window, int frame)
	{
		return window.untilFrame == 0 || frame < window.untilFrame;
	}

	int InWindow(int frame, int frames) const
	{
		int count = 0;
		for (auto it = actionFrames.rbegin(); it != actionFrames.rend() && *it > frame - frames; ++it) {
			++count;
		}
		return count;
	}

	std::vector<Window> windows;
	IsBeingBuilt isBeingBuilt;
	std::vector<Bucket> buckets;  // by window
	int longest = 0;
	std::unordered_map<int, int> ignoredUntil;  // unit -> first frame a command counts again
	std::unordered_set<int> markedThisFrame;    // units commanded in currentFrame
	std::unordered_set<Kind> countedKinds;      // kinds counted in currentFrame
	std::unordered_set<int> finishedThisFrame;  // units finished in finishedFrame
	std::deque<int> actionFrames;               // within the longest window
	int currentFrame = -1;
	int finishedFrame = -1;
};

/* What happened to the commands to one class of recipient at one priority:
 * the recipient is the governor's class of the unit (Governor.cpp), which this
 * header does not interpret. */
struct Split {
	long seen = 0;
	long sent = 0;         // at once or later
	long deferred = 0;     // held at least one frame
	long delayFrames = 0;  // frames the commands sent later were held, summed
};

/* A recipient class and whether its commands drain at high priority. */
using SplitKey = std::pair<int, bool>;

struct Tally {
	long seen = 0;       // unit commands the AI gave
	long sentAtOnce = 0;  // sent in the frame they were given
	long sentLater = 0;   // held, then sent
	long deferred = 0;    // held at least one frame
	long collapsed = 0;   // held, then replaced by a newer order to the same unit
	long withdrawn = 0;   // unsent on unit loss, id reuse or a new owner of the unit's orders
	long expired = 0;     // direct army moves past their deadline before dispatch
	long dropped = 0;     // kept for older logs that reported queue evictions
	long failed = 0;      // held, then refused by the engine (the unit was gone)
	long actions = 0;     // commands sent that counted as actions
	int worstDelay = 0;   // most frames a command was held
	std::vector<int> actionFrames;  // frames of the actions
	std::map<SplitKey, Split> split;  // by recipient and priority
};

/* Holds the commands that do not fit the budget and sends them later, in the
 * order they were given, draining high-priority commands (builders, factories)
 * ahead of normal-priority ones. Commands to one unit keep their order; a unit
 * with a held command has every later command held behind it. A new order that
 * replaces a unit's queue (`supersedes`) takes the place of the held orders to
 * that unit that it would replace (`collapsible`), since they would be gone as
 * soon as it arrived. A single formation can exceed a thousand units. Keep
 * all live orders until dispatch, replacement, expiry or loss of the unit. */
template <typename Payload>
class Throttle {
public:
	using Send = std::function<int(Payload&)>;  // returns the engine's result, 0 = accepted

	Throttle(ActionCounter counter, Send send)
		: counter(std::move(counter)), send(std::move(send))
	{
	}

	// The per-unit index points into this throttle's own lists.
	Throttle(const Throttle&) = delete;
	Throttle& operator=(const Throttle&) = delete;

	/* A command given at `frame`; returns the engine's result when it was sent
	 * at once, 0 when held or expired. A deadline includes its own frame. */
	int Submit(int frame, int unitId, Kind kind, bool supersedes, bool collapsible, Payload payload,
		bool highPriority = false, int deadline = NO_DEADLINE, int recipient = 0)
	{
		const SplitKey key{recipient, highPriority};
		Count([&key](Tally& tally) {
			++tally.seen;
			++tally.split[key].seen;
		});
		// An already expired order must not replace a pending route either.
		if (deadline < frame) {
			Count([](Tally& tally) { ++tally.expired; });
			return 0;
		}
		if (supersedes) {
			RemoveCollapsible(unitId, &Tally::collapsed);
		}
		if (!heldByUnit.contains(unitId) && Fits(unitId, frame, kind)) {
			Count([&key](Tally& tally) {
				++tally.sentAtOnce;
				++tally.split[key].sent;
			});
			return Dispatch(unitId, frame, kind, payload);
		}
		Count([&key](Tally& tally) {
			++tally.deferred;
			++tally.split[key].deferred;
		});
		auto& queue = held[highPriority];
		queue.push_back({unitId, frame, kind, collapsible, highPriority, deadline, recipient, std::move(payload)});
		earliestDeadline = std::min(earliestDeadline, deadline);
		heldByUnit[unitId].push_back(std::prev(queue.end()));
		return 0;
	}

	/* A transfer sends its own STOP inside the engine. Check the budget
	 * before the call, then account for it only if the engine sent it. */
	bool Fits(int unitId, int frame, Kind kind) const
	{
		return !counter.Counts(unitId, frame, kind) || counter.Fits(frame);
	}

	bool RecordTransferStop(int unitId, int frame, Kind kind, int recipient = 0, bool highPriority = false)
	{
		RemoveCollapsible(unitId, &Tally::collapsed);  // the STOP replaces held mobile orders too
		const SplitKey key{recipient, highPriority};
		Count([&key](Tally& tally) {
			++tally.seen;
			++tally.sentAtOnce;
			++tally.split[key].seen;
			++tally.split[key].sent;
		});
		return Record(unitId, frame, kind);
	}

	/* Sends what fits at `frame`, draining high-priority commands (builders,
	 * factories) ahead of normal-priority ones with 3:1 weighted fair sharing
	 * so military commands cannot starve behind sustained economy bursts.
	 * Call once a frame, before the AI gives that frame's commands. */
	void Update(int frame)
	{
		if (earliestDeadline < frame) {
			Expire(frame);
		}
		while (Held() != 0) {
			const bool preferHigh = highPriorityStreak < HIGH_PRIORITY_BURST;
			const DrainResult first = DrainOne(frame, preferHigh);
			if (first.sent) {
				if (first.counted) {
					highPriorityStreak = preferHigh ? highPriorityStreak + 1 : 0;
				}
				continue;
			}
			const DrainResult second = DrainOne(frame, !preferHigh);
			if (second.sent) {
				if (second.counted) {
					highPriorityStreak = preferHigh ? 0 : highPriorityStreak;
				}
				continue;
			}
			break;
		}
	}

	/* `unitId` was finished at `frame` (ActionCounter::Finished). */
	void Finished(int unitId, int frame) { counter.Finished(unitId, frame); }

	/* A task can submit one last setting while being removed from a lost
	 * unit. Account for it without spending an action or a queue slot. */
	void WithdrawSubmission(int recipient = 0, bool highPriority = false)
	{
		const SplitKey key{recipient, highPriority};
		Count([&key](Tally& tally) {
			++tally.seen;
			++tally.withdrawn;
			++tally.split[key].seen;
		});
	}

	/* Only the unit receiving the command matters. Keep orders to other
	 * units even if they refer to this one, and keep every action charged. */
	void Withdraw(int unitId)
	{
		const auto found = heldByUnit.find(unitId);
		if (found == heldByUnit.end()) {
			return;
		}
		for (auto order : found->second) {
			held[order->highPriority].erase(order);
			Count([](Tally& tally) { ++tally.withdrawn; });
		}
		heldByUnit.erase(found);
	}

	/* A unit's orders that a new order without shift would replace
	 * (`collapsible`) are no longer wanted: its new owner gives its own. Its
	 * settings stay held. Returns how many were withdrawn. */
	int WithdrawOrders(int unitId) { return RemoveCollapsible(unitId, &Tally::withdrawn); }

	std::size_t Held() const { return held[0].size() + held[1].size(); }

	/* The commands held now, by recipient and priority. */
	std::map<SplitKey, long> HeldBySplit() const
	{
		std::map<SplitKey, long> counts;
		for (const Queue& queue : held) {
			for (const Entry& entry : queue) {
				++counts[{entry.recipient, entry.highPriority}];
			}
		}
		return counts;
	}

	/* Whether a command to `unitId` is held. */
	bool Holds(int unitId) const { return heldByUnit.contains(unitId); }
	const Tally& Total() const { return total; }

	/* The tally since the last call (or the start), and starts a new one. */
	Tally TakeMinute()
	{
		Tally taken = std::move(minute);
		minute = Tally();
		return taken;
	}

private:
	struct Entry {
		int unitId;
		int frame;  // when the AI gave it
		Kind kind;
		bool collapsible;
		bool highPriority;
		int deadline;
		int recipient;
		Payload payload;
	};

	struct DrainResult {
		bool sent = false;
		bool counted = false;
	};

	DrainResult DrainOne(int frame, bool wantHighPriority)
	{
		auto& queue = held[wantHighPriority];
		for (auto it = queue.begin(); it != queue.end(); ++it) {
			// A later command must also wait for this unit's earlier
			// commands in the other priority list.
			auto found = heldByUnit.find(it->unitId);
			auto& orders = found->second;
			if (&*orders.front() != &*it || !Fits(it->unitId, frame, it->kind)) {
				continue;
			}
			const int delay = frame - it->frame;
			const SplitKey key{it->recipient, it->highPriority};
			Count([delay, &key](Tally& tally) {
				++tally.sentLater;
				tally.worstDelay = std::max(tally.worstDelay, delay);
				Split& split = tally.split[key];
				++split.sent;
				split.delayFrames += delay;
			});
			// A loss callback during dispatch may withdraw the rest of this unit's queue.
			Entry outgoing = std::move(*it);
			orders.pop_front();
			if (orders.empty()) {
				heldByUnit.erase(found);
			}
			queue.erase(it);
			bool counted = false;
			if (Dispatch(outgoing.unitId, frame, outgoing.kind, outgoing.payload, &counted) != 0) {
				Count([](Tally& tally) { ++tally.failed; });
			}
			return {true, counted};
		}
		return {};
	}

	template <typename Change>
	void Count(Change change)
	{
		change(total);
		change(minute);
	}

	// Expire even behind a blocked setting, before checking the budget.
	// An earlier dispatch, replacement or loss can leave a stale minimum,
	// which only causes one extra scan.
	void Expire(int frame)
	{
		earliestDeadline = NO_DEADLINE;
		for (auto unit = heldByUnit.begin(); unit != heldByUnit.end();) {
			auto& orders = unit->second;
			orders.remove_if([&](auto order) {
				if (order->deadline >= frame) {
					earliestDeadline = std::min(earliestDeadline, order->deadline);
					return false;
				}
				held[order->highPriority].erase(order);
				Count([](Tally& tally) { ++tally.expired; });
				return true;
			});
			if (orders.empty()) {
				unit = heldByUnit.erase(unit);
			} else {
				++unit;
			}
		}
	}

	/* Removes the unit's held orders that a new order without shift would
	 * replace, counting each in `field`; returns how many. */
	int RemoveCollapsible(int unitId, long Tally::*field)
	{
		const auto found = heldByUnit.find(unitId);
		if (found == heldByUnit.end()) {
			return 0;
		}
		int removed = 0;
		auto& orders = found->second;
		for (auto it = orders.begin(); it != orders.end();) {
			auto order = *it;
			if (!order->collapsible) {
				++it;
				continue;
			}
			it = orders.erase(it);
			held[order->highPriority].erase(order);
			Count([field](Tally& tally) { ++(tally.*field); });
			++removed;
		}
		if (orders.empty()) {
			heldByUnit.erase(found);
		}
		return removed;
	}

	bool Record(int unitId, int frame, Kind kind)
	{
		const bool counted = counter.Record(unitId, frame, kind);
		if (counted) {
			Count([frame](Tally& tally) {
				++tally.actions;
				tally.actionFrames.push_back(frame);
			});
		}
		return counted;
	}

	int Dispatch(int unitId, int frame, Kind kind, Payload& payload, bool* countedOut = nullptr)
	{
		const bool counted = Record(unitId, frame, kind);
		if (countedOut != nullptr) {
			*countedOut = counted;
		}
		return send(payload);
	}

	static constexpr int HIGH_PRIORITY_BURST = 3;

	ActionCounter counter;
	Send send;
	// Separate lists avoid rescanning an entire formation for a builder.
	using Queue = std::list<Entry>;
	Queue held[2];  // normal and high priority
	std::unordered_map<int, std::list<typename Queue::iterator>> heldByUnit;
	int earliestDeadline = NO_DEADLINE;
	int highPriorityStreak = 0;
	Tally total;
	Tally minute;
};

}  // namespace reason8

#endif  // REASON8_BUDGET_H
