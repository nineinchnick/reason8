/* Tests of Budget.h without the engine. ai/native/build.sh compiles and runs
 * it before it builds the library:
 *
 *   g++ -std=c++20 -I ai/native ai/native/test_budget.cpp -o test_budget && ./test_budget
 *
 * GPL-2.0-or-later. */

#include "Budget.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using reason8::ActionCounter;
using reason8::Throttle;
using reason8::Window;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_budget.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

/* A payload that says which command it is; `sent` keeps the order they left. */
struct Sent {
	std::vector<int> ids;
	std::vector<int> frames;
};

Throttle<int> MakeThrottle(std::vector<Window> windows, Sent& sent, const int& frame)
{
	return Throttle<int>(ActionCounter(std::move(windows)), [&sent, &frame](int& id) {
		sent.ids.push_back(id);
		sent.frames.push_back(frame);
		return 0;
	});
}

/* Kinds of order in the tests. */
constexpr reason8::Kind MOVE = 1;
constexpr reason8::Kind QUEUED_MOVE = 2;
constexpr reason8::Kind FIRE_STATE = 3;

void CountsLikeTheGadget()
{
	ActionCounter counter({});
	EXPECT(counter.Counts(1, 10, MOVE));
	EXPECT(counter.Record(1, 10, MOVE));
	EXPECT(!counter.Counts(2, 10, MOVE));  // one action a kind and frame
	EXPECT(!counter.Record(2, 10, MOVE));
	EXPECT(!counter.Counts(1, 16, MOVE));  // unit 1 had a command 6 frames ago
	EXPECT(counter.Counts(1, 17, MOVE));   // 7 frames later it counts again
	EXPECT(!counter.Counts(2, 12, MOVE));  // unit 2 was marked at frame 10 too
	EXPECT(counter.Counts(3, 12, MOVE));
}

void CountsEachKindInAFrame()
{
	ActionCounter counter({});
	EXPECT(counter.Record(1, 10, MOVE));
	EXPECT(counter.Record(1, 10, QUEUED_MOVE));  // a path: the same unit, a second click
	EXPECT(counter.Record(2, 10, FIRE_STATE));   // another unit, another kind
	EXPECT(!counter.Record(3, 10, FIRE_STATE));  // the same kind again: the same action
	EXPECT(!counter.Counts(1, 12, FIRE_STATE));  // the frame's marks hold from the next frame
	EXPECT(counter.Counts(4, 12, FIRE_STATE));
}

void AFinishedUnitsFirstCommandsAreFree()
{
	ActionCounter counter({});
	counter.Finished(5, 100);
	EXPECT(!counter.Record(5, 100, FIRE_STATE));  // the settings of a new unit
	EXPECT(!counter.Record(5, 100, MOVE));
	EXPECT(!counter.Counts(5, 104, MOVE));        // and they mark it like any command
	EXPECT(counter.Counts(5, 107, MOVE));
	EXPECT(counter.Record(6, 100, MOVE));         // another unit in the same frame counts
	counter.Finished(7, 101);
	EXPECT(counter.Counts(5, 108, FIRE_STATE));   // the finish marks only its own frame
	EXPECT(counter.Counts(7, 108, FIRE_STATE));
}

void AnUnfinishedUnitsCommandsAreFree()
{
	bool beingBuilt = true;
	ActionCounter counter({}, [&beingBuilt](int unitId) { return unitId == 5 && beingBuilt; });
	EXPECT(!counter.Record(5, 100, FIRE_STATE));
	EXPECT(counter.Record(6, 100, FIRE_STATE));  // the same kind to a finished unit counts
	EXPECT(!counter.Record(5, 120, MOVE));
	beingBuilt = false;
	EXPECT(!counter.Counts(5, 126, MOVE));       // the free command marked it like any other
	EXPECT(counter.Counts(5, 127, MOVE));
}

/* A command of one player or team and whether it is an action.
 * tests/bot/test_budget.py reads this table and expects the same answers of
 * reason8.analysis.apm, so keep one row a line. The ids and options are the
 * engine's; an inserted command has the INSERT's options in the fifth column. */
struct CountedCommand {
	int frame;
	int unitId;
	int commandId;
	int options;
	int insertOptions;
	bool beingBuilt;
	bool isAction;
};
const std::vector<CountedCommand> COUNTED_COMMANDS = {
	{100, 1, 10, 0, 0, false, true},      // MOVE
	{100, 2, 10, 0, 0, false, false},     // the same kind in the frame
	{100, 1, 10, 32, 0, false, true},     // a queued MOVE
	{104, 1, 20, 0, 0, false, false},     // ATTACK within 7 frames of the MOVE
	{200, 1, 2, 0, 0, false, false},      // REMOVE: queue clean-up
	{200, 1, 2, 192, 0, false, false},    // REMOVE as BARb gives it
	{201, 1, 10, 0, 0, false, true},      // upkeep leaves no mark on its unit
	{210, 3, 34571, 0, 0, false, false},  // PRIORITY
	{220, 4, 16, 4, 0, false, false},     // FIGHT that keeps a construction turret working
	{220, 4, 16, 0, 0, false, true},      // FIGHT of an army
	{230, 5, 40, 8, 0, false, false},     // REPAIR flagged internal: an idle builder
	{230, 5, 40, 0, 0, false, true},      // REPAIR
	{240, 6, -101, 136, 192, false, false},  // an internal inserted build: a factory quota
	{250, 6, -101, 128, 200, false, false},  // the INSERT itself flagged internal
	{260, 6, -101, 128, 192, false, true},   // an inserted build
	{300, 7, 45, 0, 0, true, false},      // FIRE_STATE of a unit still being built
	{300, 8, 45, 0, 0, false, true},      // FIRE_STATE: people click it too
	{310, 8, 115, 0, 0, false, true},     // REPEAT
	{320, 8, 100, 32, 0, false, true},    // STOCKPILE
	{330, 9, 40, 4, 0, false, true},      // the option of a turret's FIGHT on another order
};

void UpkeepIsNoAction()
{
	bool beingBuilt = false;
	ActionCounter counter({}, [&beingBuilt](int) { return beingBuilt; });
	for (const CountedCommand& command : COUNTED_COMMANDS) {
		beingBuilt = command.beingBuilt;
		const int options = command.options | command.insertOptions;
		const reason8::Kind kind = reason8::IsUpkeep(command.commandId, options)
			? reason8::UPKEEP
			: (static_cast<reason8::Kind>(static_cast<unsigned>(command.commandId)) << 16) + options + 1;
		Expect(counter.Record(command.unitId, command.frame, kind) == command.isAction,
			"command " + std::to_string(command.commandId) + " at frame " + std::to_string(command.frame), __LINE__);
	}
}

/* tests/analysis/test_apm.py also checks these rows against replay events
 * and the parsed tables. Only the replay identifies a formation widget.
 * Each frame starts with eligible recipients. */
struct Destination {
	int frame;
	int commandId;
	int options;
	int insertOptions;
	float x;
	float z;
	bool targetUnit;
	bool isAction;
};
const std::vector<Destination> DESTINATIONS = {
	{10, 10, 0, 0, 0, 0, false, true},
	{10, 10, 0, 0, 1023, 1023, false, false},
	{10, 10, 0, 0, 1024, 1023, false, true},
	{20, 15, 0, 0, 1, 1023, false, true},
	{20, 15, 0, 0, 1, 1024, false, true},
	{30, 16, 0, 0, 1023, 1, false, true},
	{30, 16, 0, 0, 1024, 1, false, true},
	{40, 10, 16, 0, 0, 0, false, true},
	{40, 10, 16, 0, 4096, 2048, false, true},
	{40, 10, 32, 0, 0, 0, false, true},
	{40, 10, 0, 32, 0, 0, false, true},
	{40, 15, 32, 0, 0, 0, false, true},
	{50, 10, 0, 32, -1, 0, false, true},
	{50, 10, 0, 32, -1024, 0, false, false},
	{50, 10, 0, 32, 0, 0, false, true},
	{60, 16, 0, 0, 65536, -1024, false, true},
	{60, 16, 0, 0, 65536, -1025, false, true},
	{60, 16, 0, 0, 66560, -1025, false, true},
	{70, 16, 4, 0, 1024, 0, false, false},
	{70, 10, 0, 8, 1024, 0, false, false},
	{80, -101, 0, 0, 0, 0, false, true},
	{80, -101, 0, 0, 4096, 2048, false, false},
	{90, 10, 0, 0, 1, 0, true, true},
	{90, 10, 0, 0, 2048, 0, true, false},
	{90, 15, 0, 0, 1, 0, true, true},
	{90, 16, 0, 0, 1, 0, true, true},
	{90, 10, 0, 32, 1, 0, true, true},
	{90, 15, 0, 32, 1, 0, true, true},
	{90, 16, 0, 32, 1, 0, true, true},
	{90, 10, 0, 0, 1, 0, false, true},
	{90, 10, 0, 0, NAN, 0, false, false},
	{90, 10, 0, 0, 1, NAN, false, false},
	{100, 10, 0, 0, 1e20f, 0, false, true},
	{100, 10, 0, 0, 3e38f, 0, false, true},
	{100, 10, 0, 0, 3e38f, 0, false, false},
	{100, 10, 0, 0, 3e38f, -3e38f, false, true},
};

void CountsDestinationCells()
{
	static_assert(reason8::NonUpkeepKind(0) == 1);
	ActionCounter counter({});
	int unit = 0;
	for (const auto& command : DESTINATIONS) {
		const float point[] = {command.x, 0, command.z};
		const int options = command.options | command.insertOptions;
		const auto base = (static_cast<reason8::Kind>(command.commandId) << 16)
			| (command.options << 8) | command.insertOptions;
		const auto kind = reason8::IsUpkeep(command.commandId, options) ? reason8::UPKEEP
			: reason8::WithDestination(base, command.commandId, command.targetUnit ? nullptr : point);
		Expect(counter.Record(++unit, command.frame, kind) == command.isAction,
			"destination at frame " + std::to_string(command.frame), __LINE__);
	}
}

/* Upkeep is sent at once when no action fits, unless its unit has an earlier
 * command waiting: then it keeps its place. */
void UpkeepPassesHeldOrders()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 1;
	throttle.Submit(frame, 1, FIRE_STATE, false, false, 101);
	throttle.Submit(frame, 1, reason8::UPKEEP, false, false, 102);
	throttle.Submit(frame, 2, reason8::UPKEEP, false, false, 103);
	EXPECT((sent.ids == std::vector<int>{100, 103}));
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 103, 101, 102}));
	EXPECT(throttle.Total().actions == 2);
}

void PacesSpending()
{
	// 8 in any 10 s: a bucket of 2, refilled at (8 - 2) / 300 (one token every 50 frames)
	ActionCounter counter({{300, 8, 0}});
	EXPECT(counter.Record(1, 0, MOVE));
	EXPECT(counter.Fits(1));
	EXPECT(counter.Record(2, 1, MOVE));
	EXPECT(!counter.Fits(2));  // the bucket is empty
	EXPECT(!counter.Fits(49));
	EXPECT(counter.Fits(50));
	EXPECT(counter.Record(3, 50, MOVE));
	EXPECT(!counter.Fits(51));
}

void SustainedRateMatchesWindowCap()
{
	// The burst is capped at 5 tokens, so the sustained refill reaches 98% of
	// the 5-minute cap without ever hitting the sliding-window wall.
	ActionCounter single({{5 * reason8::FRAMES_PER_MINUTE, 321, 0}});
	int burst = 0;
	for (int unit = 1; unit <= 100 && single.Fits(0); ++unit) {
		if (single.Record(unit, 0, MOVE + unit)) {
			++burst;
		}
	}
	EXPECT(burst == 5);
	EXPECT(!single.Fits(0));

	// Under continuous load on Band30To40, minutes 5-10 sustain ~63 a minute
	// with zero multi-second sliding-window stalls and every window cap held.
	ActionCounter band(reason8::Band30To40());
	std::vector<int> actions;
	int unit = 0;
	for (int frame = 0; frame < 10 * reason8::FRAMES_PER_MINUTE; ++frame) {
		if (band.Fits(frame)) {
			++unit;
			if (band.Record(unit, frame, MOVE)) {
				actions.push_back(frame);
			}
		}
	}
	int secondHalf = 0;
	int maxGap = 0;
	for (std::size_t i = 0; i < actions.size(); ++i) {
		if (actions[i] >= 5 * reason8::FRAMES_PER_MINUTE) {
			++secondHalf;
		}
		if (i > 0) {
			maxGap = std::max(maxGap, actions[i] - actions[i - 1]);
		}
	}
	EXPECT(secondHalf == 316);
	EXPECT(maxGap <= 82);  // the first two minutes refill 22 a minute
	for (const Window& window : reason8::Band30To40()) {
		std::size_t first = 0;
		for (std::size_t last = 0; last < actions.size(); ++last) {
			while (actions[first] <= actions[last] - window.frames) {
				++first;
			}
			if (window.untilFrame == 0 || actions[last] < window.untilFrame) {
				EXPECT(static_cast<int>(last - first + 1) <= window.cap);
			}
		}
	}
}

/* The most actions the pacing lets through at once and in the windows of ADR
 * 0004, from any moment after a rest: docs/research/command-governor.md. */
void BurstsStayUnderTheShortCaps()
{
	constexpr int start = 10 * reason8::FRAMES_PER_MINUTE;
	ActionCounter band(reason8::Band30To40());
	std::vector<int> actions;
	for (int frame = start; frame < start + 5 * reason8::FRAMES_PER_MINUTE; ++frame) {
		for (int unit = frame * 10; band.Fits(frame); ++unit) {
			band.Record(unit, frame, MOVE + unit);
			actions.push_back(frame);
		}
	}
	const auto within = [&actions](int frames) {
		return std::ranges::count_if(actions, [frames](int frame) { return frame < start + frames; });
	};
	EXPECT(within(1) == 2);
	EXPECT(within(reason8::FRAMES_PER_SECOND) == 6);
	EXPECT(within(10 * reason8::FRAMES_PER_SECOND) == 15);
	EXPECT(within(reason8::FRAMES_PER_MINUTE) == 68);
	EXPECT(within(5 * reason8::FRAMES_PER_MINUTE) == 320);
}

void WindowEndsAtItsFrame()
{
	ActionCounter counter({{60, 1, 60}});  // one a 2 s window, in the first 2 s only
	EXPECT(counter.Record(1, 0, MOVE));
	EXPECT(!counter.Fits(59));
	EXPECT(counter.Fits(60));  // the window no longer applies
}

void HoldsAndSendsInOrder()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	EXPECT(throttle.Submit(frame, 1, MOVE, false, false, 101) == 0);  // the action of this second
	EXPECT(sent.ids.size() == 1);
	frame = 10;
	throttle.Submit(frame, 2, MOVE, false, false, 102);  // would be a second action: held
	throttle.Submit(frame, 2, MOVE, false, false, 103);  // behind the held one of its unit
	throttle.Submit(frame, 3, MOVE, false, false, 104);
	EXPECT(throttle.Held() == 3);
	EXPECT(throttle.Holds(2) && throttle.Holds(3) && !throttle.Holds(1));
	EXPECT(sent.ids.size() == 1);
	for (frame = 11; frame < 30; ++frame) {
		throttle.Update(frame);
	}
	EXPECT(throttle.Held() == 3);
	frame = 30;
	throttle.Update(frame);  // room for one action: it and everything else this frame go
	EXPECT(throttle.Held() == 0);
	EXPECT(!throttle.Holds(2) && !throttle.Holds(3));
	EXPECT((sent.ids == std::vector<int>{101, 102, 103, 104}));
	EXPECT(sent.frames.back() == 30);
	const reason8::Tally& total = throttle.Total();
	EXPECT(total.seen == 4);
	EXPECT(total.sentAtOnce == 1);
	EXPECT(total.sentLater == 3);
	EXPECT(total.deferred == 3);
	EXPECT(total.actions == 2);
	EXPECT(total.worstDelay == 20);
	EXPECT(total.dropped == 0);
}

void LossDuringDispatchWithdrawsOnlyUnsentOrders()
{
	std::vector<int> sent;
	Throttle<int> throttle(ActionCounter({{30, 1, 0}}), [&](int& id) {
		sent.push_back(id);
		if (id == 101) {
			throttle.Withdraw(1);  // the engine reports loss while handling this command
			return -3;
		}
		return 0;
	});
	throttle.Submit(0, 9, MOVE, false, false, 100);
	throttle.Submit(1, 1, MOVE, false, true, 101);
	throttle.Submit(1, 2, MOVE, false, true, 102);
	throttle.Submit(1, 1, FIRE_STATE, false, false, 103, true);
	EXPECT(throttle.TakeMinute().withdrawn == 0);
	throttle.Update(30);
	EXPECT((sent == std::vector<int>{100, 101, 102}));
	EXPECT(throttle.Held() == 0 && !throttle.Holds(1) && !throttle.Holds(2));
	const auto& total = throttle.Total();
	EXPECT(total.actions == 2 && total.sentLater == 2 && total.failed == 1);
	EXPECT(total.withdrawn == 1 && total.collapsed == 0 && total.dropped == 0);
	EXPECT(throttle.TakeMinute().withdrawn == 1);
}

void FreeCommandsPassHeldOnes()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 1, MOVE, false, false, 101);
	frame = 3;
	throttle.Submit(frame, 2, MOVE, false, false, 102);  // an action over budget: held
	throttle.Submit(frame, 1, MOVE, false, false, 103);  // unit 1 is within its 7 frames: free
	EXPECT((sent.ids == std::vector<int>{101, 103}));
	EXPECT(throttle.Held() == 1);
}

void NewOrderCollapsesHeldOrders()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 10;
	throttle.Submit(frame, 1, MOVE, false, true, 101);   // an order: held
	throttle.Submit(frame, 1, MOVE, false, false, 102);  // a state change: held behind it
	throttle.Submit(frame, 1, MOVE, false, true, 103);   // a queued order (shift): held
	throttle.Submit(frame, 1, MOVE, true, true, 104);    // an order that replaces the queue
	EXPECT(throttle.Held() == 2);
	EXPECT(throttle.Total().collapsed == 2);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 102, 104}));
}

void SupersedingOrderTakesTheHeldOnesPlace()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 10;
	throttle.Submit(frame, 1, MOVE, true, true, 101);  // held
	frame = 20;
	throttle.Submit(frame, 1, MOVE, true, true, 102);  // replaces it, and is held itself
	EXPECT(throttle.Held() == 1);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 102}));
	EXPECT(throttle.Total().worstDelay == 10);
}

void ExpiryKeepsInterveningOrdersAndTheNextAction()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 1;
	throttle.Submit(frame, 1, FIRE_STATE, false, false, 101, true);
	throttle.Submit(frame, 1, MOVE, true, true, 102, false, 28);
	throttle.Submit(frame, 1, QUEUED_MOVE, false, true, 103);
	throttle.Submit(frame, 1, MOVE, true, true, 104, false, 0);  // stale on arrival
	EXPECT(throttle.Held() == 3 && throttle.Total().collapsed == 0);
	EXPECT(throttle.TakeMinute().expired == 1);

	frame = 28;
	throttle.Update(frame);
	EXPECT(throttle.Held() == 3);
	frame = 29;
	throttle.Update(frame);  // 102 expires even behind the blocked setting
	EXPECT(throttle.Held() == 2 && throttle.TakeMinute().expired == 1);
	frame = 30;
	throttle.Update(frame);  // expiry must not mark unit 1 as recently commanded
	EXPECT((sent.ids == std::vector<int>{100, 101}));
	EXPECT((throttle.Total().actionFrames == std::vector<int>{0, 30}));
	frame = 31;
	throttle.Update(frame);  // the setting now exempts the Shift order
	EXPECT((sent.ids == std::vector<int>{100, 101, 103}));
	EXPECT(!throttle.Holds(1) && throttle.TakeMinute().expired == 0);
	const auto& total = throttle.Total();
	EXPECT(total.seen == 5 && total.expired == 2 && total.deferred == 3);
	EXPECT(total.sentAtOnce == 1 && total.sentLater == 2 && total.actions == 2);
}

void ReplacementAndLossDoNotAlsoExpire()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, FIRE_STATE, false, false, 100);
	throttle.Submit(frame, 1, MOVE, true, true, 101, false, 10);
	throttle.Submit(frame, 2, MOVE, true, true, 102, false, 10);
	throttle.Submit(frame, 3, MOVE, true, true, 103, false, 29);
	throttle.Submit(frame, 1, MOVE, true, true, 104, false, 30);
	throttle.Withdraw(2);
	frame = 11;
	throttle.Update(frame);
	EXPECT(throttle.Held() == 2 && throttle.Total().expired == 0);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 104}));
	EXPECT(!throttle.Held() && throttle.Total().expired == 1);
	EXPECT(throttle.Total().collapsed == 1 && throttle.Total().withdrawn == 1);
	EXPECT((throttle.Total().actionFrames == std::vector<int>{0, 30}));
}

void LargeFormationKeepsEveryUnit()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	constexpr int units = 2048;  // twice the former eviction threshold
	throttle.Submit(frame, 0, FIRE_STATE, false, false, 0);
	for (int id = 1; id <= units; ++id) {
		throttle.Submit(frame, id, MOVE, true, true, -id);
	}
	for (int id = 1; id <= units; ++id) {
		throttle.Submit(frame, id, MOVE, true, true, id);
	}
	EXPECT(throttle.Held() == units && throttle.Total().collapsed == units);
	throttle.Withdraw(units);
	throttle.Submit(frame, units + 1, QUEUED_MOVE, false, false, units + 1, true);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{0, units + 1}));
	frame = 60;
	throttle.Update(frame);
	EXPECT(throttle.Held() == 0 && throttle.Total().dropped == 0);
	EXPECT(throttle.Total().withdrawn == 1 && throttle.Total().actions == 3);
	EXPECT(sent.ids.size() == units + 1);
	for (int id = 1; id < units && id + 1 < int(sent.ids.size()); ++id) {
		EXPECT(sent.ids[id + 1] == id);
	}
}

void HoldsAKindThatDoesNotFit()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	EXPECT(throttle.Submit(frame, 1, MOVE, false, false, 101) == 0);
	throttle.Submit(frame, 2, MOVE, false, false, 102);        // the same action: sent
	throttle.Submit(frame, 3, FIRE_STATE, false, false, 103);  // a second action: held
	EXPECT((sent.ids == std::vector<int>{101, 102}));
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{101, 102, 103}));
	EXPECT(throttle.Total().actions == 2);
}

void StaysWithinTheBandUnderLoad()
{
	// BARb-like load: a command to one of 60 units every other frame for 10 minutes
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle(reason8::Band30To40(), sent, frame);
	ActionCounter check({});
	std::vector<int> actions;
	for (frame = 0; frame < 10 * reason8::FRAMES_PER_MINUTE; ++frame) {
		throttle.Update(frame);
		if (frame % 2 == 0) {
			throttle.Submit(frame, (frame / 2) % 60, MOVE, false, false, frame);
		}
		throttle.TakeMinute();
	}
	const reason8::Tally& total = throttle.Total();
	EXPECT(total.dropped == 0);
	EXPECT(total.seen == static_cast<long>(sent.ids.size() + throttle.Held()));
	for (std::size_t index = 0; index < sent.ids.size(); ++index) {
		if (check.Record(sent.ids[index] / 2 % 60, sent.frames[index], MOVE)) {
			actions.push_back(sent.frames[index]);
		}
	}
	for (const Window& window : reason8::Band30To40()) {
		std::size_t first = 0;
		for (std::size_t last = 0; last < actions.size(); ++last) {
			while (actions[first] <= actions[last] - window.frames) {
				++first;
			}
			if (window.untilFrame == 0 || actions[last] < window.untilFrame) {
				EXPECT(static_cast<int>(last - first + 1) <= window.cap);
			}
		}
	}
	for (std::size_t index = 1; index < sent.ids.size(); ++index) {
		EXPECT(sent.ids[index - 1] < sent.ids[index]);  // in order
	}
}

void HighPriorityBypassesMilitaryBacklog()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 1, MOVE, false, false, 100);  // spends the 1 action for this second
	frame = 1;
	for (int military = 1; military <= 550; ++military) {
		throttle.Submit(frame, 100 + military, MOVE, false, false, 1000 + military, false);
	}
	frame = 2;
	throttle.Submit(frame, 901, FIRE_STATE, false, false, 9001, true);
	throttle.Submit(frame, 902, QUEUED_MOVE, false, false, 9002, true);
	EXPECT(throttle.Held() == 552);

	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 9001}));

	frame = 60;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 9001, 9002}));

	frame = 90;
	throttle.Update(frame);
	EXPECT(sent.ids.size() == 3 + 550);  // all 550 MOVE commands batch into 1 action
	EXPECT(sent.ids[3] == 1001);
	EXPECT(throttle.Held() == 0);
}

void CollapseKeepsSettingsAcrossPriorities()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 1;
	throttle.Submit(frame, 1, MOVE, true, true, 101);
	throttle.Submit(frame, 1, FIRE_STATE, false, false, 102, true);
	throttle.Submit(frame, 1, QUEUED_MOVE, false, true, 103, true);
	throttle.Submit(frame, 1, MOVE, true, true, 104);
	EXPECT(throttle.Held() == 2 && throttle.Total().collapsed == 2);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 102}));
	frame = 31;  // the previous frame now exempts this unit
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 102, 104}));
	EXPECT(!throttle.Holds(1));
}

void PerUnitOrderHoldsAcrossPriorities()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, false, false, 100);
	frame = 10;
	throttle.Submit(frame, 1, MOVE, false, false, 101, false);
	throttle.Submit(frame, 1, FIRE_STATE, false, false, 102, true);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 101}));  // 102 does not jump ahead of unit 1's 101
	frame = 60;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 101, 102}));
}

void TransferStopUsesTheNextActionWithoutTakingAQueueSlot()
{
	constexpr reason8::Kind stop = 4;
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 1, MOVE, false, true, 10);
	throttle.Submit(frame, 2, QUEUED_MOVE, false, true, 20, true);
	throttle.Submit(frame, 3, FIRE_STATE, false, false, 30, true);
	EXPECT(throttle.Held() == 2 && !throttle.Fits(2, 29, stop));
	frame = 30;
	EXPECT(throttle.Fits(2, frame, stop));
	EXPECT(throttle.RecordTransferStop(2, frame, stop));
	throttle.Update(frame);
	EXPECT(!throttle.Holds(2) && throttle.Holds(3));
	EXPECT(throttle.Total().collapsed == 1 && throttle.Total().dropped == 0);
	EXPECT((sent.ids == std::vector<int>{10}));  // only the engine sends STOP
	frame = 60;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{10, 30}));
	EXPECT((throttle.Total().actionFrames == std::vector<int>{0, 30, 60}));
	EXPECT(throttle.Total().seen == 4 && throttle.Total().sentAtOnce == 2);
}

void NormalPriorityDoesNotStarveUnderHighPriorityLoad()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 99, MOVE, false, false, 100);  // spends the 1 action for frame 0
	frame = 1;
	throttle.Submit(frame, 1, 200UL, false, false, 2001, false);  // normal priority
	throttle.Submit(frame, 2, 201UL, false, false, 2002, false);  // normal priority
	for (int i = 0; i < 6; ++i) {
		throttle.Submit(frame, 10 + i, static_cast<reason8::Kind>(100 + i), false, false, 3001 + i, true);
	}
	// Distinct kinds make each command count as a separate action.
	// 3:1 weighted fair sharing sends 3 high-priority actions, then 1 normal-priority action.
	for (int step = 1; step <= 8; ++step) {
		frame = step * 30;
		throttle.Update(frame);
	}
	EXPECT(throttle.Held() == 0);
	EXPECT((sent.ids == std::vector<int>{100, 3001, 3002, 3003, 2001, 3004, 3005, 3006, 2002}));
}

}  // namespace

void SplitsTheMinuteByRecipientAndPriority()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	constexpr int ARMY = 0, BUILDER = 2;
	throttle.Submit(frame, 1, MOVE, true, true, 101, false, reason8::NO_DEADLINE, ARMY);
	throttle.Submit(frame, 2, FIRE_STATE, false, false, 102, false, reason8::NO_DEADLINE, ARMY);
	throttle.Submit(frame, 3, QUEUED_MOVE, false, true, 103, true, reason8::NO_DEADLINE, BUILDER);
	throttle.WithdrawSubmission(ARMY, false);
	frame = 30;
	throttle.Update(frame);  // the builder's goes first, at high priority
	const reason8::Tally minute = throttle.TakeMinute();
	const reason8::Split army = minute.split.at({ARMY, false});
	const reason8::Split builder = minute.split.at({BUILDER, true});
	EXPECT(army.seen == 3 && army.sent == 1 && army.deferred == 1 && army.delayFrames == 0);
	EXPECT(builder.seen == 1 && builder.sent == 1 && builder.deferred == 1 && builder.delayFrames == 30);
	EXPECT(minute.split.size() == 2);
	const auto held = throttle.HeldBySplit();
	EXPECT(held.size() == 1 && held.at({ARMY, false}) == 1);
	EXPECT(throttle.TakeMinute().split.empty());
	EXPECT(throttle.Total().split.at({ARMY, false}).seen == 3);
}

void WithdrawingOrdersKeepsSettings()
{
	int frame = 0;
	Sent sent;
	auto throttle = MakeThrottle({{30, 1, 0}}, sent, frame);
	throttle.Submit(frame, 9, MOVE, true, true, 100);
	throttle.Submit(frame, 1, FIRE_STATE, false, false, 101);
	throttle.Submit(frame, 1, QUEUED_MOVE, false, true, 102);
	throttle.Submit(frame, 1, QUEUED_MOVE, false, true, 103);
	EXPECT(throttle.WithdrawOrders(1) == 2);
	EXPECT(throttle.WithdrawOrders(2) == 0);
	EXPECT(throttle.Holds(1) && throttle.Held() == 1);
	frame = 30;
	throttle.Update(frame);
	EXPECT((sent.ids == std::vector<int>{100, 101}));
	EXPECT(throttle.Total().withdrawn == 2 && throttle.Total().collapsed == 0);
}

int main()
{
	CountsLikeTheGadget();
	CountsEachKindInAFrame();
	AFinishedUnitsFirstCommandsAreFree();
	AnUnfinishedUnitsCommandsAreFree();
	UpkeepIsNoAction();
	CountsDestinationCells();
	UpkeepPassesHeldOrders();
	HoldsAKindThatDoesNotFit();
	PacesSpending();
	SustainedRateMatchesWindowCap();
	BurstsStayUnderTheShortCaps();
	WindowEndsAtItsFrame();
	HoldsAndSendsInOrder();
	LossDuringDispatchWithdrawsOnlyUnsentOrders();
	FreeCommandsPassHeldOnes();
	NewOrderCollapsesHeldOrders();
	SupersedingOrderTakesTheHeldOnesPlace();
	ExpiryKeepsInterveningOrdersAndTheNextAction();
	ReplacementAndLossDoNotAlsoExpire();
	LargeFormationKeepsEveryUnit();
	StaysWithinTheBandUnderLoad();
	HighPriorityBypassesMilitaryBacklog();
	CollapseKeepsSettingsAcrossPriorities();
	PerUnitOrderHoldsAcrossPriorities();
	TransferStopUsesTheNextActionWithoutTakingAQueueSlot();
	NormalPriorityDoesNotStarveUnderHighPriorityLoad();
	SplitsTheMinuteByRecipientAndPriority();
	WithdrawingOrdersKeepsSettings();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_budget: all passed\n");
	return EXIT_SUCCESS;
}
