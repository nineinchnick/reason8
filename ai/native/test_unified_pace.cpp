/* The unified player's pace (UnifiedController.cpp) under the governor: one action a
 * gesture, whatever it holds, never more than the difficulty's caps, and none for a try
 * that orders nothing. ai/native/test.sh compiles and runs it:
 *
 *   test_unified_pace scripted.json
 *
 * GPL-2.0-or-later. */

#include "UnifiedWorld.h"

#include "UnifiedDifficulty.h"

namespace {

bool KeepsTheCaps(const std::vector<int>& frames)
{
	return std::ranges::all_of(unified::WindowsOf(unified::DEFAULT_DIFFICULTY), [&frames](const Window& window) {
		int most = 0;
		for (auto first = frames.begin(); first != frames.end(); ++first) {
			const auto last = std::ranges::lower_bound(first, frames.end(), *first + window.frames);
			if (window.untilFrame == 0 || *first + window.frames <= window.untilFrame) {
				most = std::max(most, static_cast<int>(last - first));
			}
		}
		return most <= window.cap;
	});
}

std::vector<int> FramesOf(const std::vector<Command>& commands)
{
	std::vector<int> frames;
	for (const Command& command : commands) {
		if (frames.empty() || frames.back() != command.frame) {
			frames.push_back(command.frame);
		}
	}
	return frames;
}

/* A network that wants to act every other frame: the budget says when, every gesture is
 * decided on the board of its own frame, and nothing waits. Clicking the same units over
 * and over costs as much as clicking others. */
void TestABurst()
{
	for (const bool sameUnits : {false, true}) {
		Game game;
		world.wind = static_cast<float>(ActionKind::MOVE);
		for (int frame = 1; frame <= 6 * FRAMES_PER_MINUTE; ++frame) {
			const int first = sameUnits ? 0 : 10 * (frame % 50);
			world.units = {{first + 1, {.type = PAWN}}, {first + 2, {.type = BUILDER}}, {first + 3, {.type = REZBOT}}};
			const std::size_t before = world.commands.size();
			game.Play(1);
			if (world.commands.size() > before) {
				const std::vector<Command> gesture(world.commands.begin() + before, world.commands.end());
				EXPECT((gesture.size() == 3 && UnitsOf(gesture) == std::set<int>{first + 1, first + 2, first + 3}));
			}
		}
		const auto& total = game.Total();
		const auto& frames = total.actionFrames;
		EXPECT(total.sentLater == 0 && total.deferred == 0 && total.withdrawn == 0 && total.failed == 0);
		EXPECT(total.sentAtOnce == total.seen && std::cmp_equal(total.seen, 3 * frames.size()));
		EXPECT(FramesOf(world.commands) == frames && KeepsTheCaps(frames));
		// it uses what the budget gives, about 63 a minute after the opening
		EXPECT(frames.size() > 300);
		const long orders = total.seen;
		const std::vector<Json::Value> records = game.Release();
		const std::vector<Json::Value> totals = OfKind(records, "unified_times");
		EXPECT(OfKind(records, "unified_model").size() == 1);
		if (EXPECT(totals.size() == 1)) {
			EXPECT(totals[0]["decisions"].asUInt() == OfKind(records, "unified_decision").size());
			EXPECT(totals[0]["orders"].asInt64() == orders && totals[0]["refused"].asInt() == 0);
			EXPECT(totals[0]["failed_runs"].asInt() == 0 && totals[0]["max_ms"].asDouble() > 0.0);
		}
	}
}

/* A ping is a click like any other, though no unit gets a command. */
void TestPingsSpend()
{
	Game game;
	SetBase();
	world.wind = static_cast<float>(ActionKind::PING);
	game.Play(3 * FRAMES_PER_MINUTE);
	const std::vector<int>& frames = game.Total().actionFrames;
	EXPECT(frames.size() > 60 && FramesOf(world.commands) == frames && world.commands.size() == frames.size());
	EXPECT(KeepsTheCaps(frames) && game.Total().seen == 0);
}

/* A dragged row is one click: its first building replaces the builders' orders, the
 * others queue behind it. */
void TestARowIsOneClick()
{
	Game game;
	SetBase();
	world.wind = static_cast<float>(ActionKind::BUILD_DRAG);
	game.Play(3 * FRAMES_PER_MINUTE);
	std::map<int, std::pair<int, int>> clicks;  // by frame: orders that start anew, orders that queue
	for (const Command& command : world.commands) {
		auto& [anew, queued] = clicks[command.frame];
		++(command.options == 0 ? anew : queued);
	}
	EXPECT(clicks.size() > 60 && std::cmp_equal(clicks.size(), game.Total().actions));
	for (const auto& [frame, click] : clicks) {
		EXPECT(click.first == 2 && click.second > 0);  // both builders
	}
	EXPECT(KeepsTheCaps(game.Total().actionFrames) && game.Total().withdrawn == 0);
}

/* A try that orders nothing is no click and nothing to remember. The player looks again
 * a click later and chooses otherwise, so that one blocked site does not stop the game. */
void TestBlockedTries()
{
	for (const ActionKind action : {ActionKind::BUILD_STRUCTURE, ActionKind::AREA_RECLAIM_TYPE, ActionKind::AREA_GUARD,
			 ActionKind::SHARE_UNITS, ActionKind::OTHER_SPECIAL}) {
		Game game;
		SetBase();
		world.canBuild = false;
		if (action == ActionKind::AREA_RECLAIM_TYPE) {
			// Place the predicted building type outside the circle so the try gives nothing and retries.
			world.units[SUN].x = 7000.f;
			world.units[SUN].z = 7000.f;
		}
		world.energy = 1000.f;  // over a half of the storage: the network keeps its last selection
		world.wind = static_cast<float>(action);
		world.commands.clear();
		const int click = unified::FramesPerClick(unified::DEFAULT_DIFFICULTY);
		// Let try 1 pick `action` sharply, then soften action logits so retries sample another action.
		for (int frame = 0; frame < 200 && world.commands.empty(); ++frame) {
			game.Play(1);
			if (frame >= 2) {
				world.metalExcess = 403.f;
			}
		}
		const std::vector<Command> commands = world.commands;
		EXPECT(!commands.empty() && game.Total().actions == 1 && game.Total().withdrawn == 0);
		const std::vector<Json::Value> records = game.Release();
		const std::vector<Json::Value> tries = OfKind(records, "unified_decision");
		const Json::Value totals = OfKind(records, "unified_times").front();
		if (!EXPECT(tries.size() >= 2)) {
			continue;
		}
		EXPECT(tries.front()["action"] == std::string(unified::NameOf(action)));
		EXPECT(tries.front()["given"].asInt() == 0 && !tries.front()["nothing"].asString().empty());
		EXPECT(tries.back()["action"] != tries.front()["action"] && !tries.back()["keeps_selection"].asBool());
		const int waited = commands.front().frame - tries.front()["frame"].asInt();
		EXPECT(waited == totals["empty"].asInt() * click && totals["decisions"].asInt() == 1);
	}
}

/* An alert arriving during a blocked retry must not replace the retry with a new pause. */
void TestAlertDoesNotExtendRetry()
{
	Game game;
	SetBase();
	world.canBuild = false;
	world.wind = static_cast<float>(ActionKind::BUILD_STRUCTURE);
	const int click = unified::FramesPerClick(unified::DEFAULT_DIFFICULTY);
	SUnitDamagedEvent hit{};
	hit.unit = SOLDIER;
	hit.attacker = -1;
	hit.damage = 5.f;
	for (int frame = 0; frame < 200 && world.commands.empty(); ++frame) {
		game.Tell(EVENT_UNIT_DAMAGED, hit);
		game.Play(1);
		if (frame >= 2) {
			world.metalExcess = 403.f;
		}
	}
	EXPECT(!world.commands.empty());
	const std::vector<Json::Value> records = game.Release();
	const std::vector<Json::Value> tries = OfKind(records, "unified_decision");
	const Json::Value totals = OfKind(records, "unified_times").front();
	if (EXPECT(tries.size() >= 2)) {
		const int waited = world.commands.front().frame - tries.front()["frame"].asInt();
		EXPECT(waited == totals["empty"].asInt() * click);
		EXPECT(totals["pauses"].asInt() == 1);
	}
}

/* With the budget off the network's own pauses are all that is left. */
void TestWithoutABudget()
{
	for (const char* mode : {"off", "count"}) {
		Game game({{"command_budget", mode}});
		SetBase();
		world.wind = static_cast<float>(ActionKind::STOP);
		for (int frame = 0; frame < 300; ++frame) {
			++world.frame;
			UpdateGovernor(AI, world.frame);
			game.Tell(EVENT_UPDATE, SUpdateEvent{world.frame});
		}
		EXPECT(std::ssize(world.commands) > 100 * 5 / 2);
	}
}

/* BARb's managers keep running into the governor: nothing of theirs gets out. */
void TestBarbIsKeptBack()
{
	Game game;
	SetBase();
	float place[] = {1.f, 2.f, 3.f};
	SMoveUnitCommand move{COM, -1, 0, INT_MAX, place};
	EXPECT(game.barb->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_MOVE, &move) == 0);
	EXPECT(world.commands.empty() && game.Throttled().Held() == 0);
	EXPECT(game.Total().withdrawn == 1 && game.Total().deferred == 0 && game.Total().actions == 0);
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_unified_pace scripted.json\n");
		return 2;
	}
	return Run(argv[1],
		{TestABurst, TestPingsSpend, TestARowIsOneClick, TestBlockedTries, TestAlertDoesNotExtendRetry, TestWithoutABudget,
			TestBarbIsKeptBack});
}
