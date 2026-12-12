/* Governor with the real Recoil event and command structs, without a game.
 * Run separately from the engine-free tests, after a native build:
 *
 *   native=data/native/2026.09.03
 *   g++ -std=c++20 -I"$native/recoil/rts" -I"$native/recoil/AI/Skirmish/BARb/src" \
 *       ai/native/test_governor.cpp ai/native/Events.cpp -o /tmp/test_governor && /tmp/test_governor
 *
 * GPL-2.0-or-later. */

#include "Governor.cpp"  // inspect action frames without exposing the throttle to the AI

#include <cassert>
#include <tuple>

namespace {

using namespace reason8;
constexpr int AI = 3;
constexpr int TEAM = 8;
constexpr int LOST = 6;
constexpr int LIVE = 7;

int frame;
int rejection;
using Delivery = std::tuple<int, int, int>;  // frame, unit, topic
std::vector<Delivery> sent;
std::vector<Delivery> observed;

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Engine_Version_getNormal = [](int) { return REASON8_ENGINE_TAG; };
	engine.Game_getCurrentFrame = [](int) { return frame; };
	engine.SkirmishAI_getTeamId = [](int) { return TEAM; };
	engine.SkirmishAI_Info_getValueByKey = [](int, const char*) { return "Reason8"; };
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) {
		return std::strcmp(key, "command_budget") == 0 ? "defer" : "off";
	};
	engine.Log_log = [](int, const char*) {};
	engine.Unit_getDef = [](int, int) { return 1; };
	engine.UnitDef_isBuilder = [](int, int) { return true; };
	engine.UnitDef_getSpeed = [](int, int) { return 1.f; };
	engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
		const int unit = static_cast<SStopUnitCommand*>(data)->unitId;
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

void CheckLoss(int topic, const void* event, int error = 0)
{
	frame = 0;
	rejection = error;
	sent.clear();
	observed.clear();
	const auto engine = Engine();
	const auto* callback = InstallGovernor(AI, &engine);
	SetCommandObserver(AI, [](int when, int kind, const void* data) {
		observed.emplace_back(when, static_cast<const SStopUnitCommand*>(data)->unitId, kind);
	});
	const auto& total = governors.at(AI)->throttle->Total();
	auto stop = [&](int unit, short options = 0) {
		SStopUnitCommand command{};
		command.unitId = unit;
		command.groupId = -1;
		command.options = options;
		callback->Engine_handleCommand(AI, COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &command);
	};

	// Five distinct orders exhaust the opening burst. The one-second
	// window paces the last two, then the minute window sets frames 52 and 103.
	stop(1);
	stop(2, UNIT_COMMAND_OPTION_SHIFT_KEY);
	stop(3, UNIT_COMMAND_OPTION_ALT_KEY);
	stop(4, UNIT_COMMAND_OPTION_CONTROL_KEY);
	stop(5, UNIT_COMMAND_OPTION_RIGHT_MOUSE_KEY);
	AdvanceTo(6);
	assert((total.actionFrames == std::vector<int>{0, 0, 0, 2, 5}));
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

	AdvanceTo(103);
	assert(sent == observed && sent.size() == 7);
	assert((total.actionFrames == std::vector<int>{0, 0, 0, 2, 5, 52, 103}));
	assert(!GovernorHolds(AI, LOST) && !GovernorHolds(AI, LIVE));
	assert(total.dropped == 0 && total.collapsed == 0);
	assert(total.seen == total.sentAtOnce + total.sentLater + total.withdrawn);
	if (event != nullptr) {
		assert(sent[5] == Delivery(52, LIVE, COMMAND_UNIT_STOP));
		assert(sent[6] == Delivery(103, LOST, COMMAND_UNIT_STOP));
		assert(total.withdrawn == (topic == EVENT_UNIT_CREATED ? 2 : 3) && total.failed == 0);
	} else {
		// With no loss notification, even a rejected dispatch stays charged.
		assert(sent[5] == Delivery(52, LOST, COMMAND_UNIT_WAIT));
		assert(sent[6] == Delivery(103, LIVE, COMMAND_UNIT_STOP));
		assert(total.withdrawn == 0 && total.failed == 1);
	}
	// With room to spend, a cleanup must still never reach the engine.
	AdvanceTo(160);
	const SUnitDestroyedEvent death{LIVE, -1, -1};
	GovernorUnitEvent(AI, EVENT_UNIT_DESTROYED, &death);
	const long withdrawn = total.withdrawn;
	stop(LIVE);
	assert(total.withdrawn == withdrawn + 1 && total.actions == 7 && sent.size() == 7);
	assert(!GovernorHolds(AI, LIVE));
	const SUnitCapturedEvent returned{LIVE, 2, TEAM};
	GovernorUnitEvent(AI, EVENT_UNIT_CAPTURED, &returned);
	stop(LIVE);
	assert(total.actions == 8 && sent.back() == Delivery(160, LIVE, COMMAND_UNIT_STOP));
	ReleaseGovernor(AI);
}

}  // namespace

int main()
{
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
