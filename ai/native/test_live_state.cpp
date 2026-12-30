/* What the library keeps of an AI for its scripts (LiveState.cpp), from the start of
 * a game to the AI's release. test.sh runs it when TEST_RECOIL_DIR names the engine's
 * sources.
 *
 * GPL-2.0-or-later. */

#include "LiveState.cpp"

#include <cstdio>

namespace {

int failures = 0;

#define EXPECT(condition)                                                        \
	do {                                                                         \
		if (!(condition)) {                                                      \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures;                                                          \
		}                                                                        \
	} while (false)

constexpr int AI = 7, TEAMMATE = 8;
constexpr int OWN_UNIT = 11, ENEMY_UNIT = 21;

SSkirmishAICallback engine{};
const char* reactionDelaysOption = nullptr;

/* What RegisterLiveState does besides telling the scripts. */
void StartGame(int skirmishAIId)
{
	reason8::states[skirmishAIId] = std::make_unique<reason8::LiveState>(skirmishAIId);
	reason8::contacts[skirmishAIId] = reason8::Contact();
}

void HitByTheEnemy(int skirmishAIId)
{
	const SUnitDamagedEvent hit{.unit = OWN_UNIT, .attacker = ENEMY_UNIT, .damage = 5.f, .dir_posF3 = nullptr,
		.weaponDefId = 1, .paralyzer = false};
	reason8::UnitDamaged(skirmishAIId, &hit);
}

void CheckAReleasedAiLeavesNothingBehind()
{
	StartGame(AI);
	StartGame(TEAMMATE);
	HitByTheEnemy(AI);
	HitByTheEnemy(TEAMMATE);
	EXPECT(reason8::contacts.at(AI).hit == "armpw by corak");

	reason8::ReleaseLiveState(AI);
	EXPECT(!reason8::states.contains(AI));
	EXPECT(!reason8::contacts.contains(AI));
	EXPECT(reason8::states.at(TEAMMATE)->FirstContactFrame() == 90);  // the other bot plays on

	reason8::ReleaseLiveState(AI);  // one that never started, or a second time
	reason8::ReleaseLiveState(TEAMMATE);
	EXPECT(reason8::states.empty() && reason8::contacts.empty());
}

void CheckReactionDelaysOption()
{
	StartGame(AI);

	reactionDelaysOption = nullptr;
	EXPECT(reason8::states.at(AI)->ReactionDelays());
	reactionDelaysOption = "";
	EXPECT(reason8::states.at(AI)->ReactionDelays());
	reactionDelaysOption = "on";
	EXPECT(reason8::states.at(AI)->ReactionDelays());
	reactionDelaysOption = "off";
	EXPECT(!reason8::states.at(AI)->ReactionDelays());
	reactionDelaysOption = "maybe";
	EXPECT(reason8::states.at(AI)->ReactionDelays());

	reason8::ReleaseLiveState(AI);
}

}  // namespace

namespace reason8 {

const SSkirmishAICallback* EngineCallback(int) { return &engine; }

}  // namespace reason8

int main()
{
	engine.Game_getCurrentFrame = [](int) { return 90; };
	engine.Game_getMyAllyTeam = [](int) { return 0; };
	engine.SkirmishAI_OptionValues_getValueByKey = [](int, const char* key) -> const char* {
		return std::strcmp(key, "reaction_delays") == 0 ? reactionDelaysOption : nullptr;
	};
	engine.Unit_getAllyTeam = [](int, int unit) { return unit == OWN_UNIT ? 0 : 1; };
	engine.Unit_getDef = [](int, int unit) { return unit; };
	engine.UnitDef_getName = [](int, int def) { return def == OWN_UNIT ? "armpw" : "corak"; };
	CheckAReleasedAiLeavesNothingBehind();
	CheckReactionDelaysOption();
	if (failures > 0) {
		std::fprintf(stderr, "test_live_state: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_live_state: all checks passed");
	return 0;
}
