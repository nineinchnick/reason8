/* Reason8 unified player: how strong and how fast the player is (ADR 0004). The one
 * place for these numbers in the library: the skill bands with their caps, and which
 * of them is played by default. The network's manifest can name another
 * (UnifiedManifest.h), and the governor keeps BARb and the other models within the
 * default band. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_DIFFICULTY_H
#define REASON8_UNIFIED_DIFFICULTY_H

#include "Budget.h"

#include <algorithm>
#include <string_view>
#include <vector>

namespace reason8::unified {

struct Difficulty {
	std::string_view name;
	std::string_view band;  // as ADR 0004, the event file and reason8/bot/budget.py name it
	float skillInput;       // the skill rating the network is told it plays at
	// most actions in any window of that length
	int capPerSecond;
	int capPer10Seconds;
	int capPerMinuteOpening;  // in the first two minutes
	int capPerMinute;
	int capPer5Minutes;
	/* What a habitual click costs of the caps above, as a share of a click. The caps
	 * hold for every click today, so only the full cost is accepted. */
	float routineAttentionCost = 1.f;
	/* How the pauses, the camera's places and a new try after a blocked gesture are
	 * drawn: 1 as often as the network says, lower keeps closer to its first choice. */
	float samplingTemperature = 0.85f;

	bool operator==(const Difficulty&) const = default;
};

/* ADR 0004's table; raise BUDGET_REVISION (Budget.h) when a cap changes. The skill told
 * to the network is the middle of its band. */
inline constexpr Difficulty DIFFICULTIES[] = {
	{"band_below_10", "below 10", 5.f, 3, 12, 8, 18, 78},
	{"band_10_20", "10-20", 15.f, 6, 28, 19, 45, 205},
	{"band_20_30", "20-30", 25.f, 6, 32, 22, 58, 273},
	{"band_30_40", "30-40", 35.f, 8, 33, 27, 68, 318},
	{"band_40_up", "40 and up", 45.f, 9, 38, 29, 79, 371},
};

/* The band of that name; nullptr for one that ADR 0004 does not have. */
constexpr const Difficulty* FindDifficulty(std::string_view name)
{
	const auto* found = std::ranges::find(DIFFICULTIES, name, &Difficulty::name);
	return found == std::ranges::end(DIFFICULTIES) ? nullptr : found;
}

inline constexpr Difficulty DEFAULT_DIFFICULTY = *FindDifficulty("band_30_40");

inline std::vector<Window> WindowsOf(const Difficulty& difficulty)
{
	return {
		{1 * FRAMES_PER_SECOND, difficulty.capPerSecond, 0},
		{10 * FRAMES_PER_SECOND, difficulty.capPer10Seconds, 0},
		{FRAMES_PER_MINUTE, difficulty.capPerMinuteOpening, 2 * FRAMES_PER_MINUTE},
		{FRAMES_PER_MINUTE, difficulty.capPerMinute, 0},
		{5 * FRAMES_PER_MINUTE, difficulty.capPer5Minutes, 0},
	};
}

/* The frames between two clicks at the band's quickest: how soon a player tries again
 * after a click that did nothing. */
constexpr int FramesPerClick(const Difficulty& difficulty)
{
	return (FRAMES_PER_SECOND + difficulty.capPerSecond - 1) / difficulty.capPerSecond;
}

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_DIFFICULTY_H
