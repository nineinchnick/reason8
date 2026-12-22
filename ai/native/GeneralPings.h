/* Learned team pings for the army general: evaluating per-cell ping logits,
 * choosing the strongest candidate above its threshold, and enforcing the
 * per-bot 20-minute cap and bot/team burst token buckets. Nothing here needs
 * the engine: GeneralController.cpp wires it to live play and
 * test_army_general.cpp tests every boundary. GPL-2.0-or-later. */

#ifndef REASON8_GENERAL_PINGS_H
#define REASON8_GENERAL_PINGS_H

#include "GeneralInputs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <span>

namespace reason8::general::learned_pings {

constexpr int KINDS = 3;
enum class Kind {
	need_help,
	enemy_weak,
	enemy_coming,
};

inline constexpr std::array<const char*, KINDS> KIND_NAMES = {"need_help", "enemy_weak", "enemy_coming"};
inline constexpr std::array<const char*, KINDS> LABELS = {
	"Bot: Need help",
	"Bot: Enemy weak here",
	"Bot: Enemy coming",
};
constexpr int CAP_WINDOW_FRAMES = 20 * 60 * SECOND;
constexpr int MAX_CAP = 1000;
constexpr int MAX_REFILL_FRAMES = CAP_WINDOW_FRAMES;

/* Calibrated defaults matching manifest.json (`tools/export_army_general.py`). */
struct Config {
	std::array<float, KINDS> thresholds = {0.50f, 0.60f, 0.80f};
	int botCap20m = 12;
	int botBucketCap = 3;
	int botRefillFrames = 100 * SECOND;
	int teamBucketCap = 6;
	int teamRefillFrames = 15 * SECOND;

	bool Valid() const
	{
		if (botCap20m <= 0 || botCap20m > MAX_CAP || botBucketCap <= 0 || botBucketCap > MAX_CAP
			|| botRefillFrames <= 0 || botRefillFrames > MAX_REFILL_FRAMES || teamBucketCap <= 0
			|| teamBucketCap > MAX_CAP || teamRefillFrames <= 0 || teamRefillFrames > MAX_REFILL_FRAMES) {
			return false;
		}
		for (const float threshold : thresholds) {
			if (!std::isfinite(threshold) || threshold < 0.5f || threshold >= 1.f) {
				return false;
			}
		}
		return true;
	}
};

enum class Limit {
	allowed,
	off,
	below_threshold,
	bot_cap,
	bot_bucket,
	team_bucket,
};

constexpr const char* LimitName(Limit limit)
{
	switch (limit) {
		case Limit::allowed:
			return "allowed";
		case Limit::off:
			return "off";
		case Limit::below_threshold:
			return "below_threshold";
		case Limit::bot_cap:
			return "bot_cap";
		case Limit::bot_bucket:
			return "bot_bucket";
		case Limit::team_bucket:
			return "team_bucket";
	}
	return "unknown";
}

struct Evaluation {
	std::array<float, KINDS> maxProb = {0.f, 0.f, 0.f};
	std::array<int, KINDS> maxCell = {-1, -1, -1};
	int chosenKind = -1;
	int chosenCell = -1;
	float chosenProb = 0.f;
};

inline bool ValidLogits(std::span<const float> logits, std::span<const std::uint8_t> onMap)
{
	if (logits.size() != static_cast<std::size_t>(KINDS * CELLS)
		|| onMap.size() != static_cast<std::size_t>(CELLS)) {
		return false;
	}
	for (int kind = 0; kind < KINDS; ++kind) {
		for (int cell = 0; cell < CELLS; ++cell) {
			if (onMap[static_cast<std::size_t>(cell)] == 0) {
				continue;
			}
			if (!std::isfinite(logits[static_cast<std::size_t>(kind * CELLS + cell)])) {
				return false;
			}
		}
	}
	return true;
}

inline float Sigmoid(float logit)
{
	if (logit >= 0.f) {
		return 1.f / (1.f + std::exp(-logit));
	}
	const float expValue = std::exp(logit);
	return expValue / (1.f + expValue);
}

/* Best on-map cell per kind and the qualifying kind with the largest margin
 * above its threshold (ties broken by lower kind index: need_help, then
 * enemy_weak, then enemy_coming; cell ties broken by lower cell index). */
inline Evaluation Evaluate(
	std::span<const float> logits, std::span<const std::uint8_t> onMap, const Config& config)
{
	Evaluation found;
	if (!ValidLogits(logits, onMap)) {
		return found;
	}
	float bestMargin = -1.f;
	for (int kind = 0; kind < KINDS; ++kind) {
		float bestProb = -1.f;
		int bestCell = -1;
		for (int cell = 0; cell < CELLS; ++cell) {
			if (onMap[static_cast<std::size_t>(cell)] == 0) {
				continue;
			}
			const float prob = Sigmoid(logits[static_cast<std::size_t>(kind * CELLS + cell)]);
			if (prob > bestProb) {
				bestProb = prob;
				bestCell = cell;
			}
		}
		if (bestCell < 0) {
			continue;
		}
		found.maxProb[static_cast<std::size_t>(kind)] = bestProb;
		found.maxCell[static_cast<std::size_t>(kind)] = bestCell;
		const float threshold = config.thresholds[static_cast<std::size_t>(kind)];
		const float margin = bestProb - threshold;
		if (bestProb >= threshold && margin > bestMargin) {
			bestMargin = margin;
			found.chosenKind = kind;
			found.chosenCell = bestCell;
			found.chosenProb = bestProb;
		}
	}
	return found;
}

/* Per-bot rolling 20-minute cap and exact integer frame-credit burst bucket.
 * Each elapsed frame adds 1 credit up to `botBucketCap * botRefillFrames`, and
 * each send spends `botRefillFrames`. `Check` inspects both limits without
 * spending credit so a team-level rejection costs the bot nothing; call
 * `Consume` once the team limiter also accepts. */
class BotLimiter {
public:
	Limit Check(int frame, const Config& config)
	{
		Sync(frame, config);
		if (static_cast<int>(sentFrames.size()) >= config.botCap20m) {
			return Limit::bot_cap;
		}
		if (credit < static_cast<std::int64_t>(config.botRefillFrames)) {
			return Limit::bot_bucket;
		}
		return Limit::allowed;
	}

	void Consume(int frame, const Config& config)
	{
		Sync(frame, config);
		const std::int64_t cost = static_cast<std::int64_t>(config.botRefillFrames);
		credit = std::max<std::int64_t>(0, credit - cost);
		sentFrames.push_back(frame);
	}

private:
	void Sync(int frame, const Config& config)
	{
		const std::int64_t capacity =
			static_cast<std::int64_t>(config.botBucketCap) * static_cast<std::int64_t>(config.botRefillFrames);
		if (!initialized || frame < lastFrame) {
			initialized = true;
			credit = capacity;
			lastFrame = 0;
			sentFrames.clear();
		}
		if (frame > lastFrame) {
			const std::int64_t elapsed = static_cast<std::int64_t>(frame) - static_cast<std::int64_t>(lastFrame);
			credit = std::min(capacity, credit + elapsed);
			lastFrame = frame;
		}
		while (!sentFrames.empty() && frame - sentFrames.front() >= CAP_WINDOW_FRAMES) {
			sentFrames.pop_front();
		}
	}

	bool initialized = false;
	std::int64_t credit = 0;
	int lastFrame = 0;
	std::deque<int> sentFrames;
};

/* Shared ally-team exact integer frame-credit burst bucket across bots in one process. */
class TeamLimiter {
public:
	bool TryConsume(int frame, const Config& config)
	{
		const std::int64_t cost = static_cast<std::int64_t>(config.teamRefillFrames);
		const std::int64_t capacity = static_cast<std::int64_t>(config.teamBucketCap) * cost;
		if (!initialized || frame < lastFrame) {
			initialized = true;
			credit = capacity;
			lastFrame = 0;
		}
		if (frame > lastFrame) {
			const std::int64_t elapsed = static_cast<std::int64_t>(frame) - static_cast<std::int64_t>(lastFrame);
			credit = std::min(capacity, credit + elapsed);
			lastFrame = frame;
		}
		if (credit < cost) {
			return false;
		}
		credit -= cost;
		return true;
	}

private:
	bool initialized = false;
	std::int64_t credit = 0;
	int lastFrame = 0;
};

}  // namespace reason8::general::learned_pings

#endif  // REASON8_GENERAL_PINGS_H
