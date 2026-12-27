/* Position samples as written by the state export. GPL-2.0-or-later. */
#ifndef REASON8_CONTROL_INPUTS_H
#define REASON8_CONTROL_INPUTS_H

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <unordered_map>

namespace reason8::control {

/* The state export writes a position line every POSITION_FRAMES, except on a
 * snapshot frame (reason8_state_export.lua): no position at a multiple of 150. */
constexpr int POSITION_LINE_FRAMES = 30;
constexpr int SNAPSHOT_LINE_FRAMES = 150;
constexpr int NO_FRAME = std::numeric_limits<int>::min();

inline bool IsPositionLineFrame(int frame)
{
	return frame > 0 && frame % POSITION_LINE_FRAMES == 0 && frame % SNAPSHOT_LINE_FRAMES != 0;
}

/* A position line of the state export: the place as the export writes it
 * (whole map units, truncated). */
struct Sample {
	int frame = NO_FRAME;
	float x = 0.f;
	float z = 0.f;
};
/* The export's place of a unit: whole map units, as its `%d` writes them. */
inline float ExportPlace(float value)
{
	return std::trunc(value);
}

/* The export's health percent: floor(100 * health / max), 0 for less. */
inline int ExportHealth(float health, float maxHealth)
{
	if (!(maxHealth > 0.f) || !std::isfinite(health) || !std::isfinite(maxHealth) || !(health > 0.f)) {
		return 0;
	}
	const double healthPercent = std::floor(100. * static_cast<double>(health) / static_cast<double>(maxHealth));
	if (!std::isfinite(healthPercent) || healthPercent <= 0.) {
		return 0;
	}
	if (healthPercent >= static_cast<double>(std::numeric_limits<int>::max())) {
		return std::numeric_limits<int>::max();
	}
	return static_cast<int>(healthPercent);
}

/* The last few position lines of each unit. */
class PositionLog {
public:
	void Add(int unitId, int frame, float x, float z)
	{
		std::deque<Sample>& samples = units[unitId];
		samples.push_back({frame, x, z});
		while (samples.size() > KEPT) {
			samples.pop_front();
		}
	}

	/* The last line before `frame`, null for none. */
	const Sample* Before(int unitId, int frame) const { return Between(unitId, 0, frame); }

	/* The last line from `fromFrame` on and before `untilFrame`, null for none. */
	const Sample* Between(int unitId, int fromFrame, int untilFrame) const
	{
		const auto found = units.find(unitId);
		if (found == units.end()) {
			return nullptr;
		}
		for (auto sample = found->second.rbegin(); sample != found->second.rend(); ++sample) {
			if (sample->frame < untilFrame) {
				return sample->frame >= fromFrame ? &*sample : nullptr;
			}
		}
		return nullptr;
	}

	void Forget(int unitId) { units.erase(unitId); }

private:
	// enough for the line one second before the last, across a snapshot's gap
	static constexpr std::size_t KEPT = 4;
	std::unordered_map<int, std::deque<Sample>> units;
};

}  // namespace reason8::control

#endif  // REASON8_CONTROL_INPUTS_H
