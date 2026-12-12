/* Reason8 timing: how long the library's decisions take, kept in a fixed
 * amount of memory for the whole game, without the engine. GPL-2.0-or-later. */

#ifndef REASON8_TIMING_H
#define REASON8_TIMING_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace reason8 {

/* A distribution of times in milliseconds: counts in buckets that grow by 5%
 * from 0.01 ms (up to about 6 minutes; longer ones go into the last), and the
 * largest time exactly. A quantile is read as its bucket's upper end, within
 * 5% of the time. */
class TimeHistogram {
public:
	static constexpr double SMALLEST = 0.01;
	static constexpr double GROWTH = 1.05;
	static constexpr int BUCKETS = 360;

	void Add(double milliseconds)
	{
		const double time = std::isfinite(milliseconds) ? std::max<double>(milliseconds, 0) : 0.0;
		++counts[Bucket(time)];
		++total;
		largest = std::max(largest, time);
	}

	/* The time `share` of the times are at or below (0.5: the median). */
	double Quantile(double share) const
	{
		if (total == 0) {
			return 0.0;
		}
		const std::uint64_t wanted = static_cast<std::uint64_t>(std::ceil(std::clamp<double>(share, 0, 1) * total));
		std::uint64_t seen = 0;
		for (int bucket = 0; bucket < BUCKETS; ++bucket) {
			seen += counts[bucket];
			if (seen >= std::max<std::uint64_t>(wanted, 1)) {
				return std::min(UpperEnd(bucket), largest);
			}
		}
		return largest;
	}

	double Largest() const { return largest; }
	std::uint64_t Count() const { return total; }

private:
	static int Bucket(double time)
	{
		if (time <= SMALLEST) {
			return 0;
		}
		const int bucket = static_cast<int>(std::ceil(std::log(time / SMALLEST) / std::log(GROWTH)));
		return std::clamp(bucket, 0, BUCKETS - 1);
	}

	static double UpperEnd(int bucket) { return SMALLEST * std::pow(GROWTH, bucket); }

	std::array<std::uint64_t, BUCKETS> counts{};
	std::uint64_t total = 0;
	double largest = 0.0;
};

/* A report can fall between two decisions in one frame. Include the
 * running sum in the report, but keep accumulating until the frame changes. */
class DecisionFrameTimes {
public:
	void Add(int frame, double milliseconds)
	{
		if (current != frame) {
			if (current) {
				completed.Add(elapsed);
			}
			current = frame;
			elapsed = 0.0;
		}
		elapsed += milliseconds;
	}

	TimeHistogram Snapshot() const
	{
		TimeHistogram result = completed;
		if (current) {
			result.Add(elapsed);
		}
		return result;
	}

private:
	TimeHistogram completed;
	std::optional<int> current;
	double elapsed = 0.0;
};

}  // namespace reason8

#endif  // REASON8_TIMING_H
