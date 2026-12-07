/* Reason8 factory queue: what a factory's decision queues when the policy
 * has the factory queue's heads, without the engine. GPL-2.0-or-later.
 *
 * A player's click in a factory queues one unit, 5 with shift, 20 with ctrl,
 * and quick clicks add up; a factory on repeat cycles its queue. The policy
 * learned both from players' clicks (reason8/policy/factory_queue.py): for the
 * unit it chose, how many units in one of a few buckets (Quantity) and
 * whether the factory is on repeat after it (Repeat). The bot draws both in
 * proportion to their probabilities, without the threshold of the answer's
 * draw: the large buckets are few of the clicks but most of the units, and
 * repeat is on after a fifth to a third of players' clicks, so a threshold
 * would cut the production players' clicks start. One decision gives one
 * order, as 99.4% of players' factory batches have one.
 *
 * A factory on repeat never goes idle, so it would never be decided for
 * again. Players come back to a repeating factory after a median of 87 s
 * between their bursts of clicks (REPEAT_RETURN_FRAMES): then the bot
 * switches repeat off, the factory finishes its queue and is decided for when
 * it goes idle. Nothing under construction is lost and the queue never grows
 * past one decision's. Players instead add a unit to the cycle when they come
 * back; that needs the factory's queue as an input of the policy, which it
 * does not have. */

#ifndef REASON8_FACTORY_QUEUE_H
#define REASON8_FACTORY_QUEUE_H

#include "OwnOrders.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

/* Players' median time between their bursts of clicks on a factory on repeat
 * (more than 10 s apart, the validation games of the decision table): when
 * the bot switches off the repeat it set, so that the factory is decided for
 * again once its queue is done. */
constexpr int REPEAT_RETURN_FRAMES = 87 * 30;

/* What one factory decision queues. */
struct QueueChoice {
	int bucket = 0;                 // the bucket of Quantity drawn
	int units = 1;                  // the units it queues
	float bucketProbability = 1.f;  // the policy's probability of the bucket
	bool repeat = false;            // whether the factory is on repeat after it
	float repeatProbability = 0.f;  // the policy's probability of repeat
};

/* The queue drawn from the logits of Quantity, one per bucket of `units`, and
 * of Repeat, with the uniform numbers `quantityDraw` and `repeatDraw` in
 * [0, 1): each in proportion to its probability. */
inline QueueChoice ChooseQueue(const std::vector<float>& quantityLogits, float repeatLogit, const std::vector<int>& units,
	float quantityDraw, float repeatDraw)
{
	QueueChoice choice;
	const std::size_t buckets = std::min(quantityLogits.size(), units.size());
	if (buckets > 0) {
		const float largest = *std::max_element(quantityLogits.begin(), quantityLogits.begin() + buckets);
		std::vector<double> weights(buckets);
		double total = 0.0;
		for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
			weights[bucket] = std::exp(static_cast<double>(quantityLogits[bucket] - largest));
			total += weights[bucket];
		}
		double cumulative = 0.0;
		choice.bucket = static_cast<int>(buckets) - 1;  // what rounding leaves past the last
		for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
			cumulative += weights[bucket] / total;
			if (quantityDraw < cumulative) {
				choice.bucket = static_cast<int>(bucket);
				break;
			}
		}
		if (!std::isfinite(total)) {
			choice.bucket = 0;  // broken outputs: the smallest queue, not the last bucket every comparison leaves
		}
		choice.units = std::max(1, units[choice.bucket]);
		choice.bucketProbability = std::isfinite(total) ? static_cast<float>(weights[choice.bucket] / total) : 0.f;
	}
	choice.repeatProbability = std::isfinite(repeatLogit) ? 1.f / (1.f + std::exp(-repeatLogit)) : 0.f;
	choice.repeat = repeatDraw < choice.repeatProbability;
	return choice;
}

/* Makes `order`, a factory's build order, queue `choice`: its units, its
 * repeat setting, and the frame at which a repeat it sets is switched off. */
inline void SetFactoryQueue(OwnOrder& order, const QueueChoice& choice)
{
	order.factoryQueue = true;
	order.units = choice.units;
	order.repeat = choice.repeat ? 1 : 0;
	order.repeatOffFrame = choice.repeat ? order.givenFrame + REPEAT_RETURN_FRAMES : -1;
}

/* Whether the repeat `order` set is to be switched off at `frame`: once
 * REPEAT_RETURN_FRAMES after the order, and again every REPEAT_RETURN_FRAMES
 * while it lasts (SwitchedOff), as the engine tells an AI no unit's setting
 * and the governor may drop a command it holds. */
inline bool RepeatOffDue(const OwnOrder& order, int frame)
{
	return order.factoryQueue && order.repeat == 1 && order.repeatOffFrame >= 0 && frame >= order.repeatOffFrame;
}

/* `order`'s repeat switched off at `frame`: when it is due again. */
inline void SwitchedOff(OwnOrder& order, int frame)
{
	order.repeatOffFrame = frame + REPEAT_RETURN_FRAMES;
}

/* The repeat setting of each of the team's factories, as the bot last set it:
 * the engine tells an AI no unit's setting. Off for a factory it never set:
 * BARb switches a factory's repeat off when it is finished. */
class FactoryRepeats {
public:
	bool On(int factoryId) const
	{
		const auto found = on.find(factoryId);
		return found != on.end() && found->second;
	}

	/* Whether `factoryId` needs a command to be on repeat (`wanted`) or off. */
	bool MustChange(int factoryId, bool wanted) const { return On(factoryId) != wanted; }

	void Set(int factoryId, bool repeat)
	{
		if (repeat) {
			on[factoryId] = true;
		} else {
			on.erase(factoryId);
		}
	}

	/* The id is another unit's now, or the factory left the team. */
	void Forget(int factoryId) { on.erase(factoryId); }

private:
	std::unordered_map<int, bool> on;
};

}  // namespace reason8

#endif  // REASON8_FACTORY_QUEUE_H
