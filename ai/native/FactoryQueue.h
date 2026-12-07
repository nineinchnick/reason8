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
 * would cut the production players' clicks start. A player's visit to a
 * factory (the orders of one player to one factory, touches less than 10 s
 * apart) is one batch, as a builder's drag or queue is: the policy's stop
 * head says when it ends, and each order of the batch draws its own unit,
 * units and repeat. 29% of players' visits to an idle factory queue more than
 * one unit type. Repeat is one setting of the factory, the one after the
 * batch's last order (BatchRepeat).
 *
 * A busy factory, and one on repeat never goes idle, is not decided for until
 * its queue is done. Players come back to it anyway, to add units, take some
 * off or switch repeat off; a policy with the factory visits' heads learned
 * when and what (reason8/policy/factory_visits.py). Every poll's frames after
 * the bot's last order to a busy factory (FactoryVisits), the bot asks it: it
 * reads the queue as the samples have it (QueueSlots), draws whether to come
 * back now, then what to take off each slot (RemoveClicks), whether the
 * factory is on repeat after the visit, and whether to queue a unit there as
 * an idle factory's decision does. A policy without
 * those heads never comes back to a busy factory. */

#ifndef REASON8_FACTORY_QUEUE_H
#define REASON8_FACTORY_QUEUE_H

#include "FactoryCounts.h"
#include "OwnOrders.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

/* The option of a click that takes units off a factory's queue instead of
 * queueing them: the engine's RIGHT_MOUSE_KEY. */
constexpr short FACTORY_REMOVE = 16;

/* What one factory decision queues. */
struct QueueChoice {
	int bucket = 0;                 // the bucket of Quantity drawn
	int units = 1;                  // the units it queues
	float bucketProbability = 1.f;  // the policy's probability of the bucket
	bool repeat = false;            // whether the factory is on repeat after it
	float repeatProbability = 0.f;  // the policy's probability of repeat
};

/* One class drawn from `logits` (the first `classes`) with the uniform number
 * `draw` in [0, 1), in proportion to its probability; its probability in
 * `probability`. Broken outputs give the first class with probability 0, not
 * the last that every comparison leaves. */
inline int DrawClass(const std::vector<float>& logits, std::size_t classes, float draw, float& probability)
{
	classes = std::min(classes, logits.size());
	probability = 0.f;
	if (classes == 0) {
		return 0;
	}
	const float largest = *std::max_element(logits.begin(), logits.begin() + classes);
	std::vector<double> weights(classes);
	double total = 0.0;
	for (std::size_t index = 0; index < classes; ++index) {
		weights[index] = std::exp(static_cast<double>(logits[index] - largest));
		total += weights[index];
	}
	if (!std::isfinite(total)) {
		return 0;
	}
	int chosen = static_cast<int>(classes) - 1;  // what rounding leaves past the last
	double cumulative = 0.0;
	for (std::size_t index = 0; index < classes; ++index) {
		cumulative += weights[index] / total;
		if (draw < cumulative) {
			chosen = static_cast<int>(index);
			break;
		}
	}
	probability = static_cast<float>(weights[chosen] / total);
	return chosen;
}

/* The probability of a yes/no head's logit; 0 for a broken one. */
inline float YesProbability(float logit)
{
	return std::isfinite(logit) ? 1.f / (1.f + std::exp(-logit)) : 0.f;
}

/* The queue drawn from the logits of Quantity, one per bucket of `units`, and
 * of Repeat, with the uniform numbers `quantityDraw` and `repeatDraw` in
 * [0, 1): each in proportion to its probability. */
inline QueueChoice ChooseQueue(const std::vector<float>& quantityLogits, float repeatLogit, const std::vector<int>& units,
	float quantityDraw, float repeatDraw)
{
	QueueChoice choice;
	const std::size_t buckets = std::min(quantityLogits.size(), units.size());
	if (buckets > 0) {
		// broken outputs: the smallest queue
		choice.bucket = DrawClass(quantityLogits, buckets, quantityDraw, choice.bucketProbability);
		choice.units = std::max(1, units[choice.bucket]);
	}
	choice.repeatProbability = YesProbability(repeatLogit);
	choice.repeat = repeatDraw < choice.repeatProbability;
	return choice;
}

/* Makes `order`, a factory's build order, queue `choice`: its units and its
 * repeat setting. */
inline void SetFactoryQueue(OwnOrder& order, const QueueChoice& choice)
{
	order.factoryQueue = true;
	order.units = choice.units;
	order.repeat = choice.repeat ? 1 : 0;
}

/* The repeat setting a factory's batch leaves, `first` and the orders queued
 * after it: the last order's drawn repeat (1 on, 0 off), as the samples'
 * repeat of an order is the factory's setting after it; -1 when no order of
 * the batch drew one (a policy without the factory queue's heads). The batch
 * switches repeat once, in the frame of its clicks, and only to this. */
inline int BatchRepeat(const OwnOrder& first, const std::vector<OwnOrder>& batch)
{
	for (auto order = batch.rbegin(); order != batch.rend(); ++order) {
		if (order->factoryQueue && order->repeat >= 0) {
			return order->repeat;
		}
	}
	return first.factoryQueue ? first.repeat : -1;
}

/* One slot of a factory's queue as the policy reads it: a unit type and its
 * units. */
struct QueueSlot {
	int defId = -1;
	int units = 0;
};

/* A factory's queue as the samples have it (factory_visits.play_back,
 * folded), from the ids of the engine's commands of the factory, front first
 * (a build command's id is minus the unit's def id; other commands, such as
 * the stops a removal leaves, are skipped): the unit under construction
 * (`building`, the front) left out, or moved to the back on repeat, as the
 * replays' queue takes it off when it starts; then folded by unit type in the
 * order each type first comes, at most `slots` of them. */
inline std::vector<QueueSlot> QueueSlots(const std::vector<int>& commandIds, bool building, bool repeat, int slots)
{
	std::vector<int> units;
	for (int id : commandIds) {
		if (id < 0) {
			units.push_back(-id);
		}
	}
	if (building && !units.empty()) {
		const int front = units.front();
		units.erase(units.begin());
		if (repeat) {
			units.push_back(front);
		}
	}
	std::vector<QueueSlot> found;
	for (int defId : units) {
		const auto same = std::find_if(found.begin(), found.end(), [defId](const QueueSlot& slot) { return slot.defId == defId; });
		if (same != found.end()) {
			++same->units;
		} else {
			found.push_back({defId, 1});
		}
	}
	if (static_cast<int>(found.size()) > slots) {
		found.resize(std::max(slots, 0));
	}
	return found;
}

/* Whether a factory is busy as the samples have it: its queue without the
 * unit under construction (QueueSlots) has a unit. A factory building its
 * last unit is not, unless it is on repeat. */
inline bool QueueBusy(const std::vector<int>& commandIds, bool building, bool repeat)
{
	return !QueueSlots(commandIds, building, repeat, 1).empty();
}

/* The units a class of Remove takes off a slot of `slotUnits` units:
 * `classUnits` of them (RemoveUnits), every one for REMOVE_EVERY (-1), never
 * more than the slot has. */
inline int UnitsTakenOff(int classUnits, int slotUnits)
{
	return classUnits < 0 ? slotUnits : std::clamp(classUnits, 0, slotUnits);
}

/* The clicks that take `units` units of a type off a factory's queue, from
 * its back, as a player right-clicks them: the clicks that queue as many
 * (FactoryClicks), each with FACTORY_REMOVE. */
inline std::vector<short> RemoveClicks(int units)
{
	std::vector<short> clicks = FactoryClicks(units);
	for (short& click : clicks) {
		click = static_cast<short>(click | FACTORY_REMOVE);
	}
	return clicks;
}

/* When to ask each of the team's busy factories whether to come back to it:
 * every `pollFrames` after the bot's last order to it (an order, a removal or
 * a repeat switched), as the samples' polls are; the seconds since that order
 * are an input of the policy. */
class FactoryVisits {
public:
	explicit FactoryVisits(int pollFrames = 0) : pollFrames(pollFrames) {}

	/* The bot gave `factoryId` an order at `frame`: the polls count from it. */
	void Ordered(int factoryId, int frame)
	{
		Factory& factory = factories[factoryId];
		factory.lastOrder = frame;
		factory.nextPoll = pollFrames > 0 ? frame + pollFrames : -1;
	}

	/* Seconds since the bot's last order to `factoryId` at `frame`; -1 for none. */
	float Since(int factoryId, int frame) const
	{
		const auto found = factories.find(factoryId);
		if (found == factories.end() || found->second.lastOrder < 0) {
			return -1.f;
		}
		return (frame - found->second.lastOrder) / 30.f;
	}

	/* The factories whose poll is due at `frame`, in the order of their ids. */
	std::vector<int> Due(int frame) const
	{
		std::vector<int> due;
		for (const auto& [factoryId, factory] : factories) {
			if (factory.nextPoll >= 0 && frame >= factory.nextPoll) {
				due.push_back(factoryId);
			}
		}
		std::sort(due.begin(), due.end());
		return due;
	}

	/* `factoryId` was polled at `frame`: when it is next, if it is still busy;
	 * an idle one is decided for as such, and not polled until its next order. */
	void Polled(int factoryId, int frame, bool busy)
	{
		const auto found = factories.find(factoryId);
		if (found != factories.end()) {
			found->second.nextPoll = busy && pollFrames > 0 ? frame + pollFrames : -1;
		}
	}

	/* The id is another unit's now, or the factory left the team. */
	void Forget(int factoryId) { factories.erase(factoryId); }

private:
	struct Factory {
		int lastOrder = -1;
		int nextPoll = -1;
	};
	int pollFrames;
	std::unordered_map<int, Factory> factories;
};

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
