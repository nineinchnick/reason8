/* Reason8 unified player: the player network's answers read as one gesture of the
 * player: when it comes, where the camera goes, which units are selected and what
 * they are told (ADR 0006). The pause and the camera are drawn among the answers;
 * the rest takes the likeliest, as the network's later answers build on that one,
 * until a gesture turns out to be impossible (DrawAnswers).
 * Knows nothing of the engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_DECISION_H
#define REASON8_UNIFIED_DECISION_H

#include "UnifiedContract.h"
#include "UnifiedState.h"
#include "UnifiedView.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <unordered_set>
#include <vector>

namespace reason8::unified {

using Random = std::mt19937;

/* The network gives an answer that is not possible a score of -10000. */
constexpr float RULED_OUT = -10000.f;
constexpr float IMPOSSIBLE = -5000.f;  // no possible answer scores this low

struct Decision {
	ActionKind action = ActionKind::OTHER_SPECIAL;
	bool shift = false;
	bool keepsSelection = false;
	int chosenBuiltId = 0;  // vocabulary id sampled for BUILD_STRUCTURE / BUILD_DRAG / PRODUCE_UNIT (0 = argmax)
	std::vector<int> units;  // selected, none for a map ping
	Point point;
	Point secondPoint;
	float radius = 0.f;
	float logRadius = 0.f;        // of thousands of map units
	std::vector<Target> targets;  // the likeliest first
};

inline std::size_t Likeliest(std::span<const float> scores)
{
	return static_cast<std::size_t>(std::ranges::max_element(scores) - scores.begin());
}

/* Each score's probability. A `temperature` under 1 favours the likeliest. */
inline std::vector<double> Probabilities(std::span<const float> scores, float temperature)
{
	std::vector<double> shares;
	const double largest = scores[Likeliest(scores)];
	for (float score : scores) {
		shares.push_back(std::exp((score - largest) / temperature));
	}
	const double total = std::accumulate(shares.begin(), shares.end(), 0.0);
	for (double& share : shares) {
		share /= total;
	}
	return shares;
}

/* The frames from the last gesture to the next, drawn from the network's buckets
 * among the pauses longer than the `waited` frames already gone by. Within a bucket
 * every frame is as likely; the last has no end, and is its first frame. */
inline int DrawPause(std::span<const float> scores, std::span<const int> edges, float temperature, int waited,
	Random& random)
{
	struct Frames {
		int first;
		int last;
	};
	std::vector<Frames> buckets;
	std::vector<double> weights = Probabilities(scores, temperature);
	for (std::size_t bucket = 0; bucket < scores.size(); ++bucket) {
		const int before = bucket == 0 ? 0 : edges[bucket - 1];
		const int last = bucket < edges.size() ? edges[bucket] : std::max(before, waited) + 1;
		const int first = std::max(before, waited) + 1;
		weights[bucket] *= bucket < edges.size() ? std::max(0, last - first + 1) / static_cast<double>(last - before) : 1.0;
		buckets.push_back({first, last});
	}
	const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
	if (total <= 0.0) {
		return waited + 1;
	}
	const Frames& frames = buckets[std::discrete_distribution<std::size_t>(weights.begin(), weights.end())(random)];
	return std::uniform_int_distribution(frames.first, frames.last)(random);
}

/* The camera's distance a bucket stands for: its middle, with the open buckets at the
 * ends taken as wide as their neighbours. */
inline float DistanceOf(std::size_t bucket, std::span<const float> edges)
{
	if (edges.size() < 2) {
		return edges.front();
	}
	if (bucket == 0) {
		return edges[0] - (edges[1] - edges[0]) / 2.f;
	}
	if (bucket >= edges.size()) {
		return edges.back() + (edges.back() - edges[edges.size() - 2]) / 2.f;
	}
	return (edges[bucket - 1] + edges[bucket]) / 2.f;
}

/* Draws an index from raw logits at `temperature` (<= 0 falls back to argmax). */
inline std::size_t DrawCategory(std::span<const float> scores, float temperature, Random& random)
{
	if (scores.empty()) {
		return 0;
	}
	if (temperature <= 0.f) {
		return Likeliest(scores);
	}
	const std::vector<double> shares = Probabilities(scores, temperature);
	return std::discrete_distribution<std::size_t>(shares.begin(), shares.end())(random);
}

/* Draws a Bernoulli decision from a single logit at `temperature`. */
inline bool DrawBernoulli(float logit, float temperature, Random& random)
{
	if (temperature <= 0.f) {
		return logit > 0.f;
	}
	const float scores[] = {0.f, logit};
	return DrawCategory(scores, temperature, random) == 1;
}

/* Where the player looks for the next gesture; nullopt to leave the camera. */
inline std::optional<Camera> DrawCameraJump(const Outputs& outputs, std::span<const float> distanceEdges,
	const MapInfo& map, const Camera& now, float temperature, Random& random)
{
	if (!DrawBernoulli(outputs.cameraJump.front(), temperature > 0.f ? 1.f : 0.f, random)) {
		return std::nullopt;
	}
	Camera camera = now;
	camera.place = map.CellCentre(static_cast<int>(DrawCategory(outputs.cameraCell, temperature, random)));
	camera.distance = DistanceOf(DrawCategory(outputs.cameraDistance, temperature, random), distanceEdges);
	return camera;
}

/* Draws an action kind at `temperature` to avoid deterministic fixed-point loops. */
inline ActionKind DrawAction(std::span<const float> scores, float temperature, Random& random)
{
	if (scores.empty()) {
		return ActionKind::OTHER_SPECIAL;
	}
	return static_cast<ActionKind>(DrawCategory(scores, temperature, random));
}

/* Converts a 16x16 viewport grid cell and per-cell sub-cell offset map back to map coordinates. */
inline Point ViewportPoint(int cell, std::span<const float> offset, const Camera& view, const MapInfo& map)
{
	const float half = ViewportHalf(view.distance);
	const float span = 2.f * half;
	const int gx = cell % VP_GRID;
	const int gz = cell / VP_GRID;
	float ox = 0.5f;
	float oz = 0.5f;
	const std::size_t base = static_cast<std::size_t>(cell) * 2;
	if (cell >= 0 && base + 1 < offset.size()) {
		ox = std::clamp(offset[base], 0.f, 1.f);
		oz = std::clamp(offset[base + 1], 0.f, 1.f);
	} else if (offset.size() == 2) {
		ox = std::clamp(offset[0], 0.f, 1.f);
		oz = std::clamp(offset[1], 0.f, 1.f);
	}
	return map.Clamp({
		(view.place.x - half) + (static_cast<float>(gx) + ox) / static_cast<float>(VP_GRID) * span,
		(view.place.z - half) + (static_cast<float>(gz) + oz) / static_cast<float>(VP_GRID) * span,
	});
}

struct SampledSelection {
	bool keepsSelection = false;
	std::vector<int> units;
	std::vector<float> slotMask = std::vector<float>(OWN_SLOTS, 0.f);
	bool needsSeedPass = false;
	std::size_t seedSlot = 0;
	bool needsRecondition = false;
};

/* Samples among legal built choices via Gumbel-max at `temperature`, keeping masked
 * (<= IMPOSSIBLE) entries ineligible. Prevents argmax lock-in on factory production and
 * structure builds. */
inline void DrawBuilt(Outputs& outputs, float temperature, Random& random)
{
	if (temperature <= 0.f) {
		return;
	}
	std::extreme_value_distribution<float> noise(0.f, temperature);
	for (float& score : outputs.built) {
		if (score > IMPOSSIBLE) {
			score += noise(random);
		}
	}
}

/* Mixes up the scores of what to build and at what, so that the best of each is a draw
 * as often as the network says at `temperature`: a player whose click did nothing chooses
 * again. Action sampling is handled via `DrawAction` and conditioned through `chosen_act`. */
inline void DrawAnswers(Outputs& outputs, float temperature, Random& random)
{
	std::extreme_value_distribution<float> noise(0.f, temperature);
	for (std::vector<float>* scores : {&outputs.built, &outputs.target}) {
		for (float& score : *scores) {
			score += noise(random);
		}
	}
}

/* The gesture in the network's answers to `slots`, filled from `board` as the player
 * saw it from `view`. */
class DecisionReader {
public:
	DecisionReader(const Outputs& outputs, const Slots& slots, const Board& board, const PlayerState& state,
		const UnitBook& book, const Camera& view)
		: outputs(outputs), slots(slots), board(board), state(state), book(book), view(view)
	{
	}

	/* Samples keep_sel and (when switching) seed from the network's distribution so the
	 * player never gets trapped in a sticky-selection loop. */
	SampledSelection SampleSelection(float temperature, Random& random) const
	{
		SampledSelection result;
		if (slots.units.empty()) {
			return result;
		}
		const bool hasPrev
			= std::ranges::any_of(slots.units, [this](int unit) { return state.LastSelection().contains(unit); });
		const bool defaultKeep = hasPrev && outputs.keepSelection.front() > 0.f;
		const std::size_t defaultSeed = Likeliest(std::span(outputs.seed).first(slots.units.size()));

		result.keepsSelection
			= hasPrev && DrawBernoulli(outputs.keepSelection.front(), temperature > 0.f ? 1.f : 0.f, random);
		if (result.keepsSelection) {
			result.units = LastSelection();
			for (std::size_t s = 0; s < slots.units.size(); ++s) {
				if (state.LastSelection().contains(slots.units[s])) {
					result.slotMask[s] = 1.f;
				}
			}
		} else {
			const std::size_t seedSlot
				= DrawCategory(std::span(outputs.seed).first(slots.units.size()), temperature, random);
			result.seedSlot = seedSlot;
			if (seedSlot == defaultSeed || outputs.selection[seedSlot] > 0.f) {
				result = ExpandSeedSelection(seedSlot);
			} else {
				// Sampled a unit outside Pass 1's group: re-run with chosen_seed so
				// sel_logits expands the full learned army/builder group around seedSlot.
				result.needsSeedPass = true;
				result.needsRecondition = true;
				return result;
			}
		}
		// Inside the graph, Pass 1 matches a binary chosen_sel mask identically only when
		// both Pass 1 and the sampled draw kept the previous selection (otherwise Pass 1
		// pooled fractional sigmoid selection weights instead of the binary mask).
		result.needsRecondition = !(result.keepsSelection && defaultKeep);
		return result;
	}

	/* Reads the full unit group conditioned on `seedSlot` from `outputs.selection`. */
	SampledSelection ExpandSeedSelection(std::size_t seedSlot) const
	{
		SampledSelection result;
		result.seedSlot = seedSlot;
		result.needsRecondition = true;
		if (slots.units.empty() || seedSlot >= slots.units.size()) {
			return result;
		}
		std::vector<int> picked;
		for (std::size_t s = 0; s < slots.units.size(); ++s) {
			if (outputs.selection[s] > 0.f) {
				picked.push_back(slots.units[s]);
				result.slotMask[s] = 1.f;
			}
		}
		if (picked.empty()) {
			picked.push_back(slots.units[seedSlot]);
			result.slotMask[seedSlot] = 1.f;
		}
		result.units = WithAllOfItsKind(std::move(picked));
		return result;
	}

	Decision Read(std::optional<ActionKind> chosenAction = std::nullopt,
		const SampledSelection* sampledSelection = nullptr, std::optional<bool> sampledShift = std::nullopt,
		std::optional<int> sampledGridCell = std::nullopt, int chosenBuiltId = 0) const
	{
		const MapInfo& map = state.Map();
		Decision decision;
		decision.action = chosenAction ? *chosenAction : static_cast<ActionKind>(Likeliest(outputs.action));
		decision.shift = sampledShift ? *sampledShift : (outputs.shift.front() > 0.f);
		decision.chosenBuiltId = chosenBuiltId;
		if (decision.action != ActionKind::PING) {
			if (sampledSelection != nullptr) {
				decision.keepsSelection = sampledSelection->keepsSelection;
				decision.units = sampledSelection->units;
			} else {
				decision.keepsSelection = KeepsSelection();
				decision.units = decision.keepsSelection ? LastSelection() : NewSelection();
			}
		}
		decision.point = map.Clamp({outputs.point[0] * map.width, outputs.point[1] * map.height});
		decision.secondPoint = map.Clamp({outputs.secondPoint[0] * map.width, outputs.secondPoint[1] * map.height});
		if (sampledGridCell && *sampledGridCell >= 0 && *sampledGridCell < VP_GRID * VP_GRID && HasPlace(decision.action)) {
			const Point gridPoint = ViewportPoint(*sampledGridCell, outputs.pointOffset, view, map);
			const float dx = gridPoint.x - decision.point.x;
			const float dz = gridPoint.z - decision.point.z;
			decision.point = gridPoint;
			decision.secondPoint = map.Clamp({decision.secondPoint.x + dx, decision.secondPoint.z + dz});
		}
		decision.logRadius
			= std::min(outputs.logRadius.front(), std::log(std::hypot(map.width, map.height) / 1000.f));
		decision.radius = 1000.f * std::exp(decision.logRadius);
		decision.targets = TargetsByScore();
		return decision;
	}

private:
	/* The network takes the last selection into account the same way: only while one
	 * of its units is among the slots. */
	bool KeepsSelection() const
	{
		return outputs.keepSelection.front() > 0.f
			&& std::ranges::any_of(slots.units, [this](int unit) { return state.LastSelection().contains(unit); });
	}

	/* All of the last selection that is left, also what the slots had no room for. */
	std::vector<int> LastSelection() const
	{
		return OwnUnits([this](const SeenUnit& unit) { return state.LastSelection().contains(unit.id); });
	}

	std::vector<int> NewSelection() const
	{
		if (slots.units.empty()) {
			return {};
		}
		std::vector<int> selection;
		for (std::size_t slot = 0; slot < slots.units.size(); ++slot) {
			if (outputs.selection[slot] > 0.f) {
				selection.push_back(slots.units[slot]);
			}
		}
		if (selection.empty()) {
			return {slots.units[Likeliest(std::span(outputs.seed).first(slots.units.size()))]};
		}
		return WithAllOfItsKind(std::move(selection));
	}

	/* With more units than slots, a selection of every slotted unit of one kind on the
	 * screen is the player's double click, which takes all of the kind there. */
	std::vector<int> WithAllOfItsKind(std::vector<int> selection) const
	{
		const std::unordered_set<int> selected(selection.begin(), selection.end());
		const std::unordered_set<int> slotted(slots.units.begin(), slots.units.end());
		const auto first = std::ranges::find_if(board.own, [&](const SeenUnit& unit) { return selected.contains(unit.id); });
		if (first == board.own.end()) {
			return selection;
		}
		const int kind = first->type;
		const auto isOfKindOnScreen
			= [&](const SeenUnit& unit) { return unit.type == kind && Shows(view, unit.place); };
		const bool isWholeKind = std::ranges::all_of(board.own, [&](const SeenUnit& unit) {
			return !slotted.contains(unit.id) || selected.contains(unit.id) == isOfKindOnScreen(unit);
		});
		return isWholeKind ? OwnUnits(isOfKindOnScreen) : selection;
	}

	template <typename Condition>
	std::vector<int> OwnUnits(Condition condition) const
	{
		std::vector<int> units;
		for (const SeenUnit& unit : board.own) {
			if (book.Of(unit.type).IsSelectable() && condition(unit)) {
				units.push_back(unit.id);
			}
		}
		return units;
	}

	std::vector<Target> TargetsByScore() const
	{
		std::vector<std::size_t> order;
		for (std::size_t slot = 0; slot < slots.targets.size(); ++slot) {
			if (outputs.target[slot] > IMPOSSIBLE) {
				order.push_back(slot);
			}
		}
		std::ranges::stable_sort(order, std::greater{}, [this](std::size_t slot) { return outputs.target[slot]; });
		std::vector<Target> targets;
		std::ranges::transform(order, std::back_inserter(targets), [this](std::size_t slot) { return slots.targets[slot]; });
		return targets;
	}

	const Outputs& outputs;
	const Slots& slots;
	const Board& board;
	const PlayerState& state;
	const UnitBook& book;
	const Camera& view;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_DECISION_H
