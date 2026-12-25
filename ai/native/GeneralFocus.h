/* Reason8 focus of the army general: whether the player pushes and at which
 * cell of the map, from a second small network (the optional `focus` of a
 * general's manifest, written by reason8.army.focus). GPL-2.0-or-later.
 *
 * Every 30 s the network reads the general's own inputs and the cell the player
 * pushed at until now, and gives each cell, and no push at all, a chance. The
 * player pushes at the likeliest cell when the cells' chances add up to the
 * manifest's cut or more. For that cell the network also says how far each
 * class's log-shares move; the player then divides its army by the moved
 * shares. The training plays the same decision, so the network has learned
 * from the targets it remembers.
 *
 * The network has only seen the 30 s ticks. Decisions between two ticks keep
 * the target and the shifts of the last one. */

#ifndef REASON8_GENERAL_FOCUS_H
#define REASON8_GENERAL_FOCUS_H

#include "GeneralInputs.h"
#include "OnnxModel.h"
#include "Sha256.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace reason8 {

class GeneralFocus {
public:
	static constexpr int NO_PUSH = -1;

	/* The player's decision at one tick. */
	struct Decision {
		int last = NO_PUSH;  // the target the network was told it had
		float chance = 0.f;  // of a push, over all cells
		int target = NO_PUSH;
	};

	/* The network the manifest's `focus` names, from the bytes checked against
	 * its SHA-256, for a general that reads `channels` channels and places
	 * `classes` classes; false with `error`, nothing changed, when the entry or
	 * the graph is not one this library runs. */
	bool Load(const std::string& folder, const Json::Value& entry, int channels, int classes, std::string& error) try
	{
		if (!entry.isObject() || !entry["file"].isString() || !entry["sha256"].isString()
			|| !SameNames(entry["inputs"], INPUTS) || !SameNames(entry["outputs"], OUTPUTS)) {
			error = "the manifest's focus is not one this library reads";
			return false;
		}
		const Json::Value& chance = entry["cut"];
		if (!chance.isNumeric() || chance.isBool() || !(chance.asFloat() > 0.f && chance.asFloat() < 1.f)) {
			error = "the focus has no cut between 0 and 1";
			return false;
		}
		const std::string file = entry["file"].asString();
		std::vector<char> bytes;
		if (!OnnxModel::Read(folder + "/" + file, bytes, error)) {
			return false;
		}
		Sha256 hash;
		hash.Add(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
		if (hash.Hex() != entry["sha256"].asString()) {
			error = file + " is not the one its manifest names";
			return false;
		}
		GeneralFocus loaded;
		if (!loaded.network.Load(bytes, file, error)) {
			return false;
		}
		if (!std::ranges::equal(loaded.network.InputNames(), INPUTS)
			|| !std::ranges::equal(loaded.network.OutputNames(), OUTPUTS)) {
			error = file + " has other inputs or outputs than its manifest names";
			return false;
		}
		loaded.cut = chance.asFloat();
		loaded.channels = channels;
		loaded.classes = classes;
		// a graph of other sizes fails here, not at the first decision of a game
		const std::vector<float> noInputs(static_cast<std::size_t>(channels * general::CELLS), 0.f);
		const std::vector<std::uint8_t> wholeMap(general::CELLS, 1);
		std::vector<float> logChances, moves;
		if (!loaded.Run(noInputs, wholeMap, NO_PUSH, logChances, moves, error)) {
			return false;
		}
		*this = std::move(loaded);
		return true;
	} catch (const std::exception& exception) {
		error = std::string("invalid focus: ") + exception.what();
		return false;
	}

	/* Decides at a tick and remembers the target for the next one; false with
	 * `error`, the memory unchanged, when the network fails. */
	bool Decide(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, std::string& error)
	{
		std::vector<float> logChances, moves;
		if (!Run(inputs, onMap, decision.target, logChances, moves, error)) {
			return false;
		}
		const std::span<const float> cells = std::span<const float>(logChances).subspan(1);
		// rounding can take the sum of nearly certain cells just above one
		const float chance = std::min(ChanceOf(cells), 1.f);
		const auto likeliest = static_cast<int>(std::ranges::max_element(cells) - cells.begin());
		decision = {
			.last = decision.target,
			.chance = chance,
			.target = chance >= cut ? likeliest : NO_PUSH,
		};
		shifts = std::move(moves);
		return true;
	}

	/* A class's log-shares while the player pushes. */
	std::array<float, general::CELLS> Shifted(int armyClass, std::span<const float, general::CELLS> logShares) const
	{
		const float* const shift = shifts.data() + static_cast<std::ptrdiff_t>(armyClass) * general::CELLS;
		std::array<float, general::CELLS> moved{};
		for (std::size_t cell = 0; cell < moved.size(); ++cell) {
			moved[cell] = logShares[cell] + shift[cell];
		}
		return moved;
	}

	/* The decision of the last tick; no push before the first. */
	const Decision& Last() const { return decision; }
	bool Pushes() const { return decision.target != NO_PUSH; }
	float Cut() const { return cut; }

private:
	static constexpr std::array<const char*, 3> INPUTS{"inputs", "on_map", "last_target"};
	static constexpr std::array<const char*, 2> OUTPUTS{"log_chances", "shifts"};
	/* How far single precision may leave the chances of all answers from one. */
	static constexpr float NORMALIZED_WITHIN = 1e-3f;

	/* The log-chances of no push and of each cell, and each class's shifts at
	 * the likeliest cell. */
	bool Run(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, int last,
		std::vector<float>& logChances, std::vector<float>& moves, std::string& error) const
	{
		std::vector<float> lastTarget(general::CELLS, 0.f);
		if (last != NO_PUSH) {
			lastTarget[static_cast<std::size_t>(last)] = 1.f;
		}
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> shapes;
		if (!network.Run({OnnxModel::Tensor("inputs", inputs, {1, channels, general::SIDE, general::SIDE}),
							 OnnxModel::Bools("on_map", onMap, {1, general::CELLS}),
							 OnnxModel::Tensor("last_target", lastTarget, {1, general::CELLS})},
				{OUTPUTS.begin(), OUTPUTS.end()}, outputs, error, &shapes)) {
			return false;
		}
		if (shapes[0] != std::vector<std::int64_t>{1, 1 + general::CELLS}
			|| shapes[1] != std::vector<std::int64_t>{1, classes, general::CELLS}) {
			error = "the focus answers in another shape";
			return false;
		}
		if (!std::isfinite(outputs[0][0]) || !general::ValidLogShares(std::span<const float>(outputs[0]).subspan(1), onMap)) {
			error = "the focus gives a cell off the map a chance, or none to one on it";
			return false;
		}
		// also refuses a sum that is not a number
		if (const float total = ChanceOf(outputs[0]); !(std::fabs(total - 1.f) <= NORMALIZED_WITHIN)) {
			error = "the focus's chances add up to " + std::to_string(total) + ", not to one";
			return false;
		}
		if (!std::ranges::all_of(outputs[1], [](float shift) { return std::isfinite(shift); })) {
			error = "the focus shifts a share by a non-finite number";
			return false;
		}
		logChances = std::move(outputs[0]);
		moves = std::move(outputs[1]);
		return true;
	}

	static float ChanceOf(std::span<const float> logChances)
	{
		float chance = 0.f;
		for (const float logChance : logChances) {
			chance += std::exp(logChance);
		}
		return chance;
	}

	template <std::size_t N>
	static bool SameNames(const Json::Value& given, const std::array<const char*, N>& expected)
	{
		if (!given.isArray() || given.size() != N) {
			return false;
		}
		for (std::size_t index = 0; index < N; ++index) {
			const Json::Value& name = given[static_cast<Json::ArrayIndex>(index)];
			if (!name.isString() || name.asString() != expected[index]) {
				return false;
			}
		}
		return true;
	}

	OnnxModel network;
	float cut = 1.f;
	std::int64_t channels = 0;
	std::int64_t classes = 0;
	Decision decision;
	std::vector<float> shifts;  // classes x CELLS, at the likeliest cell of the last tick
};

}  // namespace reason8

#endif  // REASON8_GENERAL_FOCUS_H
