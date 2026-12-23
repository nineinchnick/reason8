/* Reason8 general explore: the random shifts of the army general's plan under the AI
 * option `general_explore=blocks`, which show whether another plan does better in the
 * same situation (docs/research/own-game-army-general.md). Off by default.
 *
 * reason8/army/general_explore.py is the reference: from the seed, the team and the block
 * it makes the same draw, and from the general's shares and inputs the same shifted
 * shares (within 0.0001, tests/models/general_explore.json).
 *
 * From FIRST_FRAME to END_FRAME the player's game is cut into blocks of BLOCK_FRAMES.
 * Half the blocks are controls and keep the general's plan. In the others five numbers
 * from a bell curve, clipped to MOST_DRAWN, shift the plan of every explored class in the
 * directions of SHIFT_NAMES, at every decision of the block.
 *
 * Nothing here needs the engine. GPL-2.0-or-later. */

#ifndef REASON8_GENERAL_EXPLORE_H
#define REASON8_GENERAL_EXPLORE_H

#include "GeneralInputs.h"
#include "Sha256.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace reason8::general::explore {

enum class Mode { OFF, BLOCKS };

constexpr int MINUTE_FRAMES = 60 * SECOND;
constexpr int FIRST_FRAME = 12 * MINUTE_FRAMES;
constexpr int END_FRAME = 44 * MINUTE_FRAMES;
constexpr int BLOCK_FRAMES = 4 * MINUTE_FRAMES;
constexpr double MOST_DRAWN = 2.;

/* The four maps a shift favours or avoids, then the plan's own concentration. */
enum Shift { FORWARD, UNCLEARED_STARTS, TOWER_REACH, ENEMY_FORCE, CONCENTRATION, SHIFTS };
inline constexpr std::array<const char*, SHIFTS> SHIFT_NAMES = {
	"forward", "uncleared_starts", "tower_reach", "enemy_force", "concentration"};
constexpr int MAP_SHIFTS = CONCENTRATION;
/* How far one unit of each draw goes: on the 48 saved games of `army_general_v6` against
 * stock BARb it moves the 60 s prediction 512 map units, half a cell, on average. For
 * UNCLEARED_STARTS that is a draw of +1: the general places next to nothing there, so a
 * negative draw has little to move. */
inline constexpr std::array<double, SHIFTS> STRENGTHS = {2.07, 2.43, 1.53, 1.04, 0.712};

using Draw = std::array<double, SHIFTS>;
using ShiftMaps = std::array<std::array<double, CELLS>, MAP_SHIFTS>;

/* What the player's plan is shifted by for one block; nothing in a control block. */
struct Block {
	int index = 0;
	bool control = true;
	Draw draw{};
};

/* The mode the option names, off when it is not set; none for an unknown value. */
inline std::optional<Mode> ModeOf(const char* option)
{
	const std::string_view value = option == nullptr ? "" : option;
	if (value.empty() || value == "off") {
		return Mode::OFF;
	}
	if (value == "blocks") {
		return Mode::BLOCKS;
	}
	return std::nullopt;
}

/* Whether the class, among PLACED_CLASS_NAMES, is explored: aircraft, fighters and scouts
 * keep the general's plan. */
inline bool Explores(int placedClass)
{
	if (placedClass < 0 || static_cast<std::size_t>(placedClass) >= PLACED_CLASS_NAMES.size()) {
		return false;
	}
	const std::string_view name = PLACED_CLASS_NAMES[static_cast<std::size_t>(placedClass)];
	return name != "air" && name != "fighter" && name != "scout";
}

/* Vigna's SplitMix64: a few integer operations, the same in every language. */
class SplitMix64 {
public:
	explicit SplitMix64(std::uint64_t state) : state(state) {}

	/* The next number in [0, 1), from the highest 53 bits. */
	double Uniform()
	{
		state += 0x9E3779B97F4A7C15u;
		std::uint64_t mixed = state;
		mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9u;
		mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBu;
		return static_cast<double>((mixed ^ (mixed >> 31)) >> 11) / static_cast<double>(std::uint64_t{1} << 53);
	}

	/* A number from the standard bell curve by the Box-Muller transform, clipped. */
	double ClippedNormal()
	{
		const double radius = std::sqrt(-2. * std::log(1. - Uniform()));
		const double normal = radius * std::cos(2. * std::numbers::pi * Uniform());
		return std::clamp(normal, -MOST_DRAWN, MOST_DRAWN);
	}

private:
	std::uint64_t state;
};

/* The game's seed, from its start script: games that differ in the map, the sides, the
 * factions or the engine's seed draw differently, and a game played again draws the same. */
inline std::uint32_t SeedOf(std::string_view startScript)
{
	Sha256 hash;
	hash.Add(startScript);
	return static_cast<std::uint32_t>(std::stoul(hash.Hex().substr(0, 8), nullptr, 16));
}

/* The draw of block `index`: its first random number decides whether it is a control. */
inline Block DrawBlock(std::uint32_t seed, int team, int index)
{
	Block block{.index = index};
	SplitMix64 random(static_cast<std::uint64_t>(seed) | static_cast<std::uint64_t>(team) << 32
		| static_cast<std::uint64_t>(index) << 48);
	block.control = random.Uniform() < 0.5;
	if (block.control) {
		return block;
	}
	for (double& shift : block.draw) {
		shift = random.ClippedNormal();
	}
	return block;
}

/* The block of a decision on the state of frame `moment`; none when the mode is off or
 * outside the blocks. */
inline std::optional<Block> BlockAt(Mode mode, std::uint32_t seed, int team, int moment)
{
	if (mode == Mode::OFF || moment < FIRST_FRAME || moment >= END_FRAME) {
		return std::nullopt;
	}
	return DrawBlock(seed, team, (moment - FIRST_FRAME) / BLOCK_FRAMES);
}

/* `values` with mean 0 and standard deviation 1 over the map's cells, 0 off the map; a map
 * with one value everywhere favours no cell: 0. */
inline std::array<double, CELLS> UnitSpread(const std::array<double, CELLS>& values, std::span<const float> onMap)
{
	double sum = 0., count = 0.;
	double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
	for (int cell = 0; cell < CELLS; ++cell) {
		if (onMap[cell] > 0.f) {
			sum += values[cell];
			++count;
			lowest = std::min(lowest, values[cell]);
			highest = std::max(highest, values[cell]);
		}
	}
	std::array<double, CELLS> scaled{};
	if (!(lowest < highest)) {
		return scaled;
	}
	const double mean = sum / count;
	double squares = 0.;
	for (int cell = 0; cell < CELLS; ++cell) {
		squares += onMap[cell] > 0.f ? (values[cell] - mean) * (values[cell] - mean) : 0.;
	}
	const double deviation = std::sqrt(squares / count);
	for (int cell = 0; cell < CELLS; ++cell) {
		scaled[cell] = onMap[cell] > 0.f ? (values[cell] - mean) / deviation : 0.;
	}
	return scaled;
}

/* Whether one of the cell and the eight around it holds something. */
inline bool HoldsNear(std::span<const float> channel, int cell)
{
	for (int row = std::max(cell / SIDE - 1, 0); row <= std::min(cell / SIDE + 1, SIDE - 1); ++row) {
		for (int column = std::max(cell % SIDE - 1, 0); column <= std::min(cell % SIDE + 1, SIDE - 1); ++column) {
			if (channel[row * SIDE + column] > 0.f) {
				return true;
			}
		}
	}
	return false;
}

/* The maps of the first MAP_SHIFTS shifts at a moment, from every channel of the
 * general's inputs (Inputs). */
inline ShiftMaps ShiftMapsOf(const Grid& grid)
{
	const auto channel = [&grid](int index) {
		return std::span<const float>(grid).subspan(static_cast<std::size_t>(index) * CELLS, CELLS);
	};
	const auto front = channel(CELL_CHANNELS + FRONT);
	const auto uncleared = channel(ENEMY_STARTS_UNCLEARED);
	// Juno and strategic missiles reach every cell, so they favour none
	const auto towers = channel(ENEMY_LOCAL_TOWER_REACH);
	const auto visible = channel(ENEMY_ARMY);
	const auto remembered = channel(ENEMY_REMEMBERED_ARMY);
	ShiftMaps maps{};
	for (int cell = 0; cell < CELLS; ++cell) {
		maps[FORWARD][cell] = front[cell];
		maps[UNCLEARED_STARTS][cell] = HoldsNear(uncleared, cell) ? 1. : 0.;
		maps[TOWER_REACH][cell] = towers[cell];
		maps[ENEMY_FORCE][cell] = std::max(visible[cell], remembered[cell]);
	}
	for (std::array<double, CELLS>& map : maps) {
		map = UnitSpread(map, channel(CELL_CHANNELS + ON_MAP));
	}
	return maps;
}

/* A class's shares after a draw. The concentration multiplies their logarithms by the
 * exponential of its shift, which spreads the plan without ever turning it around. */
inline std::array<float, CELLS> Shifted(
	const std::array<float, CELLS>& shares, const ShiftMaps& maps, const Draw& draw, const StaticPlanes& map)
{
	const double scale = std::exp(STRENGTHS[CONCENTRATION] * draw[CONCENTRATION]);
	std::array<float, CELLS> logShares{};
	for (int cell = 0; cell < CELLS; ++cell) {
		double score = scale * std::log(static_cast<double>(shares[cell]));
		for (int shift = 0; shift < MAP_SHIFTS; ++shift) {
			score += STRENGTHS[shift] * draw[shift] * maps[shift][cell];
		}
		logShares[cell] = static_cast<float>(score);
	}
	return Shares(logShares.data(), map);
}

/* Shifts the explored classes of `plan`, the shares per cell of each class of
 * PLACED_CLASS_NAMES, by the block's draw; a control block leaves the plan alone. `grid`
 * holds every channel of the inputs the plan was made from. */
inline void ShiftPlan(
	std::span<std::array<float, CELLS>> plan, const Block& block, const Grid& grid, const StaticPlanes& map)
{
	if (block.control) {
		return;
	}
	const ShiftMaps maps = ShiftMapsOf(grid);
	for (int placedClass = 0; placedClass < static_cast<int>(plan.size()); ++placedClass) {
		if (Explores(placedClass)) {
			plan[placedClass] = Shifted(plan[placedClass], maps, block.draw, map);
		}
	}
}

}  // namespace reason8::general::explore

#endif  // REASON8_GENERAL_EXPLORE_H
