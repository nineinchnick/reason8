/* Reason8 factory exits: whether the units a factory makes can drive out of
 * its yard over the ground around it, and which way to turn it when they
 * cannot, without the engine. GPL-2.0-or-later.
 *
 * The engine lets a factory be built facing a cliff. The first unit that
 * cannot climb out stays in the yard, and the factory never starts another.
 * Only the ground and the factory's own walls are looked at here: BARb's
 * block masks keep the space in front of a factory free of structures. */

#ifndef REASON8_FACTORY_EXIT_H
#define REASON8_FACTORY_EXIT_H

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace reason8 {

/* The engine's facings: south (towards larger z), east, north, west. */
constexpr int FACINGS = 4;
/* Every facing once, the one wanted most first. */
using Facings = std::array<int, FACINGS>;

/* A unit is out once it is this many squares of 8 map units from the
 * factory's centre along x or z: about 400 map units, beyond any cliff's
 * foot and the walls of the largest factory. */
constexpr int SQUARES_OUT = 48;
constexpr float EXIT_SQUARE_SIZE = 8.f;

/* The facings by the policy's `scores`, the highest first and the lower
 * facing first among equals. Scores that are not numbers come last. */
inline Facings RankedFacings(std::span<const float, FACINGS> scores)
{
	Facings ranked{0, 1, 2, 3};
	std::ranges::stable_sort(ranked, [&](int left, int right) {
		return std::isnan(scores[right]) ? !std::isnan(scores[left]) : scores[left] > scores[right];
	});
	return ranked;
}

/* `facing`, then the opposite one and the two sides, as BARb turns a factory
 * (CBFactoryTask::FindBuildSite). */
inline Facings FacingsFrom(int facing)
{
	return {facing, (facing + 2) % FACINGS, (facing + 3) % FACINGS, (facing + 1) % FACINGS};
}

/* How a unit moves, in the order of the engine's MoveDef::SpeedModClass. */
enum class Travel {
	TANK,
	BOT,
	HOVER,
	SHIP,
};
constexpr int TRAVELS = 4;

struct MoveClass {
	int width;       // squares, odd
	float maxSlope;  // the engine's slope: 1 less the height of the ground's normal
	float depth;     // the deepest water tanks and bots enter, the shallowest ships need
	Travel travel;

	bool operator==(const MoveClass&) const = default;
};

/* The engine's ground, by square of 8 map units and by block of two by two of
 * them. */
struct Ground {
	/* Water that does this much damage stops tanks and bots, and hovercraft
	 * (MoveDefHandler.cpp: MAX_ALLOWED_WATER_DAMAGE_GMM and _HMM). */
	static constexpr float DEADLY_TO_WALKERS = 1e3f;
	static constexpr float DEADLY_TO_HOVERCRAFT = 1e4f;

	int width = 0;  // squares
	int height = 0;
	/* The height at a square's corner towards smaller x and z. Asked for only
	 * where it matters: a copy of all of them takes longer than the check. */
	std::function<float(int x, int z)> cornerHeight;
	std::span<const float> slopes;            // by block
	std::span<const std::vector<bool>> bars;  // by Travel: the blocks whose terrain type stops it, empty for none
	float waterDamage = 0.f;

	bool Complete() const
	{
		return width > 0 && height > 0 && cornerHeight != nullptr && bars.size() == TRAVELS
			&& slopes.size() == static_cast<std::size_t>(width / 2) * (height / 2);
	}

	/* Whether the engine lets a unit pass with its middle at (x, z)
	 * (CMoveMath::GetPosSpeedMod): it judges the ground of that square only,
	 * at the highest of its corners. */
	bool Carries(const MoveClass& move, int x, int z) const
	{
		if (x < 0 || z < 0 || x >= width || z >= height) {
			return false;
		}
		const std::size_t block = static_cast<std::size_t>(z / 2) * (width / 2) + x / 2;
		const std::vector<bool>& barred = bars[static_cast<std::size_t>(move.travel)];
		if (!barred.empty() && barred[block]) {
			return false;
		}
		const bool climbs = slopes[block] <= move.maxSlope;
		switch (move.travel) {
			case Travel::TANK:
			case Travel::BOT: {
				const float lowest = waterDamage >= DEADLY_TO_WALKERS ? std::max(-move.depth, 0.f) : -move.depth;
				return climbs && AnyCorner(x, z, [&](float corner) { return corner >= lowest; });
			}
			case Travel::HOVER: {
				const bool floats = waterDamage < DEADLY_TO_HOVERCRAFT;
				if (climbs == floats) {
					return climbs;  // on land as on water
				}
				return AnyCorner(x, z, [](float corner) { return corner >= 0.f; }) ? climbs : floats;
			}
			case Travel::SHIP: return !AnyCorner(x, z, [&](float corner) { return corner > -move.depth; });
		}
		return false;
	}

private:
	template <typename Accept>
	bool AnyCorner(int x, int z, Accept&& accept) const
	{
		return accept(cornerHeight(x, z)) || accept(cornerHeight(x + 1, z)) || accept(cornerHeight(x, z + 1))
			|| accept(cornerHeight(x + 1, z + 1));
	}
};

/* A factory's footprint turned to one facing, in squares. */
class Yard {
public:
	Yard() = default;
	/* `walls` row by row: true where it stands in the way with its yard open. */
	Yard(int width, int height, const std::vector<bool>& walls)
		: width(width), height(height), wallsAbove(static_cast<std::size_t>(width + 1) * (height + 1), 0)
	{
		for (int z = 0; z < height; ++z) {
			for (int x = 0; x < width; ++x) {
				wallsAbove[Corner(x + 1, z + 1)] = wallsAbove[Corner(x, z + 1)] + wallsAbove[Corner(x + 1, z)]
					- wallsAbove[Corner(x, z)] + (walls[z * width + x] ? 1 : 0);
			}
		}
	}

	int Width() const { return width; }
	int Height() const { return height; }

	/* Whether a unit `unitWidth` wide with its middle at (x, z) touches a wall. */
	bool Touches(int x, int z, int unitWidth) const
	{
		const int half = unitWidth / 2;
		const int left = std::clamp(x - half, 0, width);
		const int right = std::clamp(x + half + 1, 0, width);
		const int top = std::clamp(z - half, 0, height);
		const int bottom = std::clamp(z + half + 1, 0, height);
		return wallsAbove[Corner(right, bottom)] - wallsAbove[Corner(left, bottom)] - wallsAbove[Corner(right, top)]
			+ wallsAbove[Corner(left, top)] > 0;
	}

	/* Whether a unit `unitWidth` wide has room anywhere between the walls. */
	bool Fits(int unitWidth) const
	{
		for (int z = 0; z < height; ++z) {
			for (int x = 0; x < width; ++x) {
				if (!Touches(x, z, unitWidth)) {
					return true;
				}
			}
		}
		return false;
	}

private:
	std::size_t Corner(int x, int z) const { return static_cast<std::size_t>(z) * (width + 1) + x; }

	int width = 0;
	int height = 0;
	std::vector<int> wallsAbove = {0};  // walls above and to the left of each corner of the squares
};

/* What the exit check needs of a type of factory. */
struct FactoryExits {
	std::array<Yard, FACINGS> yards;  // by facing
	std::vector<MoveClass> products;  // of the units it makes that do not fly

	/* Adds a class of units it makes, once its yards are known. A unit wider
	 * than the yard, as one of Legion's amphibious lab is, counts as the widest
	 * that fits: at its own width no site at all would do for that factory. */
	void Add(MoveClass move)
	{
		while (move.width > 0 && !yards.front().Fits(move.width)) {
			move.width -= 2;
		}
		if (move.width > 0 && std::ranges::find(products, move) == products.end()) {
			products.push_back(move);
		}
	}
};

struct Square {
	int x;
	int z;
};

/* Grounds found to end on all sides for units of a class, each with all of its
 * squares, so that a search among many sites of one plateau looks at it once.
 * They hold as long as the engine's ground does not change. Whether a unit
 * gets SQUARES_OUT away on one still depends on where the factory stands. */
class EnclosedGround {
public:
	void Clear() { patches.clear(); }

	/* `squares`: every square units of `move` reach from any one of them. */
	void Add(const MoveClass& move, const std::vector<Square>& squares)
	{
		if (Find(move, squares.front()) != nullptr) {
			return;
		}
		const auto [left, right] = std::ranges::minmax(squares, {}, &Square::x);
		const auto [top, bottom] = std::ranges::minmax(squares, {}, &Square::z);
		Patch patch{.move = move, .first = {left.x, top.z}, .last = {right.x, bottom.z}, .squares = {}};
		patch.squares.resize(static_cast<std::size_t>(patch.Width()) * (bottom.z - top.z + 1));
		for (const Square& square : squares) {
			patch.squares[patch.Index(square)] = true;
		}
		patches.push_back(std::move(patch));
	}

	/* Whether no unit of `move` on any of `starts` gets SQUARES_OUT from
	 * `centre`, as far as the grounds found tell. */
	bool Holds(const MoveClass& move, const Square& centre, const std::vector<Square>& starts) const
	{
		return std::ranges::all_of(starts, [&](const Square& start) {
			const Patch* patch = Find(move, start);
			return patch != nullptr && patch->EndsWithin(SQUARES_OUT, centre);
		});
	}

private:
	struct Patch {
		MoveClass move;
		Square first;  // the corners of the box around it
		Square last;
		std::vector<bool> squares;  // of that box

		int Width() const { return last.x - first.x + 1; }
		std::size_t Index(const Square& square) const
		{
			return static_cast<std::size_t>(square.z - first.z) * Width() + square.x - first.x;
		}
		bool Has(const Square& square) const
		{
			return square.x >= first.x && square.x <= last.x && square.z >= first.z && square.z <= last.z
				&& squares[Index(square)];
		}
		/* A side of the box has a square of the ground on it, so this is exact. */
		bool EndsWithin(int distance, const Square& centre) const
		{
			return std::max({centre.x - first.x, last.x - centre.x, centre.z - first.z, last.z - centre.z}) < distance;
		}
	};

	const Patch* Find(const MoveClass& move, const Square& square) const
	{
		const auto found = std::ranges::find_if(patches, [&](const Patch& patch) {
			return patch.Has(square) && patch.move == move;
		});
		return found == patches.end() ? nullptr : &*found;
	}

	std::vector<Patch> patches;
};

/* The way out of a factory for its units. */
enum class Exit {
	OPEN,
	BLOCKED,   // facing this way
	ENCLOSED,  // whichever way it faces: the ground itself ends
};

struct Flood {
	bool out = false;
	std::vector<std::vector<Square>> grounds;  // the squares passed, those connected together
};

/* Goes from `starts` over the squares that are `passable` until one is
 * SQUARES_OUT from `centre`, straight towards `facing` first: on open ground
 * little else is looked at. */
template <typename Passable>
Flood FloodOut(const std::vector<Square>& starts, const Square& centre, int facing, Passable&& passable)
{
	constexpr int SIDE = 2 * SQUARES_OUT + 1;
	constexpr std::array<Square, FACINGS> STEPS{{{0, 1}, {1, 0}, {0, -1}, {-1, 0}}};  // by facing
	std::bitset<SIDE * SIDE> seen;
	std::vector<Square> ahead;
	Flood flood;
	const auto enter = [&](const Square& square) {
		const int index = (square.z - centre.z + SQUARES_OUT) * SIDE + square.x - centre.x + SQUARES_OUT;
		if (seen[index]) {
			return;
		}
		seen.set(index);
		if (passable(square)) {
			ahead.push_back(square);
			flood.grounds.back().push_back(square);
		}
	};
	for (const Square& start : starts) {
		if (flood.grounds.empty() || !flood.grounds.back().empty()) {
			flood.grounds.emplace_back();
		}
		enter(start);
		while (!ahead.empty()) {
			const Square square = ahead.back();
			ahead.pop_back();
			if (std::max(std::abs(square.x - centre.x), std::abs(square.z - centre.z)) == SQUARES_OUT) {
				flood.out = true;
				return flood;
			}
			for (const int turn : {2, 1, 3, 0}) {  // the last one entered is left first
				const Square& step = STEPS[(facing + turn) % FACINGS];
				enter({square.x + step.x, square.z + step.z});
			}
		}
	}
	return flood;
}

/* Whether a unit of `move` gets from the yard of a factory at (x, z) to
 * SQUARES_OUT from it. OPEN too when the ground of the yard carries it
 * nowhere: a boat of a factory on land tells nothing about the way out.
 * Where the ground carries it only under the walls, it is BLOCKED. */
inline Exit ExitFor(const Ground& ground, EnclosedGround& enclosed, const Yard& yard, int facing, const MoveClass& move,
	float x, float z)
{
	const Square centre{
		.x = static_cast<int>(std::lround(x / EXIT_SQUARE_SIZE)),
		.z = static_cast<int>(std::lround(z / EXIT_SQUARE_SIZE)),
	};
	const Square corner{.x = centre.x - yard.Width() / 2, .z = centre.z - yard.Height() / 2};
	const auto carries = [&](const Square& square) { return ground.Carries(move, square.x, square.z); };
	const auto hasRoom = [&](const Square& square) {
		return !yard.Touches(square.x - corner.x, square.z - corner.z, move.width);
	};
	const auto stands = [&](const Square& square) { return hasRoom(square) && carries(square); };
	bool carried = false;
	std::vector<Square> starts;
	for (int row = 0; row < yard.Height(); ++row) {
		for (int column = 0; column < yard.Width(); ++column) {
			const Square square{corner.x + column, corner.z + row};
			if (!carries(square)) {
				continue;
			}
			carried = true;
			if (hasRoom(square)) {
				starts.push_back(square);
			}
		}
	}
	if (starts.empty()) {
		return carried ? Exit::BLOCKED : Exit::OPEN;
	}
	if (enclosed.Holds(move, centre, starts)) {
		return Exit::ENCLOSED;
	}
	if (FloodOut(starts, centre, facing, stands).out) {
		return Exit::OPEN;
	}
	const Flood withoutWalls = FloodOut(starts, centre, facing, carries);
	if (withoutWalls.out) {
		return Exit::BLOCKED;
	}
	for (const std::vector<Square>& squares : withoutWalls.grounds) {
		if (!squares.empty()) {
			enclosed.Add(move, squares);
		}
	}
	return Exit::ENCLOSED;
}

/* The way out for every unit a factory at (x, z) facing `facing` makes. */
inline Exit ExitOf(const Ground& ground, EnclosedGround& enclosed, const FactoryExits& exits, int facing, float x, float z)
{
	Exit worst = Exit::OPEN;
	for (const MoveClass& move : exits.products) {
		worst = std::max(worst, ExitFor(ground, enclosed, exits.yards[facing], facing, move, x, z));
		if (worst == Exit::ENCLOSED) {
			break;
		}
	}
	return worst;
}

template <typename Position>
struct FacedSite {
	Position position;
	int facing;
};

/* How far a factory's centre moves when it is turned where it stands: half of
 * BARb's building grid of 16 map units along each axis, when its sides differ
 * by an odd number of its squares. */
constexpr float TURNED_SHIFT = 8.f;

/* A factory at `place`, free for the first of `facings`: as it is when
 * `exitOf(place, facing)` is open, else turned there to the first other
 * facing that is free and open. `findTurned(facing, accepts)` gives a free
 * place for a facing that `accepts` takes, which a neighbouring site is not:
 * every facing is tried here before the next site. None when units cannot
 * leave whichever way it faces. */
template <typename Position, typename LookAtExit, typename FindTurned>
std::optional<FacedSite<Position>> FaceAWayOut(const Position& place, const Facings& facings,
	LookAtExit&& exitOf, FindTurned&& findTurned)
{
	switch (exitOf(place, facings.front())) {
		case Exit::OPEN: return FacedSite<Position>{place, facings.front()};
		case Exit::ENCLOSED: return std::nullopt;
		case Exit::BLOCKED: break;
	}
	for (const int facing : std::span(facings).template subspan<1>()) {
		const auto accepts = [&](const Position& at) {
			return std::abs(at.x - place.x) <= TURNED_SHIFT && std::abs(at.z - place.z) <= TURNED_SHIFT
				&& exitOf(at, facing) == Exit::OPEN;
		};
		const std::optional<Position> turned = findTurned(facing, accepts);
		if (turned.has_value()) {
			return FacedSite<Position>{*turned, facing};
		}
	}
	return std::nullopt;
}

}  // namespace reason8

#endif  // REASON8_FACTORY_EXIT_H
