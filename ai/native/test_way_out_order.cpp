/* Tests of WayOutOrder.h, without the engine: that asking for a stuck builder's
 * likely cheapest way out first gives it the same work area, and what it saves
 * in a large base late in a game. ai/native/test.sh compiles and runs it before
 * building the library. GPL-2.0-or-later. */

#include "WayOutOrder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using reason8::EXIT_SQUARE_SIZE;
using reason8::Ground;
using reason8::MapPoint;
using reason8::MoveClass;
using reason8::NearestWayOut;
using reason8::OUT_DISTANCE;
using reason8::SightMap;
using reason8::Square;
using reason8::SquaresAround;
using reason8::StartGround;
using reason8::StuckBuilders;
using reason8::Travel;
using reason8::WaysOut;
using reason8::WAYS_OUT_TRIED;
using reason8::WayOut;
using reason8::WorkArea;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_way_out_order.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

constexpr int UNIT_WIDTH = 3;  // squares, as a construction bot's
constexpr int SOUTH = 0;       // the engine's facings
constexpr int EAST = 1;

MapPoint MiddleOf(const Square& square)
{
	return {(static_cast<float>(square.x) + 0.5f) * EXIT_SQUARE_SIZE,
		(static_cast<float>(square.z) + 0.5f) * EXIT_SQUARE_SIZE};
}

/* A map of `SIDE` by `SIDE` squares with cliffs, structures and wrecks, and a
 * path finder that behaves as the engine's does for an AI: it ends within the
 * radius of the goal, and when it never gets there it goes through all the
 * ground there is, without a limit, and ends at the place nearest to the goal. */
class World {
public:
	static constexpr int SIDE = 1024;

	World() : ground(SIDE * SIDE, true), open(SIDE * SIDE, true) {}

	void Cliff(int left, int top, int right, int bottom)
	{
		Fill(left, top, right, bottom, ground);
		Fill(left, top, right, bottom, open);
	}

	/* Of `size` by `size` squares, with its corner at (left, top). */
	void Structure(int left, int top, int size)
	{
		const float half = 0.5f * static_cast<float>(size) * EXIT_SQUARE_SIZE;
		structures.push_back({.x = static_cast<float>(left) * EXIT_SQUARE_SIZE + half,
			.z = static_cast<float>(top) * EXIT_SQUARE_SIZE + half, .size = size});
		StandAt(left, top, size);
	}

	/* The path finder goes around it, and the walk does not know of it. */
	void Wreck(int left, int top, int size) { StandAt(left, top, size); }

	/* `stand(left, top)` for each thing of 6 by 6 squares around `middle`, too
	 * close to each other to pass between. */
	template <typename Stand>
	static void AllAround(const Square& middle, Stand&& stand)
	{
		constexpr int HALF = 15;
		for (int step = -HALF; step <= HALF; step += 5) {
			stand(middle.x + step, middle.z - HALF);
			stand(middle.x + step, middle.z + HALF);
			stand(middle.x - HALF, middle.z + step);
			stand(middle.x + HALF, middle.z + step);
		}
	}

	bool IsOpen(const Square& square) const { return Holds(square) && open[Index(square)]; }
	std::size_t Structures() const { return structures.size(); }

	WaysOut WaysInTheirOrder(const MapPoint& from) const
	{
		return reason8::WaysOutFrom(from, OnMap, [](const WayOut&) { return true; });
	}

	std::optional<std::size_t> Nearest(const MapPoint& from, const WaysOut& ways) const
	{
		SquaresAround around(from);
		for (const Standing& structure : structures) {
			around.Block(structure.x, structure.z, structure.size, structure.size, SOUTH, UNIT_WIDTH);
		}
		return NearestWayOut(around, ways, [&](const Square& square) { return Holds(square) && ground[Index(square)]; });
	}

	WaysOut CheapestFirst(const MapPoint& from) const
	{
		WaysOut ways = WaysInTheirOrder(from);
		if (const std::optional<std::size_t> nearest = Nearest(from, ways)) {
			reason8::PutFirst(ways, *nearest);
		}
		return ways;
	}

	/* The places on the path along `way`, up to the first that is OUT_DISTANCE
	 * away, as NextOrder.cpp reads the engine's. Adds the squares it went
	 * through to `searched`. */
	std::vector<MapPoint> PathAlong(const MapPoint& from, const WayOut& way, std::int64_t& searched)
	{
		const Square start{static_cast<int>(from.x / EXIT_SQUARE_SIZE), static_cast<int>(from.z / EXIT_SQUARE_SIZE)};
		++searches;
		using Ahead = std::tuple<float, int>;  // the length of a path through the square, its index
		std::priority_queue<Ahead, std::vector<Ahead>, std::greater<>> ahead;
		const auto left = [&](const Square& square) {
			const MapPoint at = MiddleOf(square);
			return std::hypot(at.x - way.goal.x, at.z - way.goal.z);
		};
		int nearest = Index(start);
		float nearestLeft = left(start);
		before[nearest] = nearest;
		steps[nearest] = 0;
		seenIn[nearest] = searches;
		ahead.emplace(nearestLeft, nearest);
		while (!ahead.empty()) {
			const int index = std::get<int>(ahead.top());
			ahead.pop();
			++searched;
			const Square square{index % SIDE, index / SIDE};
			if (left(square) < nearestLeft) {
				nearest = index;
				nearestLeft = left(square);
			}
			if (left(square) <= way.radius) {
				nearest = index;
				break;
			}
			for (const Square& step : {Square{1, 0}, Square{0, 1}, Square{-1, 0}, Square{0, -1}}) {
				const Square next{square.x + step.x, square.z + step.z};
				if (!IsOpen(next) || seenIn[Index(next)] == searches) {
					continue;
				}
				seenIn[Index(next)] = searches;
				before[Index(next)] = index;
				steps[Index(next)] = steps[index] + 1;
				ahead.emplace(static_cast<float>(steps[Index(next)]) * EXIT_SQUARE_SIZE + left(next), Index(next));
			}
		}
		std::vector<MapPoint> places{MiddleOf({nearest % SIDE, nearest / SIDE})};
		for (int index = nearest; before[index] != index; index = before[index]) {
			places.push_back(MiddleOf({before[index] % SIDE, before[index] / SIDE}));
		}
		std::ranges::reverse(places);
		const auto out = std::ranges::find_if(places, [&](const MapPoint& place) {
			return !place.IsWithin(OUT_DISTANCE, from);
		});
		if (out != places.end()) {
			places.erase(std::next(out), places.end());
		}
		return places;
	}

private:
	struct Standing {
		float x;
		float z;
		int size;  // squares, each way
	};

	static bool Holds(const Square& square)
	{
		return square.x >= 0 && square.z >= 0 && square.x < SIDE && square.z < SIDE;
	}
	static int Index(const Square& square) { return square.z * SIDE + square.x; }
	static MapPoint OnMap(const MapPoint& point)
	{
		constexpr float LAST = SIDE * EXIT_SQUARE_SIZE - 2.f;
		return {std::clamp(point.x, 1.f, LAST), std::clamp(point.z, 1.f, LAST)};
	}

	void StandAt(int left, int top, int size)
	{
		constexpr int HALF = UNIT_WIDTH / 2;
		Fill(left - HALF, top - HALF, left + size + HALF, top + size + HALF, open);
	}

	static void Fill(int left, int top, int right, int bottom, std::vector<bool>& squares)
	{
		for (int z = std::max(top, 0); z < std::min(bottom, SIDE); ++z) {
			for (int x = std::max(left, 0); x < std::min(right, SIDE); ++x) {
				squares[Index({x, z})] = false;
			}
		}
	}

	std::vector<bool> ground;  // where the ground carries a unit
	std::vector<bool> open;    // where its middle has room besides
	std::vector<Standing> structures;

	// of the search that `seenIn` names; kept, so that a search costs what it goes through
	std::vector<int> before = std::vector<int>(SIDE * SIDE);
	std::vector<int> steps = std::vector<int>(SIDE * SIDE);
	std::vector<int> seenIn = std::vector<int>(SIDE * SIDE);
	int searches = 0;
};

/* What a stuck builder's search for a way out came to, and what it took. */
struct Outcome {
	WorkArea area;
	int frames = 0;
	int paths = 0;
	std::int64_t searched = 0;  // squares, in the costliest frame
	double milliseconds = 0.0;  // in the slowest frame
};

template <typename WaysFrom, typename PathAlong>
Outcome SearchUntilKnown(const MapPoint& at, WaysFrom&& waysFrom, PathAlong&& pathAlong)
{
	constexpr int BUILDER = 7;
	constexpr int STUCK_FRAME = 1000;
	StuckBuilders builders(reason8::REFUSED_PLACE_RADIUS);
	builders.GotStuck(BUILDER, at, {at.x + 200.f, at.z}, false, STUCK_FRAME);
	Outcome outcome;
	for (int frame = STUCK_FRAME; frame == STUCK_FRAME || !outcome.area.isKnown; ++frame) {
		std::int64_t searched = 0;
		const auto start = std::chrono::steady_clock::now();
		outcome.area = builders.AreaOf({.unitId = BUILDER, .at = at, .buildDistance = 128.f}, frame, waysFrom,
			[&](const MapPoint& from, const WayOut& way) {
				++outcome.paths;
				return pathAlong(from, way, searched);
			});
		const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
		++outcome.frames;
		outcome.searched = std::max(outcome.searched, searched);
		outcome.milliseconds = std::max(outcome.milliseconds, took.count());
	}
	return outcome;
}

using Places = std::vector<std::pair<float, float>>;

Places Sorted(const std::vector<MapPoint>& points)
{
	Places places;
	std::ranges::transform(points, std::back_inserter(places), [](const MapPoint& at) { return std::pair(at.x, at.z); });
	std::ranges::sort(places);
	return places;
}

/* Whether a builder can be given the same work in both. */
bool SameWork(const WorkArea& one, const WorkArea& other)
{
	return one.isKnown == other.isKnown && one.buildDistance == other.buildDistance
		&& one.refusedRadius == other.refusedRadius && Sorted(one.refused) == Sorted(other.refused)
		&& Sorted(one.standing) == Sorted(other.standing) && Sorted(one.steps) == Sorted(other.steps);
}

auto PathsIn(World& world)
{
	return [&world](const MapPoint& from, const WayOut& way, std::int64_t& searched) {
		return world.PathAlong(from, way, searched);
	};
}

Outcome InTheirOrder(World& world, const MapPoint& at)
{
	return SearchUntilKnown(at, [&](const MapPoint& from) { return world.WaysInTheirOrder(from); }, PathsIn(world));
}

Outcome CheapestFirst(World& world, const MapPoint& at)
{
	return SearchUntilKnown(at, [&](const MapPoint& from) { return world.CheapestFirst(from); }, PathsIn(world));
}

constexpr Square MIDDLE{512, 512};
const MapPoint AT = MiddleOf(MIDDLE);

void TheNearestWayGoesFirstAndTheOthersKeepTheirOrder()
{
	World world;
	world.Cliff(540, 300, 545, 700);  // in the way to the first of them, the east
	const WaysOut inOrder = world.WaysInTheirOrder(AT);
	const std::optional<std::size_t> nearest = world.Nearest(AT, inOrder);
	EXPECT(nearest.has_value() && *nearest > 0);
	if (!nearest.has_value()) {
		return;
	}
	const WaysOut ways = world.CheapestFirst(AT);
	const auto same = [](const WayOut& one, const WayOut& other) {
		return one.goal.x == other.goal.x && one.goal.z == other.goal.z && one.radius == other.radius;
	};
	EXPECT(same(ways.front(), inOrder[*nearest]));
	std::vector<WayOut> others(inOrder.begin(), inOrder.end());
	others.erase(others.begin() + *nearest);
	EXPECT(std::ranges::equal(ways.begin() + 1, ways.end(), others.begin(), others.end(), same));
}

void AWallOfStructuresIsWalkedAround()
{
	World world;
	for (int z = 380; z < 650; z += 5) {
		world.Structure(530, z, 6);  // too close to each other to pass between
	}
	const WaysOut ways = world.WaysInTheirOrder(AT);
	const std::optional<std::size_t> nearest = world.Nearest(AT, ways);
	EXPECT(nearest.has_value() && ways[*nearest].goal.x < AT.x + 100.f);  // not behind it
	const Outcome before = InTheirOrder(world, AT);
	const Outcome after = CheapestFirst(world, AT);
	EXPECT(SameWork(before.area, after.area) && !after.area.IsWalledIn() && after.paths == 1);
}

void AWalledInBuilderIsSearchedForAsBefore()
{
	World world;
	World::AllAround(MIDDLE, [&](int left, int top) { world.Structure(left, top, 6); });
	EXPECT(!world.Nearest(AT, world.WaysInTheirOrder(AT)).has_value());
	const Outcome before = InTheirOrder(world, AT);
	const Outcome after = CheapestFirst(world, AT);
	EXPECT(after.area.IsWalledIn() && SameWork(before.area, after.area));
	EXPECT(after.paths == WAYS_OUT_TRIED && after.paths == before.paths && after.frames == before.frames);
}

void AWrongGuessChangesNothingButTheCost()
{
	World world;
	World::AllAround(MIDDLE, [&](int left, int top) { world.Wreck(left, top, 6); });
	EXPECT(world.Nearest(AT, world.WaysInTheirOrder(AT)).has_value());  // it knows nothing of wrecks
	const Outcome before = InTheirOrder(world, AT);
	const Outcome after = CheapestFirst(world, AT);
	EXPECT(after.area.IsWalledIn() && SameWork(before.area, after.area));
	EXPECT(after.paths == before.paths && after.frames == before.frames);
}

/* A wrong guess can use up the frame's paths before the way that leads out. The
 * search then goes on in the next frame, whatever the guess would be by then. */
void AWrongGuessCostsOnePathMore()
{
	constexpr std::size_t LEADS_OUT = reason8::PATHS_PER_FRAME - 1;  // the last way of the first frame
	constexpr std::size_t GUESSED = 6;
	const World world;
	const WaysOut inOrder = world.WaysInTheirOrder(AT);
	const auto pathAlong = [&](const MapPoint& from, const WayOut& way, std::int64_t&) {
		const bool leadsOut = way.goal.x == inOrder[LEADS_OUT].goal.x && way.goal.z == inOrder[LEADS_OUT].goal.z;
		return std::vector<MapPoint>{leadsOut ? way.goal : from};
	};
	int timesGuessed = 0;
	const auto guessedAnew = [&](const MapPoint&) {
		WaysOut ways = inOrder;
		reason8::PutFirst(ways, timesGuessed == 0 ? GUESSED : LEADS_OUT + 1);
		++timesGuessed;
		return ways;
	};
	const Outcome before = SearchUntilKnown(AT, [&](const MapPoint&) { return inOrder; }, pathAlong);
	const Outcome after = SearchUntilKnown(AT, guessedAnew, pathAlong);
	EXPECT(!after.area.IsWalledIn() && SameWork(before.area, after.area));
	EXPECT(before.paths == reason8::PATHS_PER_FRAME && before.frames == 1);
	EXPECT(after.paths == before.paths + 1 && after.frames == 2);
	EXPECT(timesGuessed == 1);
}

/* The squares `around` has blocked, of those it holds. */
std::vector<std::pair<int, int>> Blocked(const SquaresAround& around)
{
	std::vector<std::pair<int, int>> blocked;
	const Square middle = around.Middle();
	for (int z = middle.z - reason8::WALK_SQUARES; z <= middle.z + reason8::WALK_SQUARES; ++z) {
		for (int x = middle.x - reason8::WALK_SQUARES; x <= middle.x + reason8::WALK_SQUARES; ++x) {
			if (around.IsBlocked({x, z})) {
				blocked.emplace_back(x, z);
			}
		}
	}
	return blocked;
}

/* Every square from (left, top) to (right, bottom), both included. */
std::vector<std::pair<int, int>> Rectangle(int left, int top, int right, int bottom)
{
	std::vector<std::pair<int, int>> squares;
	for (int z = top; z <= bottom; ++z) {
		for (int x = left; x <= right; ++x) {
			squares.emplace_back(x, z);
		}
	}
	return squares;
}

void AStructureStandsWhereItWasBuiltWhereverItsModelLies()
{
	const auto blockedBy = [](float x, float z, int facing) {
		constexpr int X_SQUARES = 6;
		constexpr int Z_SQUARES = 2;
		SquaresAround around(AT);
		around.Block(x, z, X_SQUARES, Z_SQUARES, facing, UNIT_WIDTH);
		return Blocked(around);
	};
	constexpr float X = 520.f * EXIT_SQUARE_SIZE;
	constexpr float Z = 500.f * EXIT_SQUARE_SIZE;
	// 6 by 2 squares around square corner (520, 500), and one more each way for the unit
	const auto facingSouth = Rectangle(516, 498, 523, 501);
	const auto facingEast = Rectangle(518, 496, 521, 503);
	for (const float offset : {0.f, -0.3f, 0.3f, -3.9f, 3.9f}) {
		EXPECT(blockedBy(X + offset, Z, SOUTH) == facingSouth);
		EXPECT(blockedBy(X, Z + offset, SOUTH) == facingSouth);
		EXPECT(blockedBy(X + offset, Z + offset, EAST) == facingEast);
	}
	for (const float place : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
		EXPECT(blockedBy(place, Z, SOUTH).empty() && blockedBy(X, place, SOUTH).empty());
	}
}

/* Level ground above the water, by square corner and by block. */
struct Terrain {
	static constexpr int SIDE = 256;  // squares

	StartGround heightsAndSlopes{
		.cornerHeights = std::vector<float>((SIDE + 1) * (SIDE + 1), 100.f),
		.slopes = std::vector<float>(SIDE / 2 * (SIDE / 2), 0.f),
	};
	std::array<std::vector<bool>, reason8::TRAVELS> bars;

	Ground Now() const
	{
		return heightsAndSlopes.In({.width = SIDE, .height = SIDE, .cornerHeight = {}, .slopes = {}, .bars = bars});
	}
};

/* What every cell of the map is to the team's sight. */
SightMap SightEverywhere(bool inSight)
{
	constexpr int CELL_SQUARES = 8;
	SightMap sight;
	const std::span<int> cells = sight.Reset(Terrain::SIDE / CELL_SQUARES, Terrain::SIDE / CELL_SQUARES,
		CELL_SQUARES * EXIT_SQUARE_SIZE);
	std::ranges::fill(cells, inSight ? 1 : 0);
	return sight;
}

constexpr MoveClass BOT{.width = UNIT_WIDTH, .maxSlope = 0.3f, .depth = 20.f, .travel = Travel::BOT};

void GroundThatChangedOutOfSightChangesNoGuess()
{
	constexpr Square MIDDLE_OF_TERRAIN{Terrain::SIDE / 2, Terrain::SIDE / 2};
	const MapPoint at = MiddleOf(MIDDLE_OF_TERRAIN);
	const WaysOut ways = reason8::WaysOutFrom(
		at, [](const MapPoint& point) { return point; }, [](const WayOut&) { return true; });
	const Terrain atStart;
	const auto guess = [&](const Terrain& now, bool inSight) {
		const SightMap sight = SightEverywhere(inSight);
		return NearestWayOut(SquaresAround(at), ways, [&](const Square& square) {
			return reason8::CarriesAsKnown(now.Now(), atStart.Now(), sight, BOT, square);
		});
	};
	constexpr std::size_t NORTH = 6;
	const std::optional<std::size_t> untouched = guess(atStart, true);
	EXPECT(untouched.has_value() && untouched != NORTH);

	// dug under water, or raised too steep, on all sides but the north
	Terrain dug;
	Terrain raised;
	for (int z = 0; z < Terrain::SIDE; ++z) {
		for (int x = 0; x < Terrain::SIDE; ++x) {
			const int aside = std::abs(x - MIDDLE_OF_TERRAIN.x);
			if (aside < 8 && z < MIDDLE_OF_TERRAIN.z + 8) {
				continue;
			}
			dug.heightsAndSlopes.cornerHeights[static_cast<std::size_t>(z) * (Terrain::SIDE + 1) + x] = -100.f;
			raised.heightsAndSlopes.slopes[static_cast<std::size_t>(z / 2) * (Terrain::SIDE / 2) + x / 2] = 0.9f;
		}
	}
	for (const Terrain* changed : {&dug, &raised}) {
		EXPECT(guess(*changed, true) == NORTH);
		EXPECT(guess(*changed, false) == untouched);
	}
}

void ABlockPartlyInSightIsJudgedAsAtTheStart()
{
	const Terrain atStart;
	Terrain now;
	std::ranges::fill(now.heightsAndSlopes.slopes, 0.9f);
	SightMap sight;  // a cell for each square
	const std::span<int> cells = sight.Reset(Terrain::SIDE, Terrain::SIDE, EXIT_SQUARE_SIZE);
	std::ranges::fill(cells, 1);
	const auto carries = [&](const Square& square) {
		return reason8::CarriesAsKnown(now.Now(), atStart.Now(), sight, BOT, square);
	};
	EXPECT(!carries({10, 10}));
	cells[11 * Terrain::SIDE + 11] = 0;  // the slope of the block tells of this square too
	EXPECT(carries({10, 10}));
	EXPECT(!carries({12, 10}));
}

/* Reloaded or taken over in the middle of a game, the AI has no such ground. */
void AStartNeverReadIsNotComplete()
{
	const Terrain terrain;
	EXPECT(terrain.Now().Complete());
	EXPECT(!StartGround().In(terrain.Now()).Complete());
}

void RetreatUsesOnlyKnownGroundInsideTheMap()
{
	const Terrain terrain;
	const Ground now = terrain.Now();
	const Ground missing = StartGround().In(now);
	const auto visible = SightEverywhere(true);
	const auto hidden = SightEverywhere(false);
	constexpr float edge = Terrain::SIDE * EXIT_SQUARE_SIZE;
	for (const float outside : {-1.f, edge + 1.f, std::numeric_limits<float>::infinity()}) {
		EXPECT(!reason8::RetreatHeight(now, now, hidden, nullptr, {outside, 0.f}));
		EXPECT(!reason8::RetreatHeight(now, now, hidden, nullptr, {0.f, outside}));
	}
	EXPECT(reason8::RetreatHeight(now, now, hidden, nullptr, {edge, edge}) == 100.f);
	EXPECT(reason8::RetreatHeight(now, missing, visible, nullptr, {80.f, 80.f}) == 100.f);
	EXPECT(reason8::RetreatHeight(now, missing, visible, &BOT, {80.f, 80.f}) == 100.f);
	EXPECT(!reason8::RetreatHeight(now, missing, hidden, &BOT, {80.f, 80.f}));
	EXPECT(!reason8::RetreatHeight(now, missing, hidden, nullptr, {80.f, 80.f}));
}

/* With more ways asked for in vain than a frame has paths, the rest used to
 * wait for a later one. */
void TheAnswerCanComeInAnEarlierFrame()
{
	World world;  // a valley to the north, the sixth way tried leads up it
	world.Cliff(480, 380, 500, 540);
	world.Cliff(524, 380, 544, 540);
	world.Cliff(480, 380, 544, 390);
	world.Cliff(480, 524, 544, 540);
	const Outcome before = InTheirOrder(world, AT);
	const Outcome after = CheapestFirst(world, AT);
	EXPECT(SameWork(before.area, after.area) && !after.area.IsWalledIn());
	EXPECT(before.paths == 6 && before.frames > 1);
	EXPECT(after.paths == 1 && after.frames == 1);
}

void TheWalkStaysOnTheMap()
{
	World world;
	const MapPoint corner = MiddleOf({0, World::SIDE - 1});
	EXPECT(world.Nearest(corner, world.WaysInTheirOrder(corner)).has_value());
	EXPECT(SameWork(InTheirOrder(world, corner).area, CheapestFirst(world, corner).area));
}

/* A map as after 40 minutes: long cliffs with few gaps, and between them blocks
 * of structures in rows that leave lanes, some of them shut, and wrecks. */
World LateGame(std::mt19937& random)
{
	const auto below = [&](int limit) { return static_cast<int>(random() % static_cast<unsigned>(limit)); };
	World world;
	for (int x = 128; x < World::SIDE; x += 128) {
		const int gap = x % 256 == 0 ? 8 : World::SIDE - 40;  // at opposite ends in turn
		world.Cliff(x, 0, x + 4, gap);
		world.Cliff(x, gap + 24, x + 4, World::SIDE);
	}
	for (int blockZ = 16; blockZ + 60 < World::SIDE; blockZ += 100) {
		for (int blockX = 12; blockX + 100 < World::SIDE; blockX += 128) {
			for (int row = 0; row < 4; ++row) {
				for (int column = 0; column < 14; ++column) {
					if (below(12) != 0) {
						world.Structure(blockX + column * 7, blockZ + row * 16, 6);
					}
				}
			}
			for (const int end : {blockX - 2, blockX + 97}) {
				if (below(2) == 0) {
					world.Structure(end, blockZ + 7, 4);
					world.Structure(end, blockZ + 11, 4);
				}
			}
			const int wreckX = blockX + below(100);
			const int wreckZ = blockZ + below(60);
			world.Wreck(wreckX, wreckZ, 2);
		}
	}
	return world;
}

void ALateGameGivesTheSameWorkForLess()
{
	constexpr std::size_t BUILDERS = 200;
	constexpr int WALLED_IN = 10;
	std::mt19937 random(587);
	World world = LateGame(random);
	std::vector<MapPoint> places;
	for (int pen = 0; pen < WALLED_IN; ++pen) {
		const Square middle{66 + 128 * (pen % 7), 292 + 300 * (pen / 7)};
		World::AllAround(middle, [&](int left, int top) { world.Structure(left, top, 6); });
		places.push_back(MiddleOf(middle));
	}
	EXPECT(world.Structures() > 1000);
	while (places.size() < BUILDERS) {
		const Square square{static_cast<int>(random() % World::SIDE), static_cast<int>(random() % World::SIDE)};
		if (world.IsOpen(square)) {
			places.push_back(MiddleOf(square));
		}
	}
	Outcome worstBefore;
	Outcome worstAfter;
	std::size_t walledIn = 0;
	std::size_t sooner = 0;
	const auto keepWorst = [](Outcome& worst, const Outcome& outcome) {
		worst.searched = std::max(worst.searched, outcome.searched);
		worst.milliseconds = std::max(worst.milliseconds, outcome.milliseconds);
	};
	for (const MapPoint& at : places) {
		const Outcome before = InTheirOrder(world, at);
		const Outcome after = CheapestFirst(world, at);
		EXPECT(SameWork(before.area, after.area));
		EXPECT(after.frames <= before.frames && after.paths <= before.paths);
		if (after.area.IsWalledIn()) {
			++walledIn;
			EXPECT(after.frames == before.frames && after.paths == before.paths);
		}
		sooner += after.frames < before.frames ? 1 : 0;
		keepWorst(worstBefore, before);
		keepWorst(worstAfter, after);
	}
	EXPECT(walledIn >= WALLED_IN && walledIn < BUILDERS / 2);
	// squares and not time, which another program on the machine would change
	EXPECT(worstAfter.searched * 10 < worstBefore.searched);
	std::printf("%zu structures, %zu stuck builders, %zu walled in, %zu known in an earlier frame; "
		"the costliest frame: %lld squares, %.2f ms before, %lld squares, %.2f ms after\n",
		world.Structures(), places.size(), walledIn, sooner, static_cast<long long>(worstBefore.searched),
		worstBefore.milliseconds, static_cast<long long>(worstAfter.searched), worstAfter.milliseconds);
}

}  // namespace

int main()
{
	TheNearestWayGoesFirstAndTheOthersKeepTheirOrder();
	AWallOfStructuresIsWalkedAround();
	AWalledInBuilderIsSearchedForAsBefore();
	AWrongGuessChangesNothingButTheCost();
	AWrongGuessCostsOnePathMore();
	AStructureStandsWhereItWasBuiltWhereverItsModelLies();
	GroundThatChangedOutOfSightChangesNoGuess();
	ABlockPartlyInSightIsJudgedAsAtTheStart();
	AStartNeverReadIsNotComplete();
	RetreatUsesOnlyKnownGroundInsideTheMap();
	TheAnswerCanComeInAnEarlierFrame();
	TheWalkStaysOnTheMap();
	ALateGameGivesTheSameWorkForLess();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_way_out_order: all passed\n");
	return EXIT_SUCCESS;
}
