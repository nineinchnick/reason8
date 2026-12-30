/* Tests of what the unified player knows of the ground (UnifiedGround.h) and of the rule
 * for extractors (UnifiedMetal.h). ai/native/test.sh compiles and runs it.
 *
 * GPL-2.0-or-later. */

#include "UnifiedGround.h"
#include "UnifiedMetal.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

namespace {

using namespace reason8::unified;

int failures = 0;

bool Expect(bool condition, const char* what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_unified_ground.cpp:%d: %s\n", line, what);
		++failures;
	}
	return condition;
}
#define EXPECT(condition) Expect((condition), #condition, __LINE__)

constexpr int AI = 0;
constexpr int SQUARES = 32;  // to a side of the map

/* A map of 256 by 256 map units, of which the team sees the left half. */
struct World {
	int frame = 0;
	std::function<float(int column, int row)> corner = [](int, int) { return 10.f; };  // heights as they are now
};
World world;

SSkirmishAICallback Engine()
{
	SSkirmishAICallback engine{};
	engine.Game_getCurrentFrame = [](int) { return world.frame; };
	engine.Map_getWidth = engine.Map_getHeight = [](int) { return SQUARES; };
	engine.Map_getCornersHeightMap = [](int, float* heights, int most) {
		for (int index = 0; heights != nullptr && index < most; ++index) {
			heights[index] = world.corner(index % (SQUARES + 1), index / (SQUARES + 1));
		}
		return (SQUARES + 1) * (SQUARES + 1);
	};
	engine.Map_getElevationAt = [](int, float x, float z) {
		return world.corner(static_cast<int>(x / GROUND_SQUARE), static_cast<int>(z / GROUND_SQUARE));
	};
	engine.Mod_getLosMipLevel = [](int) { return 0; };
	engine.Map_getLosMap = [](int, int* cells, int most) {
		for (int index = 0; index < most; ++index) {
			cells[index] = index % SQUARES < SQUARES / 2 ? 1 : 0;
		}
		return most;
	};
	return engine;
}

const SSkirmishAICallback ENGINE = Engine();
const std::vector<Point> NO_VENTS;
constexpr Point SEEN = {64.f, 128.f};
constexpr Point UNSEEN = {192.f, 128.f};
constexpr BuildingShape HOUSE = {.columns = 4, .rows = 4, .mostSlant = 5.f, .leastDepth = -10000.f, .mostDepth = 0.f};

KnownGround GroundFrom(std::function<float(int, int)> corner)
{
	world = {.frame = 0, .corner = std::move(corner)};
	return KnownGround(&ENGINE, AI);
}

/* The engine's snap: to the lines of the 16 map unit grid for an even footprint and to the
 * middles between them for an odd one, by each axis alone. */
void TestTheBuildGrid()
{
	EXPECT((SiteFor({.columns = 4, .rows = 4}, {103.f, 104.f}) == Point{96.f, 112.f}));
	EXPECT((SiteFor({.columns = 6, .rows = 6}, {95.f, 96.f}) == Point{88.f, 104.f}));
	EXPECT((SiteFor({.columns = 6, .rows = 4}, {100.f, 100.f}) == Point{104.f, 96.f}));
}

/* Ground that changed is news only where the team looks. */
void TestHeights()
{
	const KnownGround ground = GroundFrom([](int column, int) { return static_cast<float>(column); });
	world.frame = 100;
	world.corner = [](int, int) { return 500.f; };
	EXPECT(ground.HeightAt(SEEN) == 500.f && ground.HeightAt(UNSEEN) == 24.f);
	EXPECT(ground.HeightAt({196.f, 130.f}) == 24.5f && ground.HeightAt({199.f, 135.f}) == 24.875f);
	EXPECT(ground.HeightAt({256.f, 256.f}) == 32.f);

	const KnownGround late(&ENGINE, AI);  // an AI that takes over in the middle of a game
	EXPECT(late.HeightAt(SEEN) == 500.f && late.HeightAt(UNSEEN) == 0.f);
}

void TestCraters()
{
	const auto flat = [](int, int) { return 10.f; };
	const auto cratered = [](int column, int) { return column % 2 == 0 ? 10.f : -90.f; };
	const KnownGround ground = GroundFrom(flat);
	EXPECT(ground.SeesSite(HOUSE, SEEN) && !ground.SeesSite(HOUSE, UNSEEN) && !ground.SeesSite(HOUSE, {120.f, 128.f}));
	world.corner = cratered;
	EXPECT(ground.Carries(HOUSE, UNSEEN, NO_VENTS) && !ground.Carries(HOUSE, SEEN, NO_VENTS));
	EXPECT(!ground.Carries(HOUSE, {128.f, 128.f}, NO_VENTS));  // half of it is in sight

	const KnownGround rough = GroundFrom(cratered);
	world.corner = flat;  // levelled since, out of sight
	EXPECT(!rough.Carries(HOUSE, UNSEEN, NO_VENTS) && rough.Carries(HOUSE, SEEN, NO_VENTS));

	// A square whose center is in sight (x=124) must not read an unseen corner on its edge (x=128).
	const KnownGround edge = GroundFrom(flat);
	world.corner = [](int column, int) { return column >= 16 ? -90.f : 10.f; };
	EXPECT(edge.Carries(HOUSE, {112.f, 128.f}, NO_VENTS));
}

void TestTerrain()
{
	const auto carries = [](const BuildingShape& shape, std::function<float(int, int)> corner, Point site = UNSEEN) {
		return GroundFrom(std::move(corner)).Carries(shape, site, NO_VENTS);
	};
	const auto at = [](float height) { return [height](int, int) { return height; }; };
	const auto slope = [](float rise) { return [rise](int column, int) { return 100.f + rise * column; }; };
	// two squares of the footprint lie to each side of the one its height is taken from, or one and three
	EXPECT(carries(HOUSE, slope(2.4f)) && !carries(HOUSE, slope(2.6f)));
	EXPECT(!carries(HOUSE, at(-1.f)));

	BuildingShape shipyard = HOUSE;
	shipyard.leastDepth = 30.f;
	shipyard.mostDepth = 100.f;
	shipyard.waterline = 2.f;
	shipyard.floats = true;
	EXPECT(carries(shipyard, at(-50.f)) && !carries(shipyard, at(-20.f)) && !carries(shipyard, at(-150.f)));
	const auto seabed = [](int column, int) { return -40.f - 20.f * (column % 3); };
	EXPECT(carries(shipyard, seabed));  // what floats does not mind it
	shipyard.floats = false;
	EXPECT(!carries(shipyard, seabed));

	EXPECT(carries(HOUSE, at(10.f), {240.f, 240.f}) && !carries(HOUSE, at(10.f), {248.f, 128.f}));
	EXPECT(!carries(HOUSE, at(10.f), {192.f, 8.f}));
}

void TestVents()
{
	const KnownGround ground = GroundFrom([](int, int) { return 10.f; });
	BuildingShape plant = HOUSE;
	plant.needsVent = true;
	EXPECT(!ground.Carries(plant, UNSEEN, NO_VENTS));
	EXPECT(ground.Carries(plant, UNSEEN, std::vector<Point>{{20.f, 20.f}, {203.f, 128.f}}));
	EXPECT(!ground.Carries(plant, UNSEEN, std::vector<Point>{{204.f, 128.f}}));
}

/* A map of 20 metal squares to a side with metal in `squares`. */
MetalSpots SpotsIn(const std::vector<std::pair<int, int>>& squares, float radius = 80.f)
{
	constexpr int side = 20;
	std::vector<short> metal(side * side);
	for (const auto& [column, row] : squares) {
		metal[row * side + column] = 1;
	}
	return {metal, side, radius};
}

/* An L of squares that touch, one of them at a corner only, is one spot, and its place is
 * the middle of the rectangle around it. */
void TestMetalSpots()
{
	const MetalSpots spots = SpotsIn({{3, 3}, {3, 4}, {4, 5}, {12, 3}, {0, 10}, {19, 19}});
	if (!EXPECT(spots.All().size() == 2)) {
		return;
	}
	EXPECT(spots.All()[0].rows.size() == 3 && (spots.All()[0].place == Point{64.f, 72.f}));
	EXPECT((spots.All()[1].place == Point{200.f, 56.f}));
}

/* The game's gadget asks for every square of the nearest spot within the extractor's
 * radius and one square more, and for no other extractor of the side on that spot. */
void TestWhereExtractorsGo()
{
	const std::vector<Point> none;
	const MetalSpots one = SpotsIn({{5, 5}});  // its middle at (88, 88), reached from under 96 away
	EXPECT(one.Takes({88.f, 88.f}, none) && one.Takes({183.f, 88.f}, none) && !one.Takes({184.f, 88.f}, none));
	EXPECT(one.Takes({155.f, 155.f}, none) && !one.Takes({156.f, 156.f}, none));
	const MetalSpots two = SpotsIn({{5, 5}, {15, 5}});
	EXPECT(two.Takes({167.f, 88.f}, none) && two.Takes({170.f, 88.f}, none));

	const std::vector<Point> standing = {{88.f, 96.f}};
	EXPECT(!one.Takes({88.f, 88.f}, standing) && one.Takes({88.f, 96.f}, standing));
	const std::vector<Point> elsewhere = {{88.f, 169.f}};
	EXPECT(one.Takes({88.f, 88.f}, elsewhere));
	EXPECT(!SpotsIn({}).Takes({88.f, 88.f}, none));

	// metal everywhere: the game has no spots there and lets extractors stand anywhere
	std::vector<std::pair<int, int>> field;
	for (int column = 1; column < 19; ++column) {
		field.emplace_back(column, 8);
	}
	EXPECT(SpotsIn(field, 40.f).Takes({300.f, 300.f}, none));
}

}  // namespace

int main()
{
	TestTheBuildGrid();
	TestHeights();
	TestCraters();
	TestTerrain();
	TestVents();
	TestMetalSpots();
	TestWhereExtractorsGo();
	if (failures > 0) {
		std::fprintf(stderr, "test_unified_ground: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_unified_ground: ok");
	return 0;
}
