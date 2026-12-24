/* Tests of FactoryExit.h without the engine: on small grounds, and on the
 * ground of the factories the bot built facing a cliff in saved games
 * (tests/models/factory_exits.json: the slopes of the maps around them, and
 * the facings an independent model of the engine's rules found clear).
 * ai/native/test.sh compiles and runs it. GPL-2.0-or-later. */

#include "FactoryExit.h"
#include "SiteSearch.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using reason8::EnclosedGround;
using reason8::Exit;
using reason8::ExitOf;
using reason8::FaceAWayOut;
using reason8::FacedSite;
using reason8::Facings;
using reason8::FacingsFrom;
using reason8::FactoryExits;
using reason8::Ground;
using reason8::MoveClass;
using reason8::RankedFacings;
using reason8::Travel;
using reason8::Yard;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_factory_exit.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

constexpr int SOUTH = 0;
constexpr int EAST = 1;
constexpr int NORTH = 2;
constexpr int WEST = 3;

constexpr float CLIFF = 0.5f;
constexpr MoveClass TANK{.width = 5, .maxSlope = 0.109f, .depth = 20.f, .travel = Travel::TANK};
constexpr MoveClass BOT{.width = 3, .maxSlope = 0.6f, .depth = 20.f, .travel = Travel::BOT};
constexpr MoveClass HOVERCRAFT{.width = 5, .maxSlope = 0.161f, .depth = 0.f, .travel = Travel::HOVER};
constexpr MoveClass BOAT{.width = 5, .maxSlope = 1.f, .depth = 8.f, .travel = Travel::SHIP};

/* Walls behind and to both sides, as most factories have: "o" stands in the
 * way. Two rows of squares to a letter, facing south. */
const std::vector<std::string> PLANT = {
	"oooooo",
	"oooooo",
	"oeeeeo",
	"oeeeeo",
	"oeeeeo",
	"oeeeeo",
};

struct Place {
	float x;
	float z;

	bool operator==(const Place&) const = default;
};

/* A map `squares` wide and high, flat land until it is changed. */
struct TestGround {
	explicit TestGround(int squares)
		: squares(squares), corners((squares + 1) * (squares + 1), 100.f), slopes(squares / 2 * (squares / 2), 0.f) {}

	/* Squares x1 to x2 and z1 to z2, the last ones left out. */
	void Slope(int x1, int z1, int x2, int z2, float slope)
	{
		for (int z = z1 / 2; z < z2 / 2; ++z) {
			for (int x = x1 / 2; x < x2 / 2; ++x) {
				slopes[z * (squares / 2) + x] = slope;
			}
		}
	}

	/* The corners of those squares, which are corners of the ones around them too. */
	void Height(int x1, int z1, int x2, int z2, float height)
	{
		for (int z = z1; z <= z2; ++z) {
			for (int x = x1; x <= x2; ++x) {
				Corner(x, z) = height;
			}
		}
	}

	float& Corner(int x, int z) { return corners[z * (squares + 1) + x]; }

	/* A terrain type in those squares that stops units travelling this way. */
	void Bar(Travel travel, int x1, int z1, int x2, int z2)
	{
		std::vector<bool>& barred = bars[static_cast<std::size_t>(travel)];
		barred.resize(slopes.size());
		for (int z = z1 / 2; z < z2 / 2; ++z) {
			for (int x = x1 / 2; x < x2 / 2; ++x) {
				barred[z * (squares / 2) + x] = true;
			}
		}
	}

	Ground View() const
	{
		return {
			.width = squares,
			.height = squares,
			.cornerHeight = [this](int x, int z) { return corners[z * (squares + 1) + x]; },
			.slopes = slopes,
			.bars = bars,
			.waterDamage = waterDamage,
		};
	}

	int squares;
	std::vector<float> corners;
	std::vector<float> slopes;
	std::array<std::vector<bool>, reason8::TRAVELS> bars;
	float waterDamage = 0.f;
};

/* The yard of `rows` (facing south) turned to `facing`, as the engine's
 * UnitDef_getYardMap turns it. */
Yard Turned(const std::vector<std::string>& rows, int facing)
{
	const int depth = 2 * static_cast<int>(rows.size());
	const int width = 2 * static_cast<int>(rows.front().size());
	const bool sideways = facing % 2 == 1;
	const int turnedWidth = sideways ? depth : width;
	std::vector<bool> walls(width * depth);
	for (int z = 0; z < depth; ++z) {
		for (int x = 0; x < width; ++x) {
			const char square = rows[z / 2][x / 2];
			int column = x;
			int row = z;
			switch (facing) {
				case EAST: column = z; row = width - 1 - x; break;
				case NORTH: column = width - 1 - x; row = depth - 1 - z; break;
				case WEST: column = depth - 1 - z; row = x; break;
				default: break;
			}
			walls[row * turnedWidth + column] = square != 'e' && square != 'y' && square != 'c';
		}
	}
	return Yard(turnedWidth, sideways ? width : depth, walls);
}

FactoryExits Factory(const std::vector<std::string>& rows, const std::vector<MoveClass>& products)
{
	FactoryExits exits;
	for (int facing = 0; facing < reason8::FACINGS; ++facing) {
		exits.yards[facing] = Turned(rows, facing);
	}
	for (const MoveClass& product : products) {
		exits.Add(product);
	}
	return exits;
}

bool HasWayOut(const Ground& ground, const FactoryExits& exits, int facing, float x, float z)
{
	EnclosedGround enclosed;
	return ExitOf(ground, enclosed, exits, facing, x, z) == Exit::OPEN;
}

/* The first of `places` that lets units out: what the library's search does
 * with BARb's site finder. The structure can stand at each of them and at the
 * sites around whichever way it faces, but for `refusedFacing` at the place
 * itself. Turned, the finder gives the sites around before the place, which
 * is `shift` map units off along each axis for a footprint that needs it. */
std::optional<FacedSite<Place>> Placed(const Ground& ground, const FactoryExits& exits, const std::vector<Place>& places,
	const Facings& facings, int refusedFacing = -1, float shift = 0.f)
{
	EnclosedGround enclosed;
	for (const Place& place : places) {
		const auto faced = FaceAWayOut(place, facings,
			[&](const Place& at, int facing) { return ExitOf(ground, enclosed, exits, facing, at.x, at.z); },
			[&](int facing, const auto& accepts) -> std::optional<Place> {
				const Place here{place.x + shift, place.z - shift};
				for (const Place& at : {Place{here.x - 16.f, here.z - 16.f}, Place{here.x - 16.f, here.z},
						Place{here.x, here.z - 16.f}, here}) {
					if (!(facing == refusedFacing && at == here) && accepts(at)) {
						return at;
					}
				}
				return std::nullopt;
			});
		if (faced.has_value()) {
			return faced;
		}
	}
	return std::nullopt;
}

constexpr int MAP_SQUARES = 256;
constexpr Place MIDDLE{1024.f, 1024.f};  // square 128: a plant of 12 squares stands on 122 to 133

void OnOpenGroundThePolicysFacingIsKept()
{
	const TestGround flat(MAP_SQUARES);
	const FactoryExits plant = Factory(PLANT, {TANK, BOT});
	for (int facing = 0; facing < reason8::FACINGS; ++facing) {
		const auto placed = Placed(flat.View(), plant, {MIDDLE}, FacingsFrom(facing));
		EXPECT(placed.has_value() && placed->position == MIDDLE && placed->facing == facing);
	}
}

void ACliffBesideOrBehindChangesNothing()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 100, MAP_SQUARES, 122, CLIFF);  // to the north, behind it
	ground.Slope(134, 100, 160, 134, CLIFF);        // to the east
	const auto placed = Placed(ground.View(), Factory(PLANT, {TANK}), {MIDDLE}, {SOUTH, NORTH, EAST, WEST});
	EXPECT(placed.has_value() && placed->facing == SOUTH);
}

void AFactoryFacingACliffIsTurnedWhereItStands()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 134, MAP_SQUARES, 146, CLIFF);  // all along its southern side
	const FactoryExits plant = Factory(PLANT, {TANK});
	EXPECT(!HasWayOut(ground.View(), plant, SOUTH, MIDDLE.x, MIDDLE.z));
	const Place farther{1024.f, 512.f};
	const auto placed = Placed(ground.View(), plant, {MIDDLE, farther}, {SOUTH, WEST, NORTH, EAST});
	EXPECT(placed.has_value() && placed->position == MIDDLE && placed->facing == WEST);
	// where it cannot stand facing west, the policy's next facing there and not a site beside it
	const auto next = Placed(ground.View(), plant, {MIDDLE, farther}, {SOUTH, WEST, NORTH, EAST}, WEST);
	EXPECT(next.has_value() && next->position == MIDDLE && next->facing == NORTH);
	// half a square of BARb's grid off is where a turned footprint of uneven sides stands
	const auto shifted = Placed(ground.View(), plant, {MIDDLE, farther}, {SOUTH, WEST, NORTH, EAST}, -1, 8.f);
	EXPECT(shifted.has_value() && shifted->facing == WEST && std::abs(shifted->position.x - MIDDLE.x) == 8.f
		&& std::abs(shifted->position.z - MIDDLE.z) == 8.f);
}

void ASiteWithCliffsAllAroundIsLeftForTheNext()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(110, 110, 146, 146, CLIFF);
	ground.Slope(120, 120, 136, 136, 0.f);
	const FactoryExits plant = Factory(PLANT, {TANK});
	for (int facing = 0; facing < reason8::FACINGS; ++facing) {
		EXPECT(!HasWayOut(ground.View(), plant, facing, MIDDLE.x, MIDDLE.z));
	}
	const Place next{1024.f, 512.f};
	const auto placed = Placed(ground.View(), plant, {MIDDLE, next}, FacingsFrom(EAST));
	EXPECT(placed.has_value() && placed->position == next && placed->facing == EAST);
	EXPECT(!Placed(ground.View(), plant, {MIDDLE}, FacingsFrom(EAST)).has_value());
}

void EnclosedGroundIsFoundOnceForEveryPlaceOnIt()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(100, 100, 156, 156, CLIFF);
	ground.Slope(110, 110, 146, 146, 0.f);
	const FactoryExits plant = Factory(PLANT, {BOT, TANK});
	EnclosedGround enclosed;
	EXPECT(ExitOf(ground.View(), enclosed, plant, SOUTH, MIDDLE.x, MIDDLE.z) == Exit::ENCLOSED);
	const TestGround flat(MAP_SQUARES);  // what was found is not looked at again until the ground is read again
	EXPECT(ExitOf(flat.View(), enclosed, plant, EAST, MIDDLE.x + 32.f, MIDDLE.z) == Exit::ENCLOSED);
	EXPECT(ExitOf(flat.View(), enclosed, plant, EAST, MIDDLE.x, 512.f) == Exit::OPEN);  // outside it
	EXPECT(ExitOf(flat.View(), enclosed, Factory(PLANT, {BOT}), EAST, MIDDLE.x, MIDDLE.z) == Exit::OPEN);  // bots climb out
	enclosed.Clear();
	EXPECT(ExitOf(flat.View(), enclosed, plant, EAST, MIDDLE.x, MIDDLE.z) == Exit::OPEN);
	ground.Slope(100, 100, 156, 122, 0.f);  // a way out to the north only
	EXPECT(ExitOf(ground.View(), enclosed, plant, NORTH, MIDDLE.x, MIDDLE.z) == Exit::OPEN);
	ground.Slope(100, 134, 156, 156, CLIFF);
	EXPECT(ExitOf(ground.View(), enclosed, plant, SOUTH, MIDDLE.x, MIDDLE.z) == Exit::BLOCKED);  // turning helps
}

/* A plateau 80 squares wide: from its middle its edges are nearer than a unit
 * has to get, from a site near one edge the far one is not. */
void WhereTheFactoryStandsDecidesWhetherAPlateauIsWideEnough()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 0, MAP_SQUARES, MAP_SQUARES, CLIFF);
	ground.Slope(88, 88, 168, 168, 0.f);
	const Ground view = ground.View();
	const FactoryExits plant = Factory(PLANT, {TANK});
	const Place edge{768.f, 1024.f};  // square 96
	for (const bool middleFirst : {true, false}) {
		EnclosedGround enclosed;
		const auto exitAt = [&](const Place& place) { return ExitOf(view, enclosed, plant, EAST, place.x, place.z); };
		if (middleFirst) {
			EXPECT(exitAt(MIDDLE) == Exit::ENCLOSED);
		}
		EXPECT(exitAt(edge) == Exit::OPEN);
		EXPECT(exitAt(MIDDLE) == Exit::ENCLOSED);
		EXPECT(exitAt(edge) == Exit::OPEN);
	}
	// a unit is out 48 squares from the centre: the first square at which one side reaches that far
	EnclosedGround enclosed;
	EXPECT(ExitOf(view, enclosed, plant, EAST, 120.f * 8.f, MIDDLE.z) == Exit::ENCLOSED);
	EXPECT(ExitOf(view, enclosed, plant, EAST, 119.f * 8.f, MIDDLE.z) == Exit::OPEN);
}

void EveryProductHasToGetOut()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 134, MAP_SQUARES, 146, CLIFF);
	const Ground view = ground.View();
	EXPECT(HasWayOut(view, Factory(PLANT, {BOT}), SOUTH, MIDDLE.x, MIDDLE.z));  // it climbs
	EXPECT(!HasWayOut(view, Factory(PLANT, {BOT, TANK}), SOUTH, MIDDLE.x, MIDDLE.z));
}

void AWideUnitDoesNotFitWhereANarrowOneDoes()
{
	// two squares of flat ground along the plant's front: only a unit whose
	// middle can keep to them passes the plant's corners
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 136, MAP_SQUARES, 150, CLIFF);
	const Ground view = ground.View();
	MoveClass narrow = TANK;
	narrow.width = 3;
	EXPECT(HasWayOut(view, Factory(PLANT, {narrow}), SOUTH, MIDDLE.x, MIDDLE.z));
	EXPECT(!HasWayOut(view, Factory(PLANT, {TANK}), SOUTH, MIDDLE.x, MIDDLE.z));
}

void AircraftNeedNoWayOut()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 0, MAP_SQUARES, MAP_SQUARES, 1.f);
	const FactoryExits airPlant = Factory(PLANT, {});  // the engine has no move class for aircraft
	const auto placed = Placed(ground.View(), airPlant, {MIDDLE}, FacingsFrom(NORTH));
	EXPECT(placed.has_value() && placed->position == MIDDLE && placed->facing == NORTH);
}

void ShipsNeedWaterAndHovercraftCrossIt()
{
	TestGround ground(MAP_SQUARES);
	ground.Height(0, 0, MAP_SQUARES, 160, -30.f);  // a sea with its shore to the south
	const FactoryExits shipyard = Factory(PLANT, {BOAT});
	EXPECT(HasWayOut(ground.View(), shipyard, SOUTH, MIDDLE.x, MIDDLE.z));  // along the shore
	ground.Height(0, 134, MAP_SQUARES, 160, -5.f);  // too shallow for it
	EXPECT(!HasWayOut(ground.View(), shipyard, SOUTH, MIDDLE.x, MIDDLE.z));
	EXPECT(HasWayOut(ground.View(), shipyard, NORTH, MIDDLE.x, MIDDLE.z));
	ground.Slope(0, 134, MAP_SQUARES, 160, CLIFF);  // steep under water
	EXPECT(HasWayOut(ground.View(), Factory(PLANT, {HOVERCRAFT}), SOUTH, MIDDLE.x, MIDDLE.z));
	ground.Height(0, 134, MAP_SQUARES, 160, 5.f);
	EXPECT(!HasWayOut(ground.View(), Factory(PLANT, {HOVERCRAFT}), SOUTH, MIDDLE.x, MIDDLE.z));
}

/* CMoveMath::GetPosSpeedMod takes the highest corner of a square. */
void TheHighestCornerOfASquareDecides()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(0, 0, MAP_SQUARES, MAP_SQUARES, CLIFF);
	ground.Height(0, 0, MAP_SQUARES, MAP_SQUARES, -30.f);
	MoveClass wader = BOT;  // climbs this slope
	EXPECT(ground.View().Carries(BOAT, 20, 20));
	EXPECT(ground.View().Carries(HOVERCRAFT, 20, 20));
	EXPECT(!ground.View().Carries(wader, 20, 20));
	for (const auto& [x, z] : {std::pair{20, 20}, {21, 20}, {20, 21}, {21, 21}}) {
		TestGround shore = ground;
		shore.Corner(x, z) = 1.f;  // on average the square is still 22 under water
		EXPECT(!shore.View().Carries(BOAT, 20, 20));
		EXPECT(!shore.View().Carries(HOVERCRAFT, 20, 20));
		EXPECT(shore.View().Carries(wader, 20, 20));
	}
	// a shelf along the shore: its squares are deep enough but for one row of corners
	TestGround shelf(MAP_SQUARES);
	shelf.Height(0, 0, MAP_SQUARES, MAP_SQUARES, -30.f);
	EXPECT(HasWayOut(shelf.View(), Factory(PLANT, {BOAT}), SOUTH, MIDDLE.x, MIDDLE.z));
	shelf.Height(0, 136, MAP_SQUARES, 136, -7.f);
	EXPECT(!HasWayOut(shelf.View(), Factory(PLANT, {BOAT}), SOUTH, MIDDLE.x, MIDDLE.z));
	EXPECT(HasWayOut(shelf.View(), Factory(PLANT, {BOAT}), NORTH, MIDDLE.x, MIDDLE.z));
}

void DepthsAndShoresAreTheEnginesToTheUnit()
{
	TestGround ground(MAP_SQUARES);
	const auto carries = [&](const MoveClass& move, float height) {
		ground.Height(0, 0, MAP_SQUARES, MAP_SQUARES, height);
		return ground.View().Carries(move, 20, 20);
	};
	EXPECT(carries(TANK, -20.f) && !carries(TANK, -20.5f));
	EXPECT(carries(BOAT, -8.f) && !carries(BOAT, -7.5f));
	ground.Slope(0, 0, MAP_SQUARES, MAP_SQUARES, CLIFF);
	EXPECT(carries(HOVERCRAFT, -0.5f) && !carries(HOVERCRAFT, 0.f));
}

void DeadlyWaterStopsAllButShips()
{
	TestGround ground(MAP_SQUARES);
	ground.Height(0, 134, MAP_SQUARES, 146, -10.f);  // a river in front
	const auto crosses = [&](const MoveClass& move, float damage) {
		ground.waterDamage = damage;
		return HasWayOut(ground.View(), Factory(PLANT, {move}), SOUTH, MIDDLE.x, MIDDLE.z);
	};
	EXPECT(crosses(TANK, 999.f) && !crosses(TANK, 1000.f));
	EXPECT(crosses(BOT, 999.f) && !crosses(BOT, 1000.f));
	EXPECT(crosses(HOVERCRAFT, 9999.f) && !crosses(HOVERCRAFT, 10000.f));
	ground.Height(0, 0, MAP_SQUARES, MAP_SQUARES, -10.f);
	EXPECT(crosses(BOAT, 10000.f));
	ground.Height(0, 0, MAP_SQUARES, MAP_SQUARES, 0.f);  // dry land beside such water
	EXPECT(crosses(TANK, 10000.f) && crosses(HOVERCRAFT, 10000.f));
}

void TerrainThatStopsOneWayOfTravelStopsOnlyThat()
{
	const std::vector<MoveClass> classes = {TANK, BOT, HOVERCRAFT, BOAT};
	for (const MoveClass& barred : classes) {
		TestGround ground(MAP_SQUARES);
		ground.Bar(barred.travel, 0, 134, MAP_SQUARES, 140);
		for (const MoveClass& move : classes) {
			ground.Height(0, 0, MAP_SQUARES, MAP_SQUARES, move == BOAT ? -10.f : 10.f);
			const FactoryExits plant = Factory(PLANT, {move});
			EXPECT(HasWayOut(ground.View(), plant, SOUTH, MIDDLE.x, MIDDLE.z) == (move != barred));
			EXPECT(HasWayOut(ground.View(), plant, NORTH, MIDDLE.x, MIDDLE.z));
		}
	}
}

void AUnitTheYardsGroundDoesNotCarryTellsNothing()
{
	const TestGround land(MAP_SQUARES);
	EXPECT(HasWayOut(land.View(), Factory(PLANT, {TANK, BOAT}), SOUTH, MIDDLE.x, MIDDLE.z));
}

void AUnitWithoutRoomOnTheYardsGroundIsBlocked()
{
	TestGround ground(MAP_SQUARES);
	ground.Slope(124, 126, 132, 134, CLIFF);  // flat only under the walls
	const FactoryExits plant = Factory(PLANT, {TANK});
	EnclosedGround enclosed;
	EXPECT(ExitOf(ground.View(), enclosed, plant, SOUTH, MIDDLE.x, MIDDLE.z) == Exit::BLOCKED);
	const auto placed = Placed(ground.View(), plant, {MIDDLE}, {SOUTH, NORTH, EAST, WEST});
	EXPECT(placed.has_value() && placed->facing == NORTH);  // its yard lies on the flat part
}

/* As one unit of Legion's amphibious lab is: 9 squares in a yard of 8. The
 * factory can be built, but not facing a cliff. */
void AUnitWiderThanItsYardOnlyNeedsTheGround()
{
	MoveClass wide = TANK;
	wide.width = 9;
	const FactoryExits plant = Factory(PLANT, {wide});
	EXPECT(plant.products.size() == 1 && plant.products.front().width == 7);
	TestGround ground(MAP_SQUARES);
	EXPECT(HasWayOut(ground.View(), plant, SOUTH, MIDDLE.x, MIDDLE.z));
	ground.Slope(0, 134, MAP_SQUARES, 146, CLIFF);
	EXPECT(!HasWayOut(ground.View(), plant, SOUTH, MIDDLE.x, MIDDLE.z));
	EXPECT(HasWayOut(ground.View(), plant, NORTH, MIDDLE.x, MIDDLE.z));
}

void TheEdgeOfTheMapIsNoWayOut()
{
	const TestGround flat(MAP_SQUARES);
	const FactoryExits plant = Factory(PLANT, {TANK});
	for (const Place corner : {Place{48.f, 48.f}, Place{2000.f, 2000.f}}) {
		// its walls end at the map's edge: facing the edge leaves no room to turn
		const int towardsEdge = corner.x < 1000.f ? NORTH : SOUTH;
		EXPECT(!HasWayOut(flat.View(), plant, towardsEdge, corner.x, corner.z));
		const auto placed = Placed(flat.View(), plant, {corner}, FacingsFrom(towardsEdge));
		EXPECT(placed.has_value() && placed->facing == (towardsEdge + 2) % reason8::FACINGS);
	}
}

void FacingsComeInThePolicysOrder()
{
	const float scores[] = {0.1f, 2.f, -1.f, 0.5f};
	EXPECT((RankedFacings(scores) == Facings{EAST, WEST, SOUTH, NORTH}));
	const float equal[] = {1.f, 3.f, 1.f, 3.f};
	EXPECT((RankedFacings(equal) == Facings{EAST, WEST, SOUTH, NORTH}));
	const float broken = std::numeric_limits<float>::quiet_NaN();
	const float someBroken[] = {broken, 1.f, broken, 2.f};
	EXPECT((RankedFacings(someBroken) == Facings{WEST, EAST, SOUTH, NORTH}));
	const float worst[] = {broken, -std::numeric_limits<float>::infinity(), 0.f, broken};
	EXPECT((RankedFacings(worst) == Facings{NORTH, EAST, SOUTH, WEST}));
	const float allBroken[] = {broken, broken, broken, broken};
	EXPECT((RankedFacings(allBroken) == Facings{SOUTH, EAST, NORTH, WEST}));
	EXPECT((FacingsFrom(WEST) == Facings{WEST, EAST, NORTH, SOUTH}));
}

/* A search whose probe ran out of budget while it turned factories did not
 * look everywhere: it is refused, not remembered as finding nothing. */
void ASearchThatCouldNotTurnEveryFactoryIsRefused()
{
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	const reason8::SiteMap map{.width = 8192, .height = 8192};
	const std::int64_t dense = reason8::PositionsWithin(reason8::POLICY_SITE_RADIUS);
	const auto search = [&](reason8::SiteSearchBudget& budget, int frame) {
		return reason8::RunSiteSearch(budget, unplaceable, 1, 1, map, 4096.f, 4096.f, reason8::POLICY_SITE_RADIUS, 0.f, true,
			frame, [&](reason8::SiteProbe) {
				for (int blocked = 0; blocked < 3; ++blocked) {
					budget.Take(frame, reason8::PositionsWithin(reason8::CELL_SITE_RADIUS));
				}
				return false;
			});
	};
	reason8::SiteSearchBudget tight(dense + 4, 80000);
	EXPECT(search(tight, 10) == reason8::SearchEnd::REFUSED);
	EXPECT(unplaceable.Size() == 0);
	reason8::SiteSearchBudget enough(dense + 12, 80000);
	EXPECT(search(enough, 11) == reason8::SearchEnd::NONE);
	EXPECT(unplaceable.Size() == 1);
}

Travel TravelNamed(const std::string& name)
{
	if (name == "tank") {
		return Travel::TANK;
	}
	if (name == "bot") {
		return Travel::BOT;
	}
	EXPECT(name == "hover");
	return Travel::HOVER;
}

void TheRecordedFactoriesTurnFromTheirCliffs(const std::string& path)
{
	std::ifstream file(path);
	Json::Value root;
	Json::CharReaderBuilder reader;
	std::string errors;
	if (!file || !Json::parseFromStream(reader, file, &root, &errors)) {
		Expect(false, "cannot read " + path + ": " + errors, __LINE__);
		return;
	}
	EXPECT(root["sites"].size() == 7);
	for (const Json::Value& site : root["sites"]) {
		const std::string name = site["game"].asString() + " " + site["factory"].asString();
		TestGround ground(root["squares"].asInt());
		std::size_t square = 0;
		for (const Json::Value& row : site["slopes"]) {
			std::istringstream values(row.asString());
			for (int thousandths; values >> thousandths; ++square) {
				ground.slopes.at(square) = thousandths / 1000.f;
			}
		}
		Expect(square == ground.slopes.size(), name + ": every slope is given", __LINE__);
		std::vector<std::string> yard;
		for (const Json::Value& row : site["yard"]) {
			yard.push_back(row.asString());
		}
		std::vector<MoveClass> products;
		for (const Json::Value& product : site["products"]) {
			products.push_back({
				.width = product["width"].asInt(),
				.maxSlope = product["max_slope"].asFloat(),
				.depth = product["depth"].asFloat(),
				.travel = TravelNamed(product["travel"].asString()),
			});
		}
		const FactoryExits exits = Factory(yard, products);
		const Place place{site["x"].asFloat(), site["z"].asFloat()};
		std::vector<int> clear;
		for (int facing = 0; facing < reason8::FACINGS; ++facing) {
			if (HasWayOut(ground.View(), exits, facing, place.x, place.z)) {
				clear.push_back(facing);
			}
		}
		std::vector<int> expected;
		for (const Json::Value& facing : site["clear_facings"]) {
			expected.push_back(facing.asInt());
		}
		Expect(clear == expected, name + ": the clear facings are the ones found independently", __LINE__);
		const int cliff = site["facing"].asInt();
		const auto placed = Placed(ground.View(), exits, {place}, FacingsFrom(cliff));
		Expect(placed.has_value() && placed->position == place && placed->facing != cliff
				&& std::ranges::find(expected, placed->facing) != expected.end(),
			name + ": turned from the cliff where it stands", __LINE__);
	}
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_factory_exit factory_exits.json\n");
		return EXIT_FAILURE;
	}
	OnOpenGroundThePolicysFacingIsKept();
	ACliffBesideOrBehindChangesNothing();
	AFactoryFacingACliffIsTurnedWhereItStands();
	ASiteWithCliffsAllAroundIsLeftForTheNext();
	EnclosedGroundIsFoundOnceForEveryPlaceOnIt();
	WhereTheFactoryStandsDecidesWhetherAPlateauIsWideEnough();
	EveryProductHasToGetOut();
	AWideUnitDoesNotFitWhereANarrowOneDoes();
	AircraftNeedNoWayOut();
	ShipsNeedWaterAndHovercraftCrossIt();
	TheHighestCornerOfASquareDecides();
	DepthsAndShoresAreTheEnginesToTheUnit();
	DeadlyWaterStopsAllButShips();
	TerrainThatStopsOneWayOfTravelStopsOnlyThat();
	AUnitTheYardsGroundDoesNotCarryTellsNothing();
	AUnitWithoutRoomOnTheYardsGroundIsBlocked();
	AUnitWiderThanItsYardOnlyNeedsTheGround();
	TheEdgeOfTheMapIsNoWayOut();
	FacingsComeInThePolicysOrder();
	ASearchThatCouldNotTurnEveryFactoryIsRefused();
	TheRecordedFactoriesTurnFromTheirCliffs(argv[1]);
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_factory_exit: all passed\n");
	return EXIT_SUCCESS;
}
