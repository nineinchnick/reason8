/* Tests of GeneralExplore.h: the blocks, the draws and the shifted plans, against the
 * reference's vectors (tests/models/general_explore.json, which
 * tests/army/test_general_explore.py makes). ai/native/test.sh compiles and runs it.
 *
 * GPL-2.0-or-later. */

#include "GeneralExplore.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace reason8::general;
using namespace reason8::general::explore;

namespace {

using Plan = std::array<float, CELLS>;

constexpr double TOLERANCE = 1e-4;  // what the library and the reference may differ by
constexpr int GAME_END = 45 * MINUTE_FRAMES;

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_general_explore.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

bool SameBits(const Plan& one, const Plan& other) { return std::memcmp(one.data(), other.data(), sizeof(Plan)) == 0; }

double Sum(const Plan& plan)
{
	double sum = 0.;
	for (const float share : plan) {
		sum += share;
	}
	return sum;
}

/* Where each channel the shifts read lies in the grid. */
const std::map<std::string, int> CHANNEL_PLACES = {
	{"on_map", CELL_CHANNELS + ON_MAP},
	{"front", CELL_CHANNELS + FRONT},
	{"enemy_starts_uncleared", ENEMY_STARTS_UNCLEARED},
	{"enemy_local_tower_reach", ENEMY_LOCAL_TOWER_REACH},
	{"enemy_army", ENEMY_ARMY},
	{"enemy_remembered_army", ENEMY_REMEMBERED_ARMY},
};

/* A moment's inputs, and the map they are of. */
struct Moment {
	Grid grid = Grid(static_cast<std::size_t>(CHANNELS) * CELLS, 0.f);
	StaticPlanes map{};

	void Set(int channel, int cell, float value)
	{
		grid[static_cast<std::size_t>(channel) * CELLS + cell] = value;
		if (channel >= CELL_CHANNELS && channel < CELL_CHANNELS + STATIC_CHANNELS) {
			map[static_cast<std::size_t>(channel - CELL_CHANNELS) * CELLS + cell] = value;
		}
	}
};

/* A map of `columns` columns on which every shift favours some cells. */
Moment UnevenMoment(int columns)
{
	Moment moment;
	for (int cell = 0; cell < CELLS; ++cell) {
		if (cell % SIDE < columns) {
			moment.Set(CELL_CHANNELS + ON_MAP, cell, 1.f);
			moment.Set(CELL_CHANNELS + FRONT, cell, static_cast<float>(cell) / CELLS);
		}
	}
	moment.Set(ENEMY_STARTS_UNCLEARED, 11 * SIDE, 1.f);
	moment.Set(ENEMY_LOCAL_TOWER_REACH, 8 * SIDE + 1, 2.f);
	moment.Set(ENEMY_ARMY, 7 * SIDE + 2, 3.f);
	moment.Set(ENEMY_REMEMBERED_ARMY, 6 * SIDE, 1.f);
	return moment;
}

/* A different plan for each class, over the cells of the map. */
std::vector<Plan> Plans(const Moment& moment, std::size_t classes)
{
	std::vector<Plan> plans;
	for (std::size_t placedClass = 0; placedClass < classes; ++placedClass) {
		Plan logShares{};
		for (int cell = 0; cell < CELLS; ++cell) {
			logShares[cell] = static_cast<float>(std::sin(cell * (placedClass + 1.)) * 3.);
		}
		plans.push_back(Shares(logShares.data(), moment.map));
	}
	return plans;
}

Block ExploredBlock()
{
	return {.index = 0, .control = false, .draw = {1., 0.5, -1., 0.75, -0.5}};
}

void TestOption()
{
	EXPECT(ModeOf(nullptr) == Mode::OFF);
	EXPECT(ModeOf("") == Mode::OFF);
	EXPECT(ModeOf("off") == Mode::OFF);
	EXPECT(ModeOf("blocks") == Mode::BLOCKS);
	EXPECT(!ModeOf("on") && !ModeOf("Blocks") && !ModeOf("blocks "));
}

void TestOffHasNoBlock()
{
	for (int moment = 0; moment < GAME_END; moment += SNAPSHOT_FRAMES) {
		EXPECT(!BlockAt(Mode::OFF, 7, moment % 16, moment));
	}
}

/* Every moment before 12:00 and from 44:00 on keeps the plan, and all of a block's
 * moments, ticks and events alike, share its draw. */
void TestBlockTimes()
{
	std::set<int> indexes;
	for (int moment = 0; moment < GAME_END; moment += 50) {
		const auto block = BlockAt(Mode::BLOCKS, 7, 3, moment);
		const bool within = moment >= 21600 && moment < 79200;
		EXPECT(block.has_value() == within);
		if (!block) {
			continue;
		}
		EXPECT(block->index == (moment - 21600) / 7200);
		EXPECT(block->draw == DrawBlock(7, 3, block->index).draw);
		indexes.insert(block->index);
	}
	EXPECT(indexes.size() == 8 && *indexes.begin() == 0 && *indexes.rbegin() == 7);
	EXPECT(!BlockAt(Mode::BLOCKS, 7, 3, 21599) && BlockAt(Mode::BLOCKS, 7, 3, 21600));
	EXPECT(BlockAt(Mode::BLOCKS, 7, 3, 79199) && !BlockAt(Mode::BLOCKS, 7, 3, 79200));
}

void TestDraws()
{
	int controls = 0, blocks = 0;
	std::set<Draw> draws;
	for (std::uint32_t seed = 0; seed < 100; ++seed) {
		for (int team = 0; team < 16; ++team) {
			for (int index = 0; index < 8; ++index) {
				const Block block = DrawBlock(seed, team, index);
				++blocks;
				if (block.control) {
					++controls;
					EXPECT(block.draw == Draw{});
					continue;
				}
				draws.insert(block.draw);
				EXPECT(std::ranges::all_of(block.draw, [](double shift) { return std::fabs(shift) <= MOST_DRAWN; }));
			}
		}
	}
	EXPECT(std::fabs(static_cast<double>(controls) / blocks - 0.5) < 0.018);  // four standard errors
	EXPECT(static_cast<int>(draws.size()) == blocks - controls);
}

void TestSeed()
{
	EXPECT(SeedOf("abc") == 0xba7816bfu);  // FIPS 180-4's example
	EXPECT(SeedOf("[game]{mapname=a;}") != SeedOf("[game]{mapname=b;}"));
}

void TestExploredClasses()
{
	std::set<std::string> explored;
	for (int placedClass = 0; placedClass < static_cast<int>(PLACED_CLASS_NAMES.size()); ++placedClass) {
		if (Explores(placedClass)) {
			explored.insert(PLACED_CLASS_NAMES[static_cast<std::size_t>(placedClass)]);
		}
	}
	EXPECT((explored == std::set<std::string>{"raider", "assault", "artillery", "antiair", "support", "naval"}));
	EXPECT(!Explores(-1) && !Explores(static_cast<int>(PLACED_CLASS_NAMES.size())));
}

/* Generals place eight classes, or nine with scouts. */
void TestPlan(int columns, std::size_t classes)
{
	const Moment moment = UnevenMoment(columns);
	const std::vector<Plan> before = Plans(moment, classes);
	std::vector<Plan> kept = before;
	ShiftPlan(kept, {.index = 3, .control = true}, moment.grid, moment.map);
	std::vector<Plan> shifted = before;
	ShiftPlan(shifted, ExploredBlock(), moment.grid, moment.map);
	for (std::size_t placedClass = 0; placedClass < classes; ++placedClass) {
		const Plan& plan = shifted[placedClass];
		EXPECT(SameBits(kept[placedClass], before[placedClass]));
		EXPECT(SameBits(plan, before[placedClass]) == !Explores(static_cast<int>(placedClass)));
		EXPECT(std::fabs(Sum(plan) - 1.) < 1e-5);
		for (int cell = 0; cell < CELLS; ++cell) {
			EXPECT(cell % SIDE < columns ? plan[cell] >= 0.f : plan[cell] == 0.f);
		}
	}
}

void TestUniformMapsAddNothing()
{
	Moment moment;
	for (int cell = 0; cell < CELLS; ++cell) {
		const float held = cell % SIDE < 6 ? 1.f : 0.f;
		for (const auto& [name, channel] : CHANNEL_PLACES) {
			moment.Set(channel, cell, held);
		}
	}
	const ShiftMaps maps = ShiftMapsOf(moment.grid);
	for (const auto& map : maps) {
		EXPECT(std::ranges::all_of(map, [](double value) { return value == 0.; }));
	}
	const Plan plan = Plans(moment, 1)[0];
	const Plan shifted = Shifted(plan, maps, {2., -2., 2., -2., 0.}, moment.map);
	for (int cell = 0; cell < CELLS; ++cell) {
		EXPECT(std::fabs(shifted[cell] - plan[cell]) < 1e-6);
	}
}

void TestVectors(const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	Json::Value vectors;
	Json::CharReaderBuilder builder;
	std::string errors;
	if (!file || !Json::parseFromStream(builder, file, &vectors, &errors)) {
		Expect(false, "cannot read " + path + " " + errors, __LINE__);
		return;
	}
	if (vectors["strengths"].size() != STRENGTHS.size()) {
		Expect(false, "the vectors have another number of strengths", __LINE__);
		return;
	}
	for (Json::ArrayIndex shift = 0; shift < vectors["strengths"].size(); ++shift) {
		EXPECT(vectors["strengths"][shift].asDouble() == STRENGTHS[shift]);
	}
	EXPECT(vectors["blocks"].size() > 0 && vectors["plans"].size() > 0);
	for (const Json::Value& expected : vectors["blocks"]) {
		const Block block = DrawBlock(expected["seed"].asUInt(), expected["team"].asInt(), expected["index"].asInt());
		EXPECT(block.control == expected["control"].asBool());
		for (Json::ArrayIndex shift = 0; shift < SHIFTS; ++shift) {
			EXPECT(std::fabs(block.draw[shift] - expected["draw"][shift].asDouble()) < 1e-12);
		}
	}
	double worst = 0.;
	for (const Json::Value& expected : vectors["plans"]) {
		Moment moment;
		Plan plan{};
		Block block{.index = 0, .control = false};
		for (Json::ArrayIndex cell = 0; cell < CELLS; ++cell) {
			for (const auto& [name, channel] : CHANNEL_PLACES) {
				moment.Set(channel, static_cast<int>(cell), expected["channels"][name][cell].asFloat());
			}
			plan[cell] = expected["plan"][cell].asFloat();
		}
		for (Json::ArrayIndex shift = 0; shift < SHIFTS; ++shift) {
			block.draw[shift] = expected["draw"][shift].asDouble();
		}
		std::vector<Plan> shifted = {plan};
		ShiftPlan(shifted, block, moment.grid, moment.map);
		for (Json::ArrayIndex cell = 0; cell < CELLS; ++cell) {
			const double apart = std::fabs(shifted[0][cell] - expected["shifted"][cell].asDouble());
			EXPECT(std::isfinite(apart));  // std::max would pass over a NaN
			worst = std::max(worst, apart);
		}
	}
	EXPECT(worst < TOLERANCE);
	std::printf("test_general_explore: shares within %.2g of the reference's\n", worst);
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_general_explore <general_explore.json>\n");
		return 2;
	}
	TestOption();
	TestOffHasNoBlock();
	TestBlockTimes();
	TestDraws();
	TestSeed();
	TestExploredClasses();
	TestPlan(SIDE, PLACED_CLASS_NAMES.size());
	TestPlan(6, CLASS_NAMES.size());
	TestUniformMapsAddNothing();
	TestVectors(argv[1]);
	if (failures > 0) {
		std::fprintf(stderr, "test_general_explore: %d failed\n", failures);
		return 1;
	}
	std::printf("test_general_explore: all passed\n");
	return 0;
}
