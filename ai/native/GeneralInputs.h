/* Reason8 army general: the general's inputs, its moments and the matching that turns
 * its shares into orders. GPL-2.0-or-later.
 *
 * The inputs are those `reason8.army.general.pack` makes from the SQL of
 * reason8/army/sql/general: per cell of CELL map units, on a SIDE x SIDE grid
 * flipped so that the player's start is in the low corner, what the player's
 * team knew at the moment (its army, scouts, structures, extractors and
 * builders, the allies', the enemy in sight and on radar, its units hurt and
 * lost, recent events weighed by their age, and the player's, the allies' and
 * the enemy's army per class), the map (the starts, how far
 * each cell is towards the enemy, the metal spots), and the moment (minute,
 * army size, scouts, tick or event and which events), every value rounded to
 * half precision as the packed examples hold it.
 *
 * The general gives a map for each class it places (PLACED_CLASS_NAMES). The
 * matching is a stopgap standing in for the officer, the model that is to
 * place the army's units from the general's maps (ADR 0006): each class's units are shared out over the
 * cells by the class's map and matched to those places with the least total
 * travel, so that every unit has a place.
 *
 * Nothing here needs the engine: GeneralController.cpp reads the game and
 * test_army_general.cpp tests the rest. */

#ifndef REASON8_GENERAL_INPUTS_H
#define REASON8_GENERAL_INPUTS_H

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace reason8::general {

constexpr int CELL = 1024;
constexpr int SIDE = 12;
constexpr int CELLS = SIDE * SIDE;
constexpr int SECOND = 30;
/* The settings of the moments and the inputs (reason8.army.general_data.SETTINGS),
 * which the manifest must hold too. */
constexpr int TICK_FRAMES = 30 * SECOND;
constexpr int LAST_FRAME = 18 * 60 * SECOND;
constexpr int DEBOUNCE_FRAMES = 5 * SECOND;
constexpr int SNAPSHOT_FRAMES = 5 * SECOND;
constexpr int ARRIVAL_FRAMES = 15 * SECOND;
constexpr float ARRIVAL_SHARE = 0.15f;
constexpr float ARRIVAL_METAL = 300.f;
constexpr float BIG_METAL = 2000.f;
constexpr int LOSS_FRAMES = 60 * SECOND;
constexpr int DAMAGE_FRAMES = 30 * SECOND;
constexpr int EVENT_FRAMES = 90 * SECOND;
constexpr int EVENT_HALF_LIFE_FRAMES = 30 * SECOND;
/* The game minute the moment's input reads, divided by (reason8.army.general). */
constexpr double MINUTE_SCALE = 20. * 60. * SECOND;

/* The classes of the army the general places, each on its own map
 * (reason8.army.general.PLACED_CLASSES): the army's classes, fighters apart from
 * other aircraft, then scouts. */
inline constexpr std::array<const char*, 9> PLACED_CLASS_NAMES = {
	"raider", "assault", "artillery", "antiair", "support", "air", "fighter", "naval", "scout"};
/* The classes in the inputs (reason8.army.general.CLASSES), excluding scouts. */
inline constexpr auto CLASS_NAMES = [] {
	std::array<const char*, PLACED_CLASS_NAMES.size() - 1> names{};
	std::copy_n(PLACED_CLASS_NAMES.begin(), names.size(), names.begin());
	return names;
}();
constexpr int CLASSES = static_cast<int>(CLASS_NAMES.size());
/* The kinds of building (reason8.army.general_data.BUILDING_KINDS). */
inline constexpr std::array<const char*, 5> BUILDING_NAMES = {"energy", "extractors", "production", "towers", "antiair"};
enum BuildingKind { ENERGY, EXTRACTORS, PRODUCTION, TOWERS, ANTIAIR, BUILDING_KINDS };
/* Every channel the library can make (reason8.army.general.CHANNELS); a network reads
 * those of them its manifest names. */
inline const std::array<const char*, 86> CELL_CHANNEL_NAMES = {"own_army", "own_scouts", "ally_army",
	"ally_structures", "enemy_army", "enemy_structures", "lost_metal", "own_structures", "ally_extractors", "damaged",
	"enemy_radar", "enemy_players", "own_builders", "own_commander", "own_extractors", "own_share", "event_ping",
	"event_help", "event_threat", "event_ally_threat", "event_big", "event_loss", "event_sighting", "event_arrival",
	"own_raider", "own_assault", "own_artillery", "own_antiair", "own_support", "own_air", "own_fighter", "own_naval",
	"ally_raider", "ally_assault", "ally_artillery", "ally_antiair", "ally_support", "ally_air", "ally_fighter",
	"ally_naval", "enemy_raider", "enemy_assault", "enemy_artillery", "enemy_antiair", "enemy_support", "enemy_air",
	"enemy_fighter", "enemy_naval", "own_buildings_energy", "own_buildings_extractors", "own_buildings_production",
	"own_buildings_towers", "own_buildings_antiair", "ally_buildings_energy", "ally_buildings_extractors",
	"ally_buildings_production", "ally_buildings_towers", "ally_buildings_antiair", "enemy_seen_buildings_energy",
	"enemy_seen_buildings_extractors", "enemy_seen_buildings_production", "enemy_seen_buildings_towers",
	"enemy_seen_buildings_antiair", "enemy_remembered_buildings_energy", "enemy_remembered_buildings_extractors",
	"enemy_remembered_buildings_production", "enemy_remembered_buildings_towers", "enemy_remembered_buildings_antiair",
	"enemy_remembered_blips", "in_sight", "unseen_age", "enemy_remembered_army", "enemy_remembered_age",
	"enemy_army_before", "enemy_commanders", "own_heading", "own_army_damage", "enemy_army_damage", "own_army_tech2",
	"enemy_army_tech2", "enemy_tower_reach", "enemy_antiair_reach", "wreck_metal", "enemy_starts_uncleared",
	"enemy_local_tower_reach", "enemy_map_weapon_reach"};
inline const std::array<const char*, 12> STATIC_NAMES = {"on_map", "x", "z", "front", "own_start", "ally_starts",
	"across_start", "enemy_starts", "metal_spots", "height", "water", "passable"};
inline const std::array<const char*, 18> GLOBAL_NAMES = {"minute", "army_metal", "army_units", "scout_metal", "tick",
	"ping", "help", "threat", "big", "loss", "sighting", "arrival", "hidden", "own_metal_income", "own_energy_income",
	"team_metal_income", "team_energy_income", "largest_enemy_army"};
inline const std::array<const char*, 7> MOMENT_KIND_NAMES = {"ping", "help", "threat", "big", "loss", "sighting", "arrival"};
constexpr int CELL_CHANNELS = static_cast<int>(CELL_CHANNEL_NAMES.size());
constexpr int STATIC_CHANNELS = static_cast<int>(STATIC_NAMES.size());
constexpr int GLOBAL_CHANNELS = static_cast<int>(GLOBAL_NAMES.size());
constexpr int CHANNELS = CELL_CHANNELS + STATIC_CHANNELS + GLOBAL_CHANNELS;

enum Channel {
	OWN_ARMY, OWN_SCOUTS, ALLY_ARMY, ALLY_STRUCTURES, ENEMY_ARMY, ENEMY_STRUCTURES, LOST_METAL, OWN_STRUCTURES,
	ALLY_EXTRACTORS, DAMAGED, ENEMY_RADAR, ENEMY_PLAYERS, OWN_BUILDERS, OWN_COMMANDER, OWN_EXTRACTORS, OWN_SHARE,
	FIRST_EVENT_CHANNEL,
};
enum StaticChannel { ON_MAP, X, Z, FRONT, OWN_START, ALLY_STARTS, ACROSS_START, ENEMY_STARTS, METAL_SPOTS, HEIGHT };
enum GlobalChannel {
	MINUTE, ARMY_METAL, ARMY_UNITS, SCOUT_METAL, TICK, FIRST_KIND, HIDDEN = FIRST_KIND + 7, OWN_METAL_INCOME,
	OWN_ENERGY_INCOME, TEAM_METAL_INCOME, TEAM_ENERGY_INCOME, LARGEST_ENEMY_ARMY,
};
static_assert(LARGEST_ENEMY_ARMY + 1 == GLOBAL_CHANNELS);
/* The ground's channels (reason8.game.terrain): height, water, passable. */
constexpr int TERRAIN = STATIC_CHANNELS - HEIGHT;

/* The kinds of event, in the order of their channels. */
enum EventKind { PING, HELP, THREAT, ALLY_THREAT, BIG, LOSS, SIGHTING, ARRIVAL, EVENT_KINDS };
/* The player's, the allies' and the enemy's army of each class, after the events. */
constexpr int OWN_CLASS_CHANNEL = static_cast<int>(FIRST_EVENT_CHANNEL) + static_cast<int>(EVENT_KINDS);
constexpr int ALLY_CLASS_CHANNEL = OWN_CLASS_CHANNEL + CLASSES;
constexpr int ENEMY_CLASS_CHANNEL = ALLY_CLASS_CHANNEL + CLASSES;
/* What else the team knew (reason8/army/sql/general/08_knowledge.sql), after the
 * classes: buildings by kind of the player, its allies, the enemy in sight and
 * remembered, then the rest in KnowledgeChannel's order. */
constexpr int OWN_BUILDINGS = ENEMY_CLASS_CHANNEL + CLASSES;
constexpr int ALLY_BUILDINGS = OWN_BUILDINGS + BUILDING_KINDS;
constexpr int ENEMY_SEEN_BUILDINGS = ALLY_BUILDINGS + BUILDING_KINDS;
constexpr int ENEMY_REMEMBERED_BUILDINGS = ENEMY_SEEN_BUILDINGS + BUILDING_KINDS;
enum KnowledgeChannel {
	ENEMY_REMEMBERED_BLIPS = ENEMY_REMEMBERED_BUILDINGS + BUILDING_KINDS, IN_SIGHT, UNSEEN_AGE, ENEMY_REMEMBERED_ARMY,
	ENEMY_REMEMBERED_AGE, ENEMY_ARMY_BEFORE, ENEMY_COMMANDERS, OWN_HEADING, OWN_ARMY_DAMAGE, ENEMY_ARMY_DAMAGE,
	OWN_ARMY_TECH2, ENEMY_ARMY_TECH2, ENEMY_TOWER_REACH, ENEMY_ANTIAIR_REACH, WRECK_METAL, ENEMY_STARTS_UNCLEARED,
	// the reach of towers apart from those that strike the whole map (Juno, strategic
	// missiles), and of those; ENEMY_TOWER_REACH holds both, as generals trained before read it
	ENEMY_LOCAL_TOWER_REACH, ENEMY_MAP_WEAPON_REACH,
};
static_assert(ENEMY_MAP_WEAPON_REACH + 1 == CELL_CHANNELS);
/* The channels holding metal (log1p of hundreds) and counts (log1p); the others hold
 * their values as they are (reason8.army.general.LOG_METAL_CHANNELS). */
constexpr int LAST_METAL_CHANNEL = OWN_STRUCTURES;
constexpr int LAST_COUNT_CHANNEL = OWN_EXTRACTORS;
inline bool HoldsMetal(int channel)
{
	if (channel <= LAST_METAL_CHANNEL) {
		return true;
	}
	if (channel >= OWN_CLASS_CHANNEL && channel < ENEMY_REMEMBERED_BLIPS) {
		return true;  // the classes and the buildings
	}
	switch (channel) {
		case ENEMY_REMEMBERED_ARMY:
		case ENEMY_ARMY_BEFORE:
		case OWN_HEADING:
		case OWN_ARMY_TECH2:
		case ENEMY_ARMY_TECH2:
		case ENEMY_TOWER_REACH:
		case ENEMY_ANTIAIR_REACH:
		case ENEMY_LOCAL_TOWER_REACH:
		case ENEMY_MAP_WEAPON_REACH:
		case WRECK_METAL:
			return true;
		default:
			return false;
	}
}
inline bool HoldsCount(int channel)
{
	return (channel > LAST_METAL_CHANNEL && channel <= LAST_COUNT_CHANNEL) || channel == ENEMY_REMEMBERED_BLIPS;
}

/* The settings of the knowledge channels (reason8.army.general_data.KNOWLEDGE_SETTINGS),
 * which the manifest must hold too, and the coverage grid of the state export
 * (reason8_state_export.lua): squares of the map's larger side / COVERAGE_SQUARES,
 * sampled every COVERAGE_FRAMES. */
constexpr int UNSEEN_FRAMES = 5 * 60 * SECOND;
constexpr int PAST_FRAMES = 20 * SECOND;
constexpr int CLEAR_FRAMES = 60 * SECOND;
constexpr float CLEAR_COVERAGE = 0.9f;
constexpr float CLEAR_REACH = 350.f;
constexpr float COMMANDER_REACH = 1000.f;
constexpr int COVERAGE_SQUARES = 64;
constexpr int COVERAGE_FRAMES = 150;
/* A remembered mobile unit's age is a share of this (reason8.context.army_views_sql). */
constexpr int REMEMBER_MOBILE_FRAMES = 120 * SECOND;

/* The moment kind an event makes (its bit among MOMENT_KIND_NAMES), -1 for one that
 * makes no moment. */
inline int MomentKindOf(int kind)
{
	switch (kind) {
		case PING: return 0;
		case HELP: return 1;
		case THREAT: return 2;
		case BIG: return 3;
		case LOSS: return 4;
		case SIGHTING: return 5;
		case ARRIVAL: return 6;
		default: return -1;
	}
}

/* A value as the half-precision number the packed examples hold, to the nearest, ties
 * to even (numpy's astype(float16)). */
inline float RoundToHalf(float value)
{
	if (std::isnan(value)) {
		return value;
	}
	const float magnitude = std::fabs(value);
	if (magnitude >= 65520.f) {
		return std::copysign(std::numeric_limits<float>::infinity(), value);
	}
	if (magnitude < 6.103515625e-05f) {  // half's subnormals: steps of 2^-24
		return std::copysign(std::nearbyint(magnitude * 16777216.f) / 16777216.f, value);
	}
	std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
	const std::uint32_t kept = (bits >> 13) & 1u;
	bits += 0x0fffu + kept;
	bits &= ~0x1fffu;
	return std::bit_cast<float>(bits);
}

/* The half-precision bits of a value already rounded by RoundToHalf. */
inline std::uint16_t HalfBits(float rounded)
{
	const std::uint32_t bits = std::bit_cast<std::uint32_t>(rounded);
	const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
	const float magnitude = std::fabs(rounded);
	if (std::isnan(rounded)) {
		return static_cast<std::uint16_t>(sign | 0x7e00u);
	}
	if (std::isinf(rounded)) {
		return static_cast<std::uint16_t>(sign | 0x7c00u);
	}
	if (magnitude < 6.103515625e-05f) {
		return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(std::lround(magnitude * 16777216.f)));
	}
	const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
	return static_cast<std::uint16_t>(sign | (exponent << 10) | ((bits >> 13) & 0x3ffu));
}

/* The map's cells, flipped for a player: the columns and rows that hold the map, and
 * whether the player's start lies in the high half of either axis. */
struct Layout {
	int columns = 0;
	int rows = 0;
	bool flipX = false;
	bool flipZ = false;

	static Layout Of(float width, float depth, float startX, float startZ)
	{
		Layout layout;
		layout.columns = std::clamp(static_cast<int>(width) / CELL, 1, SIDE);
		layout.rows = std::clamp(static_cast<int>(depth) / CELL, 1, SIDE);
		layout.flipX = startX > width / 2.f;
		layout.flipZ = startZ > depth / 2.f;
		return layout;
	}

	int Column(float x) const
	{
		if (columns <= 0 || !std::isfinite(x)) {
			return 0;
		}
		const double scaled = std::floor(static_cast<double>(x) / CELL);
		if (scaled <= 0.) {
			return 0;
		}
		if (scaled >= columns - 1) {
			return columns - 1;
		}
		return static_cast<int>(scaled);
	}
	int Row(float z) const
	{
		if (rows <= 0 || !std::isfinite(z)) {
			return 0;
		}
		const double scaled = std::floor(static_cast<double>(z) / CELL);
		if (scaled <= 0.) {
			return 0;
		}
		if (scaled >= rows - 1) {
			return rows - 1;
		}
		return static_cast<int>(scaled);
	}
	/* The grid's cell of the map's column and row. */
	int Canonical(int column, int row) const
	{
		const int x = flipX ? columns - 1 - column : column;
		const int z = flipZ ? rows - 1 - row : row;
		return z * SIDE + x;
	}
	int CellOf(float x, float z) const { return Canonical(Column(x), Row(z)); }
	bool OnMap(int cell) const { return cell >= 0 && cell % SIDE < columns && cell / SIDE < rows; }
	/* The map's place at the middle of a grid cell. */
	void Centre(int cell, float& x, float& z) const
	{
		const int gridX = cell % SIDE, gridZ = cell / SIDE;
		const int column = flipX ? columns - 1 - gridX : gridX;
		const int row = flipZ ? rows - 1 - gridZ : gridZ;
		x = (static_cast<float>(column) + 0.5f) * CELL;
		z = (static_cast<float>(row) + 0.5f) * CELL;
	}
};

struct Start {
	int team = -1;
	int allyTeam = -1;
	float x = 0.f, z = 0.f;
};

struct MirroredStart {
	float x;
	float z;
};

/* A start's counterpart across the front: the maps' layouts match after a reflection
 * over their midline (reason8.army.general.mirrored); absent on a map with no front
 * known. */
inline std::optional<MirroredStart> Mirrored(std::string_view map, float width, float depth, const Start& start)
{
	if (map.starts_with("All That Glitters")) {
		return MirroredStart{.x = start.x, .z = depth - start.z};
	}
	if (map.starts_with("Rosetta")) {
		return MirroredStart{.x = width - start.x, .z = start.z};
	}
	if (map.starts_with("Supreme Isthmus")) {
		return MirroredStart{.x = start.z, .z = start.x};
	}
	return std::nullopt;
}

/* The pairs of rows and columns of `cost` (rows x columns, finite) with the least total
 * cost, each row and column in at most one pair: the side with fewer entries is matched
 * in full (O(N^3) Hungarian assignment). Element `row` is the row's column, -1 for a
 * row left out; empty when the costs leave no assignment. */
inline std::vector<int> LeastCostPairs(const std::vector<std::vector<double>>& cost)
{
	const std::size_t firstCount = cost.size();
	const std::size_t secondCount = firstCount == 0 ? 0 : cost.front().size();
	const bool transposed = firstCount > secondCount;
	const std::size_t rows = transposed ? secondCount : firstCount;
	const std::size_t columns = transposed ? firstCount : secondCount;
	const auto at = [&](std::size_t row, std::size_t column) { return transposed ? cost[column][row] : cost[row][column]; };
	std::vector<double> rowPotential(rows + 1, 0.);
	std::vector<double> columnPotential(columns + 1, 0.);
	std::vector<int> match(columns + 1, 0);
	std::vector<int> previousColumnByColumn(columns + 1, 0);
	for (std::size_t row = 1; row <= rows; ++row) {
		match[0] = static_cast<int>(row);
		std::size_t currentColumn = 0;
		std::vector<double> minimumSlack(columns + 1, std::numeric_limits<double>::infinity());
		std::vector<bool> used(columns + 1, false);
		do {
			used[currentColumn] = true;
			const std::size_t currentRow = static_cast<std::size_t>(match[currentColumn]);
			double delta = std::numeric_limits<double>::infinity();
			std::size_t nextColumn = 0;
			for (std::size_t column = 1; column <= columns; ++column) {
				if (used[column]) {
					continue;
				}
				const double reducedCost = at(currentRow - 1, column - 1)
					- rowPotential[currentRow] - columnPotential[column];
				if (reducedCost < minimumSlack[column]) {
					minimumSlack[column] = reducedCost;
					previousColumnByColumn[column] = static_cast<int>(currentColumn);
				}
				if (minimumSlack[column] < delta) {
					delta = minimumSlack[column];
					nextColumn = column;
				}
			}
			if (!std::isfinite(delta) || nextColumn == 0) {
				return {};
			}
			for (std::size_t column = 0; column <= columns; ++column) {
				if (used[column]) {
					rowPotential[static_cast<std::size_t>(match[column])] += delta;
					columnPotential[column] -= delta;
				} else {
					minimumSlack[column] -= delta;
				}
			}
			currentColumn = nextColumn;
		} while (match[currentColumn] != 0);
		do {
			const std::size_t previousColumn = static_cast<std::size_t>(previousColumnByColumn[currentColumn]);
			match[currentColumn] = match[previousColumn];
			currentColumn = previousColumn;
		} while (currentColumn != 0);
	}
	std::vector<int> pairs(firstCount, -1);
	for (std::size_t column = 1; column <= columns; ++column) {
		if (match[column] <= 0) {
			continue;
		}
		const auto row = static_cast<std::size_t>(match[column] - 1);
		// a row of the smaller side holds its best column of the other
		if (transposed) {
			pairs[column - 1] = static_cast<int>(row);
		} else {
			pairs[row] = static_cast<int>(column - 1);
		}
	}
	return pairs;
}

/* Each team's opponent across the front: the enemy start nearest its mirrored start,
 * paired one to one between the two ally teams with the least total squared distance
 * (reason8.army.general.across_front). Empty with other than two ally teams or on a
 * map with no front known. */
inline std::map<int, int> AcrossFront(std::string_view map, std::span<const Start> starts, float width, float depth)
{
	std::map<int, std::vector<Start>> sides;
	for (const Start& start : starts) {
		sides[start.allyTeam].push_back(start);
	}
	std::map<int, int> pairs;
	if (sides.size() != 2) {
		return pairs;
	}
	auto& first = sides.begin()->second;
	auto& second = std::next(sides.begin())->second;
	std::ranges::sort(first, {}, &Start::team);
	std::ranges::sort(second, {}, &Start::team);
	std::vector<std::vector<double>> cost(first.size(), std::vector<double>(second.size()));
	for (std::size_t row = 0; row < first.size(); ++row) {
		const auto mirrored = Mirrored(map, width, depth, first[row]);
		if (!mirrored) {
			return pairs;
		}
		for (std::size_t column = 0; column < second.size(); ++column) {
			const double dx = mirrored->x - second[column].x;
			const double dz = mirrored->z - second[column].z;
			const double squared = dx * dx + dz * dz;
			if (!std::isfinite(squared)) {
				return pairs;
			}
			cost[row][column] = squared;
		}
	}
	const std::vector<int> best = LeastCostPairs(cost);
	for (std::size_t row = 0; row < best.size(); ++row) {
		if (best[row] < 0) {
			continue;
		}
		const Start& other = second[static_cast<std::size_t>(best[row])];
		pairs[first[row].team] = other.team;
		pairs[other.team] = first[row].team;
	}
	return pairs;
}

/* A map's recommended start spots for a game of two sides of `playersPerSide` players
 * (ADR 0014), as the bundle's maps.json gives them from the map list. */
struct StartLayout {
	int playersPerSide = 0;
	std::array<std::vector<std::array<float, 2>>, 2> sides;
};

/* The enemy starts an ally team knows: the map's start spots on the side it does not
 * hold, the side whose spots lie nearest its own teams' starts summed over them (lower
 * side on a tie), in the layout for the game's most players on one ally team
 * (02_army.sql's enemy_starts). Which spot each enemy took is known only once seen, so
 * every spot of that side is a start. A start's `team` is the spot's number over both
 * sides; empty when the map has no such layout. */
inline std::vector<Start> EnemySpots(std::span<const StartLayout> layouts, std::span<const Start> starts, int allyTeam)
{
	std::map<int, int> players;
	for (const Start& start : starts) {
		++players[start.allyTeam];
	}
	int playersPerSide = 0;
	for (const auto& entry : players) {
		playersPerSide = std::max(playersPerSide, entry.second);
	}
	const auto found = std::ranges::find(layouts, playersPerSide, &StartLayout::playersPerSide);
	if (found == layouts.end()) {
		return {};
	}
	std::array<double, 2> distances{};
	for (std::size_t side = 0; side < distances.size(); ++side) {
		for (const Start& start : starts) {
			if (start.allyTeam != allyTeam) {
				continue;
			}
			double nearest = std::numeric_limits<double>::infinity();
			for (const auto& spot : found->sides[side]) {
				nearest = std::min(nearest, std::hypot(static_cast<double>(spot[0]) - start.x, static_cast<double>(spot[1]) - start.z));
			}
			distances[side] += nearest;
		}
	}
	const std::size_t held = distances[1] < distances[0] ? 1 : 0;
	std::vector<Start> enemies;
	int spot = 0;
	for (std::size_t side = 0; side < found->sides.size(); ++side) {
		for (const auto& point : found->sides[side]) {
			if (side != held) {
				enemies.push_back({.team = spot, .allyTeam = -1, .x = point[0], .z = point[1]});
			}
			++spot;
		}
	}
	return enemies;
}

/* The spot across the front from `team`: of its ally team's enemy spots, the one nearest
 * its mirrored start, paired one to one within the ally team with the least total
 * squared distance (reason8.army.general.across_front); -1 on a map with no front known. */
inline int AcrossSpot(std::string_view map, std::span<const Start> starts, const Start& own, std::span<const Start> enemies,
	float width, float depth)
{
	std::vector<Start> friends;
	std::ranges::copy_if(starts, std::back_inserter(friends), [&own](const Start& start) { return start.allyTeam == own.allyTeam; });
	std::ranges::sort(friends, {}, &Start::team);
	std::vector<std::vector<double>> cost(friends.size(), std::vector<double>(enemies.size()));
	for (std::size_t row = 0; row < friends.size(); ++row) {
		const auto mirrored = Mirrored(map, width, depth, friends[row]);
		if (!mirrored) {
			return -1;
		}
		for (std::size_t column = 0; column < enemies.size(); ++column) {
			const double dx = mirrored->x - enemies[column].x;
			const double dz = mirrored->z - enemies[column].z;
			cost[row][column] = dx * dx + dz * dz;
			if (!std::isfinite(cost[row][column])) {
				return -1;
			}
		}
	}
	const std::vector<int> pairs = LeastCostPairs(cost);
	for (std::size_t row = 0; row < pairs.size(); ++row) {
		if (friends[row].team == own.team && pairs[row] >= 0) {
			return enemies[static_cast<std::size_t>(pairs[row])].team;
		}
	}
	return -1;
}

using StaticPlanes = std::array<float, STATIC_CHANNELS * CELLS>;

/* The ground of each of a map's cells (reason8.game.terrain), rows of columns. */
using Ground = std::vector<std::vector<std::array<float, TERRAIN>>>;

/* A player's map (reason8.army.general._static): which cells are on it, where they
 * are, how far towards the enemy, the starts, the metal spots and the ground,
 * rounded. */
/* The map's planes for the player at `own`: its ally team's starts from `starts`, the
 * enemy starts it knows from `enemies`, the one whose `team` is `across` as the start
 * across the front. */
inline StaticPlanes MapInputs(const Layout& layout, const std::vector<Start>& starts, const Start* own,
	std::span<const Start> enemies, int across, const std::vector<std::array<float, 2>>& spots, const Ground& ground = {})
{
	std::array<double, STATIC_CHANNELS * CELLS> planes{};
	const auto plane = [&planes](int channel, int cell) -> double& { return planes[channel * CELLS + cell]; };
	for (int row = 0; row < layout.rows; ++row) {
		for (int column = 0; column < layout.columns; ++column) {
			const int cell = layout.Canonical(column, row);
			plane(ON_MAP, cell) = 1.;
			plane(X, cell) = static_cast<double>(cell % SIDE) / SIDE;
			plane(Z, cell) = static_cast<double>(cell / SIDE) / SIDE;
		}
	}
	if (own != nullptr) {
		std::vector<Start> friends;
		std::ranges::copy_if(starts, std::back_inserter(friends), [own](const Start& start) { return start.allyTeam == own->allyTeam; });
		const auto nearest = [](std::span<const Start> group, double x, double z) {
			double best = std::numeric_limits<double>::infinity();
			for (const Start& start : group) {
				best = std::min(best, std::hypot(x - start.x, z - start.z));
			}
			return best;
		};
		if (!friends.empty() && !enemies.empty()) {
			for (int row = 0; row < layout.rows; ++row) {
				for (int column = 0; column < layout.columns; ++column) {
					const double x = (column + 0.5) * CELL, z = (row + 0.5) * CELL;
					const double toOwn = nearest(friends, x, z), toEnemy = nearest(enemies, x, z);
					plane(FRONT, layout.Canonical(column, row)) = toOwn / std::max(toOwn + toEnemy, static_cast<double>(1));
				}
			}
		}
		plane(OWN_START, layout.CellOf(own->x, own->z)) += 1.;
		for (const Start& start : friends) {
			if (start.team != own->team) {
				plane(ALLY_STARTS, layout.CellOf(start.x, start.z)) += 1.;
			}
		}
		for (const Start& start : enemies) {
			plane(start.team == across ? ACROSS_START : ENEMY_STARTS, layout.CellOf(start.x, start.z)) += 1.;
		}
	}
	for (const auto& spot : spots) {
		plane(METAL_SPOTS, layout.CellOf(spot[0], spot[1])) += 1.;
	}
	for (int row = 0; row < std::min(layout.rows, static_cast<int>(ground.size())); ++row) {
		const auto& columns = ground[static_cast<std::size_t>(row)];
		for (int column = 0; column < std::min(layout.columns, static_cast<int>(columns.size())); ++column) {
			for (int offset = 0; offset < TERRAIN; ++offset) {
				plane(HEIGHT + offset, layout.Canonical(column, row)) = columns[static_cast<std::size_t>(column)][static_cast<std::size_t>(offset)];
			}
		}
	}
	StaticPlanes rounded{};
	for (int index = 0; index < STATIC_CHANNELS * CELLS; ++index) {
		const double value = index / CELLS == METAL_SPOTS ? std::log1p(planes[index]) : planes[index];
		rounded[index] = RoundToHalf(static_cast<float>(value));
	}
	return rounded;
}

/* The map's planes with the enemy teams' starts of the start script as the enemy starts
 * and the team `acrossTeam` as the one across the front: the rule of bundles made
 * before the general learned the map's start spots. */
inline StaticPlanes MapInputs(const Layout& layout, const std::vector<Start>& starts, const Start* own, int acrossTeam,
	const std::vector<std::array<float, 2>>& spots, const Ground& ground = {})
{
	std::vector<Start> enemies;
	if (own != nullptr) {
		std::ranges::copy_if(starts, std::back_inserter(enemies), [own](const Start& start) { return start.allyTeam != own->allyTeam; });
	}
	return MapInputs(layout, starts, own, enemies, acrossTeam, spots, ground);
}

/* A unit of the player's team (`own`) or its allies, finished and alive at the moment,
 * where the export last placed it. */
struct Friendly {
	float x = 0.f, z = 0.f;
	bool own = false;
	float metal = 0.f;
	bool army = false;  // an army class, not a scout
	bool scout = false;
	bool extractor = false;
	bool builder = false;
	bool commander = false;
	bool structure = false;  // a factory, structure or defence
	bool moves = false;
	int armyClass = -1;  // among CLASS_NAMES, for the army
	int building = -1;   // among BUILDING_NAMES, for a building
	int tech = 1;
	float health = 1.f;  // the share of its health left, as the export last knew it
};

/* An enemy unit in the team's sight or on its radar only. */
struct Enemy {
	float x = 0.f, z = 0.f;
	bool inSight = true;
	int owner = -1;
	float metal = 0.f;
	bool mobileArmy = false;  // an army class or a scout
	bool moves = false;
	int armyClass = -1;  // among CLASS_NAMES, for the army in sight
	int building = -1;   // among BUILDING_NAMES, for a building in sight
	int tech = 1;
	float range = 0.f;   // its weapons' reach
	bool mapWeapon = false;  // a tower whose weapon strikes the whole map
	float health = 1.f;
	int unitId = -1;  // for the logged inputs only
};

/* An enemy the team saw and sees no more, where it last saw it
 * (reason8/context/sql/army_views/remembered.sql). */
struct RememberedEnemy {
	float x = 0.f, z = 0.f;
	bool typeKnown = false;  // as EnemyMemory keeps it
	bool moves = true;
	bool mobileArmy = false;
	float metal = 0.f;
	int building = -1;
	float range = 0.f;
	bool mapWeapon = false;
	int ageFrames = 0;
	int unitId = -1;  // for the logged inputs only
};

/* A unit of the team or its allies hurt by the enemy: hit, damaged or lost. */
struct Hurt {
	int frame = 0;
	float x = 0.f, z = 0.f;
	bool lost = false;
	float metal = 0.f;
};

/* An event the player knows of. */
struct Happening {
	int frame = 0;
	int kind = PING;
	float x = 0.f, z = 0.f;
	long news = -1;  // the threat news it came from, if any
};

/* Moves the happenings of the threat that news `opened` told of, the threat and its big
 * fight, to its first event as it is known now, at `frame` in (`x`, `z`), as the
 * training dates a threat by its first event however late that event became known.
 * The size stays the one measured at the opening, as the training measures a threat
 * once. Whether the threat is among them. */
inline bool MoveThreat(std::vector<Happening>& happenings, long opened, int frame, float x, float z)
{
	bool found = false;
	for (Happening& happening : happenings) {
		if (happening.news != opened) {
			continue;
		}
		happening.frame = frame;
		happening.x = x;
		happening.z = z;
		found = found || happening.kind == THREAT || happening.kind == ALLY_THREAT;
	}
	return found;
}

/* Metal at a place: enemy army in sight a moment ago, a wreck. */
struct Placed {
	float x = 0.f, z = 0.f;
	float metal = 0.f;
};

/* An enemy commander where the team last had it in sight, that long ago. */
struct SeenCommander {
	float x = 0.f, z = 0.f;
	int ageFrames = 0;
};

/* The share of each cell in the team's sight at the last coverage sample, and how long
 * ago it was last in sight (Coverage::Cells), per canonical cell; empty before the first
 * sample. */
struct SightCells {
	bool known = false;
	std::array<double, CELLS> inSight{};
	std::array<double, CELLS> unseenAge{};
	std::array<bool, CELLS> covered{};  // the cell has squares of the coverage grid
};

/* The player's and its team's income and the most enemy army metal the team had in
 * sight at once at any of the player's moments so far. */
struct Economy {
	float ownMetal = 0.f, ownEnergy = 0.f;
	float teamMetal = 0.f, teamEnergy = 0.f;
	float largestEnemyArmy = 0.f;
};

/* What the team knew at a moment, and the moment. */
struct View {
	int frame = 0;      // the moment, as the state export has it
	int timeFrame = 0;  // the game time its input reads
	bool tick = true;
	unsigned kinds = 0;  // bits of MOMENT_KIND_NAMES
	float armyMetal = 0.f;
	int armyUnits = 0;
	float scoutMetal = 0.f;
	std::vector<Friendly> friends;
	std::vector<Enemy> enemies;
	std::vector<Hurt> hurt;
	std::vector<Happening> happenings;
	std::vector<RememberedEnemy> remembered;
	SightCells sight;
	std::vector<Placed> enemyArmyBefore;  // in sight PAST_FRAMES before
	std::vector<SeenCommander> commanders;
	std::vector<Placed> headings;  // the player's army, at the last place of its queues
	std::vector<Placed> wrecks;
	std::vector<std::array<float, 2>> unclearedStarts;
	Economy economy;
};

using Grid = std::vector<float>;  // CHANNELS x CELLS

/* The network's inputs at a moment, every channel the library makes: the cells, the
 * map's planes and the moment's values on every cell, rounded to half precision.
 * `Selected` keeps those a network reads. */
inline Grid Inputs(const View& view, const Layout& layout, const StaticPlanes& map)
{
	std::array<std::array<double, CELLS>, CELL_CHANNELS> cells{};
	// the damage of the armies: their metal and the metal of their health left, per cell
	std::array<std::array<double, CELLS>, 2> armyMetal{}, healthyMetal{};
	for (const Friendly& unit : view.friends) {
		auto& at = cells;
		const int cell = layout.CellOf(unit.x, unit.z);
		const bool knownClass = unit.army && unit.armyClass >= 0 && unit.armyClass < CLASSES;
		const bool building = !unit.moves && unit.building >= 0 && unit.building < BUILDING_KINDS;
		if (unit.own) {
			at[OWN_ARMY][cell] += unit.army ? unit.metal : 0.;
			at[OWN_SCOUTS][cell] += unit.scout ? unit.metal : 0.;
			at[OWN_EXTRACTORS][cell] += unit.extractor;
			at[OWN_BUILDERS][cell] += unit.builder;
			at[OWN_COMMANDER][cell] += unit.commander;
			at[OWN_STRUCTURES][cell] += unit.structure && !unit.extractor ? unit.metal : 0.;
			if (knownClass) {
				at[OWN_CLASS_CHANNEL + unit.armyClass][cell] += unit.metal;
			}
			if (building) {
				at[OWN_BUILDINGS + unit.building][cell] += unit.metal;
			}
			if (unit.army) {
				armyMetal[0][cell] += unit.metal;
				healthyMetal[0][cell] += unit.metal * std::clamp<double>(unit.health, 0, 1);
				at[OWN_ARMY_TECH2][cell] += unit.tech >= 2 ? unit.metal : 0.;
			}
		} else {
			at[ALLY_ARMY][cell] += unit.army || unit.scout ? unit.metal : 0.;
			at[ALLY_EXTRACTORS][cell] += unit.extractor;
			at[ALLY_STRUCTURES][cell] += unit.structure && !unit.extractor ? unit.metal : 0.;
			if (knownClass) {
				at[ALLY_CLASS_CHANNEL + unit.armyClass][cell] += unit.metal;
			}
			if (building) {
				at[ALLY_BUILDINGS + unit.building][cell] += unit.metal;
			}
		}
	}
	// the enemy towers and anti-air the team knows of, in sight or remembered
	std::vector<std::pair<const Enemy*, const RememberedEnemy*>> reaching;
	std::array<std::set<int>, CELLS> owners;
	for (const Enemy& enemy : view.enemies) {
		const int cell = layout.CellOf(enemy.x, enemy.z);
		if (!enemy.inSight) {
			cells[ENEMY_RADAR][cell] += 1.;
			continue;
		}
		if (enemy.mobileArmy) {
			cells[ENEMY_ARMY][cell] += enemy.metal;
			owners[cell].insert(enemy.owner);
			armyMetal[1][cell] += enemy.metal;
			healthyMetal[1][cell] += enemy.metal * std::clamp<double>(enemy.health, 0, 1);
			cells[ENEMY_ARMY_TECH2][cell] += enemy.tech >= 2 ? enemy.metal : 0.;
		}
		if (enemy.armyClass >= 0 && enemy.armyClass < CLASSES) {
			cells[ENEMY_CLASS_CHANNEL + enemy.armyClass][cell] += enemy.metal;
		}
		if (!enemy.moves) {
			cells[ENEMY_STRUCTURES][cell] += enemy.metal;
			if (enemy.building >= 0 && enemy.building < BUILDING_KINDS) {
				cells[ENEMY_SEEN_BUILDINGS + enemy.building][cell] += enemy.metal;
				reaching.emplace_back(&enemy, nullptr);
			}
		}
	}
	for (int cell = 0; cell < CELLS; ++cell) {
		cells[ENEMY_PLAYERS][cell] = static_cast<double>(owners[cell].size());
	}
	std::array<double, CELLS> rememberedAge{};
	for (const RememberedEnemy& enemy : view.remembered) {
		const int cell = layout.CellOf(enemy.x, enemy.z);
		if (!enemy.typeKnown) {
			cells[ENEMY_REMEMBERED_BLIPS][cell] += 1.;
			continue;
		}
		if (!enemy.moves && enemy.building >= 0 && enemy.building < BUILDING_KINDS) {
			cells[ENEMY_REMEMBERED_BUILDINGS + enemy.building][cell] += enemy.metal;
			reaching.emplace_back(nullptr, &enemy);
		}
		if (enemy.moves && enemy.mobileArmy) {
			cells[ENEMY_REMEMBERED_ARMY][cell] += enemy.metal;
			rememberedAge[cell] += static_cast<double>(enemy.metal) * enemy.ageFrames;
		}
	}
	for (int cell = 0; cell < CELLS; ++cell) {
		const double metal = cells[ENEMY_REMEMBERED_ARMY][cell];
		cells[ENEMY_REMEMBERED_AGE][cell] = metal > 0. ? rememberedAge[cell] / metal / REMEMBER_MOBILE_FRAMES : 0.;
		for (int side = 0; side < 2; ++side) {
			if (armyMetal[side][cell] > 0.) {
				cells[side == 0 ? OWN_ARMY_DAMAGE : ENEMY_ARMY_DAMAGE][cell]
					= 1. - healthyMetal[side][cell] / armyMetal[side][cell];
			}
		}
	}
	for (const auto& [seen, remembered] : reaching) {
		const int building = seen != nullptr ? seen->building : remembered->building;
		const double range = seen != nullptr ? seen->range : remembered->range;
		if ((building != TOWERS && building != ANTIAIR) || !(range > 0.)) {
			continue;
		}
		const double x = seen != nullptr ? seen->x : remembered->x, z = seen != nullptr ? seen->z : remembered->z;
		const double metal = seen != nullptr ? seen->metal : remembered->metal;
		const bool mapWeapon = seen != nullptr ? seen->mapWeapon : remembered->mapWeapon;
		for (int row = 0; row < layout.rows; ++row) {
			for (int column = 0; column < layout.columns; ++column) {
				// how far the tower is from the cell's square, 0 within it
				const double dx = std::max<double>({static_cast<double>(column) * CELL - x, 0, x - (column + 1.) * CELL});
				const double dz = std::max<double>({static_cast<double>(row) * CELL - z, 0, z - (row + 1.) * CELL});
				if (dx * dx + dz * dz <= range * range) {
					const int cell = layout.Canonical(column, row);
					if (building == ANTIAIR) {
						cells[ENEMY_ANTIAIR_REACH][cell] += metal;
						continue;
					}
					cells[ENEMY_TOWER_REACH][cell] += metal;
					cells[mapWeapon ? ENEMY_MAP_WEAPON_REACH : ENEMY_LOCAL_TOWER_REACH][cell] += metal;
				}
			}
		}
	}
	if (view.sight.known) {
		for (int cell = 0; cell < CELLS; ++cell) {
			cells[IN_SIGHT][cell] = view.sight.covered[cell] ? view.sight.inSight[cell] : 0.;
			cells[UNSEEN_AGE][cell] = view.sight.covered[cell] ? view.sight.unseenAge[cell] : 0.;
		}
	}
	for (const Placed& enemy : view.enemyArmyBefore) {
		cells[ENEMY_ARMY_BEFORE][layout.CellOf(enemy.x, enemy.z)] += enemy.metal;
	}
	for (const SeenCommander& commander : view.commanders) {
		cells[ENEMY_COMMANDERS][layout.CellOf(commander.x, commander.z)]
			+= 1. / (1. + static_cast<double>(commander.ageFrames) / (60 * SECOND));
	}
	for (const Placed& heading : view.headings) {
		cells[OWN_HEADING][layout.CellOf(heading.x, heading.z)] += heading.metal;
	}
	for (const Placed& wreck : view.wrecks) {
		cells[WRECK_METAL][layout.CellOf(wreck.x, wreck.z)] += wreck.metal;
	}
	for (const auto& start : view.unclearedStarts) {
		cells[ENEMY_STARTS_UNCLEARED][layout.CellOf(start[0], start[1])] += 1.;
	}
	for (const Hurt& hurt : view.hurt) {
		const int age = view.frame - hurt.frame;
		if (age < 0 || age >= LOSS_FRAMES) {
			continue;
		}
		const int cell = layout.CellOf(hurt.x, hurt.z);
		if (hurt.lost) {
			cells[LOST_METAL][cell] += hurt.metal;
		} else if (age < DAMAGE_FRAMES) {
			cells[DAMAGED][cell] += 1.;
		}
	}
	for (const Happening& happening : view.happenings) {
		const int age = view.frame - happening.frame;
		if (age < 0 || age >= EVENT_FRAMES || happening.kind < 0 || happening.kind >= EVENT_KINDS) {
			continue;
		}
		cells[FIRST_EVENT_CHANNEL + happening.kind][layout.CellOf(happening.x, happening.z)]
			+= std::pow(0.5, static_cast<double>(age) / EVENT_HALF_LIFE_FRAMES);
	}
	Grid grid(static_cast<std::size_t>(CHANNELS) * CELLS, 0.f);
	for (int channel = 0; channel < CELL_CHANNELS; ++channel) {
		for (int cell = 0; cell < CELLS; ++cell) {
			// each value as the cells table has it (single precision), then packed
			const float value = static_cast<float>(cells[channel][cell]);
			float packed = value;
			if (channel == OWN_SHARE) {
				packed = view.armyMetal > 0.f ? static_cast<float>(cells[OWN_ARMY][cell]) / view.armyMetal : 0.f;
			} else if (HoldsMetal(channel)) {
				packed = std::log1p(value / 100.f);
			} else if (HoldsCount(channel)) {
				packed = std::log1p(value);
			}
			grid[static_cast<std::size_t>(channel) * CELLS + cell] = RoundToHalf(packed);
		}
	}
	std::ranges::copy(map, grid.begin() + static_cast<std::ptrdiff_t>(CELL_CHANNELS) * CELLS);
	std::array<float, GLOBAL_CHANNELS> globals{};
	globals[MINUTE] = static_cast<float>(view.timeFrame / MINUTE_SCALE);
	globals[ARMY_METAL] = static_cast<float>(std::log1p(view.armyMetal / 1000.));
	globals[ARMY_UNITS] = static_cast<float>(std::log1p(static_cast<double>(view.armyUnits)) / 5.);
	globals[SCOUT_METAL] = static_cast<float>(std::log1p(view.scoutMetal / 100.));
	globals[TICK] = view.tick ? 1.f : 0.f;
	for (int kind = 0; kind < static_cast<int>(MOMENT_KIND_NAMES.size()); ++kind) {
		globals[FIRST_KIND + kind] = (view.kinds >> kind) & 1u ? 1.f : 0.f;
	}
	globals[HIDDEN] = 0.f;  // the player's army is shown where it stands
	// each as the globals table has it (single precision), then packed
	const auto scaled = [](float value, float unit) { return std::log1p(value / unit); };
	globals[OWN_METAL_INCOME] = scaled(view.economy.ownMetal, 10.f);
	globals[OWN_ENERGY_INCOME] = scaled(view.economy.ownEnergy, 100.f);
	globals[TEAM_METAL_INCOME] = scaled(view.economy.teamMetal, 10.f);
	globals[TEAM_ENERGY_INCOME] = scaled(view.economy.teamEnergy, 100.f);
	globals[LARGEST_ENEMY_ARMY] = scaled(view.economy.largestEnemyArmy, 1000.f);
	for (int index = 0; index < GLOBAL_CHANNELS; ++index) {
		const float value = RoundToHalf(globals[index]);
		std::fill_n(grid.begin() + static_cast<std::ptrdiff_t>(CELL_CHANNELS + STATIC_CHANNELS + index) * CELLS, CELLS, value);
	}
	return grid;
}

/* The channels of `grid` (an Inputs grid) a network reads, by their places among every
 * channel (ChannelIndex), in its order. */
inline Grid Selected(const Grid& grid, std::span<const int> channels)
{
	Grid kept(channels.size() * CELLS);
	for (std::size_t index = 0; index < channels.size(); ++index) {
		std::copy_n(grid.begin() + static_cast<std::ptrdiff_t>(channels[index]) * CELLS, CELLS,
			kept.begin() + static_cast<std::ptrdiff_t>(index) * CELLS);
	}
	return kept;
}

/* The place among every channel of each name a manifest gives (cells, then the map's,
 * then the moment's), in that order; empty when one is unknown or out of order. */
inline std::vector<int> ChannelIndex(
	std::span<const std::string> cells, std::span<const std::string> statics, std::span<const std::string> globals)
{
	std::vector<int> found;
	const auto add = [&found](std::span<const std::string> names, std::span<const char* const> known, int offset) {
		int last = -1;
		for (const std::string& name : names) {
			const auto at = std::ranges::find(known, std::string_view(name));
			const int index = static_cast<int>(at - known.begin());
			if (at == known.end() || index <= last) {
				return false;
			}
			last = index;
			found.push_back(offset + index);
		}
		return true;
	};
	if (!add(cells, CELL_CHANNEL_NAMES, 0) || !add(statics, STATIC_NAMES, CELL_CHANNELS)
		|| !add(globals, GLOBAL_NAMES, CELL_CHANNELS + STATIC_CHANNELS)) {
		return {};
	}
	return found;
}

/* When the general decides (reason8/army/sql/general/05_moments.sql): every TICK_FRAMES,
 * and at the first event of each stretch of DEBOUNCE_FRAMES that makes a moment, but
 * not in the stretch a tick begins. An event becomes known when the AI hears of it,
 * at or after its frame: the moment is at the frame it is known, and has the kinds of
 * the stretch known by then. */
class MomentClock {
public:
	/* An event of the moment kind `kind` known at `known`, which happened at `frame`. */
	void Heard(int kind, int frame, int known)
	{
		if (kind < 0 || kind >= static_cast<int>(MOMENT_KIND_NAMES.size()) || frame < TICK_FRAMES) {
			return;
		}
		const int stretch = frame / DEBOUNCE_FRAMES;
		if (stretch % (TICK_FRAMES / DEBOUNCE_FRAMES) == 0 || decided.contains(stretch)) {
			return;  // it joins the tick, or the stretch has had its moment
		}
		// A teammate can post news during the update for the next state frame.
		waiting[stretch].push_back({kind, std::max(frame, known)});
	}

	/* Whether the general decides at `frame`, and the moment's kinds. */
	bool Due(int frame, bool& tick, unsigned& kinds)
	{
		tick = frame >= TICK_FRAMES && frame % TICK_FRAMES == 0;
		kinds = 0;
		for (auto stretch = waiting.begin(); stretch != waiting.end();) {
			unsigned known = 0;
			for (const Trigger& trigger : stretch->second) {
				known |= trigger.known <= frame ? 1u << trigger.kind : 0u;
			}
			if (known == 0) {
				++stretch;
				continue;
			}
			kinds |= known;
			decided.insert(stretch->first);
			stretch = waiting.erase(stretch);
		}
		if (tick) {
			kinds = 0;  // a tick has no kinds of its own
		}
		return tick || kinds != 0;
	}

private:
	struct Trigger {
		int kind = 0;
		int known = 0;
	};
	std::map<int, std::vector<Trigger>> waiting;
	std::set<int> decided;
};

/* The arrivals of the player's army (03_snapshots.sql): at a snapshot every
 * SNAPSHOT_FRAMES, a cell whose metal of units finished ARRIVAL_FRAMES before gained
 * at least ARRIVAL_SHARE of the army's metal and ARRIVAL_METAL over its metal
 * ARRIVAL_FRAMES before, at the first snapshot of a run of them. */
class Arrivals {
public:
	struct Placed {
		int column = 0, row = 0;
		float metal = 0.f;
		int finishedFrame = 0;
	};
	struct Arrival {
		int frame = 0;
		float x = 0.f, z = 0.f;
	};

	/* The snapshot at `frame` of the player's finished army; the cells it arrived in. */
	std::vector<Arrival> Snapshot(int frame, const std::vector<Placed>& army)
	{
		std::map<std::pair<int, int>, Cell> cells;
		double total = 0.;
		for (const Placed& unit : army) {
			Cell& cell = cells[{unit.column, unit.row}];
			cell.metal += unit.metal;
			cell.settled += unit.finishedFrame <= frame - ARRIVAL_FRAMES ? unit.metal : 0.;
			total += unit.metal;
		}
		std::vector<Arrival> found;
		std::set<std::pair<int, int>> arrivedNow;
		const auto before = snapshots.find(frame - ARRIVAL_FRAMES);
		for (const auto& [place, cell] : cells) {
			double earlier = 0.;
			if (before != snapshots.end()) {
				const auto at = before->second.find(place);
				earlier = at == before->second.end() ? 0. : at->second.metal;
			}
			const double gain = cell.settled - earlier;
			if (gain < std::max(static_cast<double>(ARRIVAL_METAL), ARRIVAL_SHARE * total)) {
				continue;
			}
			arrivedNow.insert(place);
			if (!arrivedLast.contains(place) || lastSnapshot != frame - SNAPSHOT_FRAMES) {
				found.push_back({frame, (place.first + 0.5f) * CELL, (place.second + 0.5f) * CELL});
			}
		}
		snapshots[frame] = std::move(cells);
		snapshots.erase(snapshots.begin(), snapshots.lower_bound(frame - ARRIVAL_FRAMES));
		arrivedLast = std::move(arrivedNow);
		lastSnapshot = frame;
		return found;
	}

private:
	struct Cell {
		double metal = 0.;
		double settled = 0.;
	};
	std::map<int, std::map<std::pair<int, int>, Cell>> snapshots;
	std::set<std::pair<int, int>> arrivedLast;
	int lastSnapshot = -1;
};

/* The team's sight as the state export samples it (its coverage grid): a square of the
 * map's larger side / COVERAGE_SQUARES is in sight when its middle is, every
 * COVERAGE_FRAMES; with when each square was last in sight
 * (08_knowledge.sql's coverage_squares). */
class Coverage {
public:
	void Size(float width, float depth)
	{
		square = std::max(1, static_cast<int>(std::max(width, depth)) / COVERAGE_SQUARES);
		columns = static_cast<int>(std::ceil(width / static_cast<float>(square)));
		rows = static_cast<int>(std::ceil(depth / static_cast<float>(square)));
		lastSeen.assign(static_cast<std::size_t>(columns) * rows, NEVER);
		seen.assign(lastSeen.size(), false);
	}

	int Squares() const { return columns * rows; }

	/* The middle of square `index`, row by row. */
	void Centre(int index, float& x, float& z) const
	{
		x = (static_cast<float>(index % columns) + 0.5f) * static_cast<float>(square);
		z = (static_cast<float>(index / columns) + 0.5f) * static_cast<float>(square);
	}

	/* The sample at `frame`: which squares are in sight, row by row. */
	void Sample(int frame, const std::vector<bool>& inSight)
	{
		if (inSight.size() != seen.size()) {
			return;
		}
		seen = inSight;
		for (std::size_t index = 0; index < seen.size(); ++index) {
			lastSeen[index] = seen[index] ? frame : lastSeen[index];
		}
		sampleFrame = frame;
	}

	int SampleFrame() const { return sampleFrame; }

	/* Whether the square that holds (x, z) was in sight at the last sample; not
	 * before the first sample, nor off the grid. */
	bool InSight(float x, float z) const
	{
		if (sampleFrame < 0 || x < 0.f || z < 0.f) {
			return false;
		}
		const int column = static_cast<int>(x) / square, row = static_cast<int>(z) / square;
		if (column >= columns || row >= rows) {
			return false;
		}
		return seen[static_cast<std::size_t>(row) * columns + column];
	}

	/* Per cell of the grid at the last sample: the share of its squares in sight, and
	 * how long ago they were last in sight on average, as a share of UNSEEN_FRAMES (a
	 * square never seen: one). The squares below the grid's last row are left out, as
	 * the queries leave them. */
	SightCells Cells(const Layout& layout) const
	{
		SightCells cells;
		if (sampleFrame < 0) {
			return cells;
		}
		cells.known = true;
		std::array<int, CELLS> count{};
		for (int index = 0; index < Squares(); ++index) {
			if (!Counted(index, layout)) {
				continue;
			}
			float x = 0.f, z = 0.f;
			Centre(index, x, z);
			const int cell = layout.CellOf(x, z);
			const int age = lastSeen[static_cast<std::size_t>(index)] == NEVER
				? UNSEEN_FRAMES
				: std::min(sampleFrame - lastSeen[static_cast<std::size_t>(index)], UNSEEN_FRAMES);
			cells.inSight[cell] += seen[static_cast<std::size_t>(index)] ? 1. : 0.;
			cells.unseenAge[cell] += static_cast<double>(age) / UNSEEN_FRAMES;
			++count[cell];
		}
		for (int cell = 0; cell < CELLS; ++cell) {
			cells.covered[cell] = count[cell] > 0;
			if (count[cell] > 0) {
				cells.inSight[cell] /= count[cell];
				cells.unseenAge[cell] /= count[cell];
			}
		}
		return cells;
	}

	/* The share of the squares within `reach` of (x, z) the team saw within `frames`
	 * of the last sample (08_knowledge.sql's start_samples); -1 when there are none. */
	double SeenNear(const Layout& layout, float x, float z, float reach, int frames) const
	{
		int counted = 0, recent = 0;
		for (int index = 0; index < Squares(); ++index) {
			float squareX = 0.f, squareZ = 0.f;
			Centre(index, squareX, squareZ);
			const double dx = squareX - x, dz = squareZ - z;
			if (!Counted(index, layout) || dx * dx + dz * dz > static_cast<double>(reach) * reach) {
				continue;
			}
			++counted;
			const int last = lastSeen[static_cast<std::size_t>(index)];
			recent += last != NEVER && sampleFrame - last <= frames;
		}
		return counted > 0 ? static_cast<double>(recent) / counted : -1.;
	}

private:
	static constexpr int NEVER = std::numeric_limits<int>::min();

	bool Counted(int index, const Layout& layout) const
	{
		const int lastRow = static_cast<int>(std::ceil(static_cast<double>(layout.rows) * CELL / square));
		return index / columns < lastRow;
	}

	int square = 1;
	int columns = 0;
	int rows = 0;
	int sampleFrame = -1;
	std::vector<int> lastSeen;
	std::vector<bool> seen;
};

/* The enemy starts the team has not yet seen cleared (08_knowledge.sql's
 * starts_cleared): a start is cleared, for good, at the first coverage sample at which
 * the team saw CLEAR_COVERAGE of the ground within COMMANDER_REACH of it within
 * CLEAR_FRAMES, had a ground unit within CLEAR_REACH of it at a sample within
 * CLEAR_FRAMES and had no enemy commander in sight within COMMANDER_REACH of it at a
 * sample within CLEAR_FRAMES. */
class EnemyStarts {
public:
	void Add(float x, float z) { starts.push_back({.x = x, .z = z, .cleared = false, .groundFrame = {}, .commanderFrame = {}}); }

	/* The coverage sample at `coverage.SampleFrame()`, with the team's ground army and
	 * the enemy commanders in sight then. */
	void Sample(const Coverage& coverage, const Layout& layout, const std::vector<std::array<float, 2>>& ground,
		const std::vector<std::array<float, 2>>& commanders)
	{
		const int frame = coverage.SampleFrame();
		const auto anyWithin = [](const Start& start, const std::vector<std::array<float, 2>>& places, float reach) {
			return std::ranges::any_of(places, [&start, reach](const std::array<float, 2>& place) {
				const double dx = place[0] - start.x, dz = place[1] - start.z;
				return dx * dx + dz * dz <= static_cast<double>(reach) * reach;
			});
		};
		for (Start& start : starts) {
			if (start.cleared) {
				continue;
			}
			const double seen = coverage.SeenNear(layout, start.x, start.z, COMMANDER_REACH, CLEAR_FRAMES);
			if (seen < 0.) {
				continue;  // no square near it: no sample of it
			}
			start.groundFrame = anyWithin(start, ground, CLEAR_REACH) ? frame : start.groundFrame;
			start.commanderFrame = anyWithin(start, commanders, COMMANDER_REACH) ? frame : start.commanderFrame;
			start.cleared = seen >= CLEAR_COVERAGE && start.groundFrame && frame - *start.groundFrame <= CLEAR_FRAMES
				&& (!start.commanderFrame || frame - *start.commanderFrame > CLEAR_FRAMES);
		}
	}

	std::vector<std::array<float, 2>> Uncleared() const
	{
		std::vector<std::array<float, 2>> found;
		for (const Start& start : starts) {
			if (!start.cleared) {
				found.push_back({start.x, start.z});
			}
		}
		return found;
	}

private:
	struct Start {
		float x = 0.f, z = 0.f;
		bool cleared = false;
		std::optional<int> groundFrame;
		std::optional<int> commanderFrame;
	};
	std::vector<Start> starts;
};

inline bool ValidLogShares(std::span<const float> logShares, std::span<const std::uint8_t> onMap)
{
	for (std::size_t index = 0; index < logShares.size(); ++index) {
		const float value = logShares[index];
		if (onMap[index % CELLS] ? !std::isfinite(value) : value != -std::numeric_limits<float>::infinity()) {
			return false;
		}
	}
	return true;
}

/* The share of the army's metal per cell the general wants. */
inline std::array<float, CELLS> Shares(const float* logShares, const StaticPlanes& map)
{
	std::array<double, CELLS> scores{};
	double highest = -std::numeric_limits<double>::infinity();
	for (int cell = 0; cell < CELLS; ++cell) {
		if (map[ON_MAP * CELLS + cell] <= 0.f || !std::isfinite(logShares[cell])) {
			scores[cell] = -std::numeric_limits<double>::infinity();
			continue;
		}
		scores[cell] = logShares[cell];
		highest = std::max(highest, scores[cell]);
	}
	std::array<float, CELLS> shares{};
	if (!std::isfinite(highest)) {
		return shares;
	}
	double sum = 0.;
	for (int cell = 0; cell < CELLS; ++cell) {
		sum += std::isfinite(scores[cell]) ? std::exp(scores[cell] - highest) : 0.;
	}
	for (int cell = 0; cell < CELLS; ++cell) {
		shares[cell] = std::isfinite(scores[cell]) ? static_cast<float>(std::exp(scores[cell] - highest) / sum) : 0.f;
	}
	return shares;
}

/* Orders that put a place at the end of a unit's queue: MOVE, PATROL, FIGHT, and
 * ATTACK and AREA_ATTACK on the ground (reason8.army.general_data.PLACE_COMMANDS). */
constexpr std::array<int, 5> PLACE_COMMANDS = {10, 15, 16, 20, 21};

/* One order of a unit's queue as the engine gives it: its command, how many of its
 * parameters it has up to three, and the first and third of them. */
struct QueuedOrder {
	int command = 0;
	int params = 0;
	float x = 0.f, z = 0.f;
};

/* The last place in a unit's queue, the way the queries read the export's army
 * queues (reason8.army.general_data.queue_ends): the last order of PLACE_COMMANDS
 * with a position. None when the queue has none. */
inline std::optional<std::array<float, 2>> LastPlace(std::span<const QueuedOrder> queue)
{
	for (const QueuedOrder& order : queue | std::views::reverse) {
		if (std::ranges::find(PLACE_COMMANDS, order.command) != PLACE_COMMANDS.end() && order.params >= 3) {
			return std::array<float, 2>{order.x, order.z};
		}
	}
	return std::nullopt;
}

/* The matching (a stopgap standing in for the officer; module docs). */
struct ArmyUnit {
	int id = -1;
	float x = 0.f, z = 0.f;
	float metal = 0.f;
	int armyClass = -1;  // among PLACED_CLASS_NAMES
	bool idle = false;
	// where the player's orders send it (Destination), for an orders network, whose
	// answers are these places; none for a share network, whose answers are where
	// the units stand: the matching measures from where the unit stands then
	std::optional<std::array<float, 2>> destination = std::nullopt;
};

/* A unit at most this far from the last place of its queue is where it was sent:
 * reason8.army.general_data.ANSWER_SETTINGS["arrived_distance"], which
 * reason8/army/sql/general/10_answers.sql reads; tests/models/army_destinations.json
 * holds examples both must give alike. */
constexpr float ARRIVED_DISTANCE = 300.f;

/* Where a unit at (x, z) is headed as the orders network's answers count it
 * (10_answers.sql): the last place in its queue (`end`, LastPlace) while it is
 * more than ARRIVED_DISTANCE from it, else where it stands, which counts a unit
 * with no order and one that got there as held where it is. Both are first
 * written as the state export writes them, the place truncated (`%d`) and the
 * order's params rounded (`%.0f`, ties to even), so that a unit near the
 * distance or a cell's edge is read as the training read it. */
inline std::array<float, 2> Destination(float x, float z, const std::optional<std::array<float, 2>>& end)
{
	const std::array<float, 2> standing{std::trunc(x), std::trunc(z)};  // as control::ExportPlace
	if (!end) {
		return standing;
	}
	const std::array<float, 2> queued{std::nearbyint((*end)[0]), std::nearbyint((*end)[1])};
	if (std::hypot(queued[0] - standing[0], queued[1] - standing[1]) > ARRIVED_DISTANCE) {
		return queued;
	}
	return standing;
}

/* Where the player's orders send each of the first `classes` placed classes: the
 * shares of its metal per cell of the units' destinations (classes x CELLS),
 * none for a class the player has none of. A unit without a destination counts
 * where it stands. The input of an orders network that reads where its army is
 * headed; the training reads the same shares from moment_destinations of
 * reason8/army/sql/general/10_answers.sql at the step's frame
 * (reason8.army.general.OnDevice.headed). */
inline std::vector<float> HeadedShares(const std::vector<ArmyUnit>& units, int classes, const Layout& layout)
{
	std::vector<double> metal(static_cast<std::size_t>(classes) * CELLS, 0.);
	std::vector<double> total(static_cast<std::size_t>(classes), 0.);
	for (const ArmyUnit& unit : units) {
		if (unit.armyClass < 0 || unit.armyClass >= classes || !(unit.metal > 0.f)) {
			continue;
		}
		const auto [x, z] = unit.destination.value_or(std::array<float, 2>{unit.x, unit.z});
		const auto at = static_cast<std::size_t>(unit.armyClass) * CELLS + static_cast<std::size_t>(layout.CellOf(x, z));
		metal[at] += unit.metal;
		total[static_cast<std::size_t>(unit.armyClass)] += unit.metal;
	}
	std::vector<float> shares(metal.size(), 0.f);
	for (std::size_t index = 0; index < shares.size(); ++index) {
		const double classMetal = total[index / CELLS];
		shares[index] = classMetal > 0. ? static_cast<float>(metal[index] / classMetal) : 0.f;
	}
	return shares;
}

using Places = std::array<int, CELLS>;

/* Where a unit's last order sent it: the cell, and the cell of the point it was
 * given, the nearest to the cell's centre it can reach. */
struct SentTo {
	int cell = -1;
	int reachable = -1;
};

enum class Placing { KEPT, ON_THE_WAY, ORDER };

/* Whether a unit assigned to `cell`, standing in `unitCell`, needs an order. It
 * needs none when it stands in the cell, idle or sent there (a unit crossing the
 * cell on its way elsewhere does), when it is on its way there, or when it
 * stopped where its order to the cell could take it. For an orders network,
 * `destinationCell` is the cell of its Destination: it needs none when that is
 * the cell, unless the last order sent to it, which the governor may still
 * hold, goes elsewhere. */
inline Placing PlacingOf(int cell, int unitCell, bool idle, const SentTo* last,
	std::optional<int> destinationCell = std::nullopt)
{
	// an orders network's answers count a unit where its orders send it: one headed
	// for its cell, by whichever order, needs none, and one held there is kept
	const bool sentToDestination = last == nullptr || last->cell == destinationCell || last->reachable == destinationCell;
	if (destinationCell && *destinationCell == cell && sentToDestination) {
		return unitCell == cell ? Placing::KEPT : Placing::ON_THE_WAY;
	}
	const bool sentHere = last != nullptr && last->cell == cell;
	if (unitCell == cell && (idle || sentHere)) {
		return Placing::KEPT;
	}
	if (sentHere && !idle) {
		return Placing::ON_THE_WAY;
	}
	if (sentHere && unitCell == last->reachable) {
		return Placing::KEPT;
	}
	return Placing::ORDER;
}


/* How many of a class's `count` units each cell is to hold: the class's shares
 * times the count, rounded down, and the units left over to the cells with the
 * largest remainders. Among equal remainders the cell that held more of the
 * class's units at the last decision (`before`) comes first, then the lower
 * cell. A cell with no share gets none. With `headed`, the units the player's
 * orders send to each cell, a cell that more units are headed for than it
 * holds rounded down gets its leftover unit first: rounding alone does not
 * take a unit off a place the answer still holds, which would be an order to
 * turn back. */
inline Places PlacesOf(
	const std::array<float, CELLS>& shares, int count, const Places& before, const Places& headed = Places{})
{
	Places places{};
	if (count <= 0) {
		return places;
	}
	double total = 0.;
	for (int cell = 0; cell < CELLS; ++cell) {
		const float raw = shares[static_cast<std::size_t>(cell)];
		if (std::isfinite(raw) && raw > 0.f) {
			total += raw;
		}
	}
	if (!(total > 0.)) {
		return places;
	}
	std::array<double, CELLS> remainders{};
	int given = 0;
	for (int cell = 0; cell < CELLS; ++cell) {
		const float raw = shares[static_cast<std::size_t>(cell)];
		const double share = std::isfinite(raw) && raw > 0.f ? static_cast<double>(raw) / total : 0.;
		double wanted = share * count;
		// a whole number the division misses by a rounding error is that number, or
		// the units headed elsewhere would take its last unit
		if (const double whole = std::round(wanted); std::abs(wanted - whole) < 1e-9 * std::max<double>(1, whole)) {
			wanted = whole;
		}
		places[static_cast<std::size_t>(cell)] = static_cast<int>(std::floor(wanted));
		remainders[static_cast<std::size_t>(cell)] = wanted - std::floor(wanted);
		given += places[static_cast<std::size_t>(cell)];
	}
	std::array<int, CELLS> order{};
	std::iota(order.begin(), order.end(), 0);
	std::ranges::sort(order, [&](int one, int other) {
		if (remainders[static_cast<std::size_t>(one)] != remainders[static_cast<std::size_t>(other)]) {
			return remainders[static_cast<std::size_t>(one)] > remainders[static_cast<std::size_t>(other)];
		}
		if (before[static_cast<std::size_t>(one)] != before[static_cast<std::size_t>(other)]) {
			return before[static_cast<std::size_t>(one)] > before[static_cast<std::size_t>(other)];
		}
		return one < other;
	});
	std::array<bool, CELLS> raised{};
	for (const int cell : order) {
		const auto at = static_cast<std::size_t>(cell);
		if (given < count && remainders[at] > 0. && headed[at] > places[at]) {
			++places[at];
			raised[at] = true;
			++given;
		}
	}
	for (int index = 0; given < count && index < CELLS; ++index) {
		const int cell = order[static_cast<std::size_t>(index)];
		const float raw = shares[static_cast<std::size_t>(cell)];
		if (!raised[static_cast<std::size_t>(cell)] && std::isfinite(raw) && raw > 0.f) {  // never a cell off the map
			++places[static_cast<std::size_t>(cell)];
			++given;
		}
	}
	return places;
}

/* Map units a unit at (x, z) travels to enter a grid cell: none inside it. */
inline float TravelInto(const Layout& layout, int cell, float x, float z)
{
	float centreX = 0.f, centreZ = 0.f;
	layout.Centre(cell, centreX, centreZ);
	const float half = 0.5f * CELL;
	const float outX = std::max(0.f, std::fabs(x - centreX) - half);
	const float outZ = std::max(0.f, std::fabs(z - centreZ) - half);
	return std::hypot(outX, outZ);
}

/* A unit's cell at the last decision wins over another cell of the same travel
 * by this many map units. */
constexpr float KEEP_PLACE = 1e-3f;

/* The cell of each of `units` (in their order): every unit gets one of the
 * places, and the units' travel into their cells adds up to the least it can,
 * from where each stands or, when it has one, from its destination. Successive
 * shortest paths, the Hungarian method with all places of a cell as one column:
 * each unit joins by the cheapest chain of moves of units placed before it,
 * found by Dijkstra's method over the K cells with places. A unit
 * costs O(K^2) plus O(m K) for the m units of each full cell the search passes
 * whose members changed since it was last passed, so O(n^2 K) at worst for n
 * units and far less when the places near each unit are free. `previous` holds
 * the units' cells at the last decision. */
inline std::vector<int> Match(const std::vector<const ArmyUnit*>& units, const Places& places,
	const std::unordered_map<int, int>& previous, const Layout& layout)
{
	const int count = static_cast<int>(units.size());
	std::vector<int> cellOf;  // the grid cell of each cell with places
	std::vector<int> free;
	for (int cell = 0; cell < CELLS; ++cell) {
		if (places[static_cast<std::size_t>(cell)] > 0) {
			cellOf.push_back(cell);
			free.push_back(places[static_cast<std::size_t>(cell)]);
		}
	}
	if (count == 0 || std::accumulate(free.begin(), free.end(), 0) != count) {
		return {};
	}
	const int columns = static_cast<int>(cellOf.size());
	const auto at = [columns](int unit, int column) {
		return static_cast<std::size_t>(unit) * static_cast<std::size_t>(columns) + static_cast<std::size_t>(column);
	};
	// travel from every unit into every cell with places, read many times below
	std::vector<double> travel(static_cast<std::size_t>(count) * static_cast<std::size_t>(columns));
	for (int unit = 0; unit < count; ++unit) {
		const ArmyUnit& placed = *units[static_cast<std::size_t>(unit)];
		const auto found = previous.find(placed.id);
		const int previousCell = found == previous.end() ? -1 : found->second;
		for (int column = 0; column < columns; ++column) {
			const int cell = cellOf[static_cast<std::size_t>(column)];
			const auto [fromX, fromZ] = placed.destination.value_or(std::array<float, 2>{placed.x, placed.z});
			travel[at(unit, column)] = TravelInto(layout, cell, fromX, fromZ) - (cell == previousCell ? KEEP_PLACE : 0.f);
		}
	}
	// A unit's reduced cost for a cell is its travel less the cell's potential;
	// every placed unit stands in a cell of its least reduced cost, so the
	// moves between cells cost no less than 0 and Dijkstra's method holds.
	std::vector<double> potential(static_cast<std::size_t>(columns), 0.);
	std::vector<std::vector<int>> members(static_cast<std::size_t>(columns));
	// the cheapest move out of a full cell into each other cell, and its unit
	std::vector<double> exitCost(static_cast<std::size_t>(columns) * static_cast<std::size_t>(columns));
	std::vector<int> exitUnit(static_cast<std::size_t>(columns) * static_cast<std::size_t>(columns));
	std::vector<bool> exitsKnown(static_cast<std::size_t>(columns), false);
	std::vector<double> distance(static_cast<std::size_t>(columns));
	std::vector<int> fromColumn(static_cast<std::size_t>(columns)), byUnit(static_cast<std::size_t>(columns));
	std::vector<bool> settled(static_cast<std::size_t>(columns));
	std::vector<int> columnOfUnit(static_cast<std::size_t>(count), -1);
	const auto knowExits = [&](int column) {
		if (exitsKnown[static_cast<std::size_t>(column)]) {
			return;
		}
		const std::size_t row = static_cast<std::size_t>(column) * static_cast<std::size_t>(columns);
		std::fill_n(exitCost.begin() + static_cast<std::ptrdiff_t>(row), columns, std::numeric_limits<double>::infinity());
		for (int moved : members[static_cast<std::size_t>(column)]) {
			const double leave = travel[at(moved, column)];
			for (int other = 0; other < columns; ++other) {
				const double cost = travel[at(moved, other)] - leave;
				if (cost < exitCost[row + static_cast<std::size_t>(other)]) {
					exitCost[row + static_cast<std::size_t>(other)] = cost;
					exitUnit[row + static_cast<std::size_t>(other)] = moved;
				}
			}
		}
		exitsKnown[static_cast<std::size_t>(column)] = true;
	};
	for (int unit = 0; unit < count; ++unit) {
		for (int column = 0; column < columns; ++column) {
			distance[static_cast<std::size_t>(column)] = travel[at(unit, column)] - potential[static_cast<std::size_t>(column)];
			fromColumn[static_cast<std::size_t>(column)] = -1;
			byUnit[static_cast<std::size_t>(column)] = unit;
			settled[static_cast<std::size_t>(column)] = false;
		}
		int target = -1;
		while (target < 0) {
			int nearest = -1;
			for (int column = 0; column < columns; ++column) {
				if (!settled[static_cast<std::size_t>(column)]
					&& (nearest < 0 || distance[static_cast<std::size_t>(column)] < distance[static_cast<std::size_t>(nearest)])) {
					nearest = column;
				}
			}
			settled[static_cast<std::size_t>(nearest)] = true;
			if (free[static_cast<std::size_t>(nearest)] > 0) {
				target = nearest;
				break;
			}
			knowExits(nearest);
			const std::size_t row = static_cast<std::size_t>(nearest) * static_cast<std::size_t>(columns);
			for (int other = 0; other < columns; ++other) {
				if (settled[static_cast<std::size_t>(other)]) {
					continue;
				}
				const double reached = distance[static_cast<std::size_t>(nearest)] + exitCost[row + static_cast<std::size_t>(other)]
					+ potential[static_cast<std::size_t>(nearest)] - potential[static_cast<std::size_t>(other)];
				if (reached < distance[static_cast<std::size_t>(other)]) {
					distance[static_cast<std::size_t>(other)] = reached;
					fromColumn[static_cast<std::size_t>(other)] = nearest;
					byUnit[static_cast<std::size_t>(other)] = exitUnit[row + static_cast<std::size_t>(other)];
				}
			}
		}
		const double reach = distance[static_cast<std::size_t>(target)];
		for (int column = 0; column < columns; ++column) {
			potential[static_cast<std::size_t>(column)] += std::min(distance[static_cast<std::size_t>(column)], reach);
		}
		--free[static_cast<std::size_t>(target)];
		for (int column = target; column >= 0;) {
			const int moved = byUnit[static_cast<std::size_t>(column)];
			const int from = fromColumn[static_cast<std::size_t>(column)];
			members[static_cast<std::size_t>(column)].push_back(moved);
			exitsKnown[static_cast<std::size_t>(column)] = false;
			columnOfUnit[static_cast<std::size_t>(moved)] = column;
			if (from >= 0) {
				std::vector<int>& left = members[static_cast<std::size_t>(from)];
				left.erase(std::ranges::find(left, moved));
				exitsKnown[static_cast<std::size_t>(from)] = false;
			}
			column = from;
		}
	}
	std::vector<int> cells(static_cast<std::size_t>(count), -1);
	for (int unit = 0; unit < count; ++unit) {
		cells[static_cast<std::size_t>(unit)] = cellOf[static_cast<std::size_t>(columnOfUnit[static_cast<std::size_t>(unit)])];
	}
	return cells;
}

/* Every unit's cell: each class's units shared out over the cells by its map
 * (`shares`, one per class; PlacesOf) and matched to those places (Match).
 * `previous` holds the units' cells at the last decision. */
inline std::unordered_map<int, int> Assign(const std::vector<ArmyUnit>& units,
	std::span<const std::array<float, CELLS>> shares, const std::unordered_map<int, int>& previous,
	const Layout& layout)
{
	std::vector<std::vector<const ArmyUnit*>> byClass(shares.size());
	std::vector<Places> before(shares.size());
	std::vector<Places> headed(shares.size());
	for (const ArmyUnit& unit : units) {
		if (unit.armyClass < 0 || unit.armyClass >= std::ssize(shares)) {
			continue;
		}
		byClass[static_cast<std::size_t>(unit.armyClass)].push_back(&unit);
		if (unit.destination) {
			const auto [x, z] = *unit.destination;
			++headed[static_cast<std::size_t>(unit.armyClass)][static_cast<std::size_t>(layout.CellOf(x, z))];
		}
		const auto found = previous.find(unit.id);
		if (found != previous.end() && found->second >= 0 && found->second < CELLS) {
			++before[static_cast<std::size_t>(unit.armyClass)][static_cast<std::size_t>(found->second)];
		}
	}
	std::unordered_map<int, int> assigned;
	for (int armyClass = 0; armyClass < std::ssize(shares); ++armyClass) {
		const std::vector<const ArmyUnit*>& members = byClass[static_cast<std::size_t>(armyClass)];
		const Places places = PlacesOf(shares[static_cast<std::size_t>(armyClass)], static_cast<int>(members.size()),
			before[static_cast<std::size_t>(armyClass)], headed[static_cast<std::size_t>(armyClass)]);
		const std::vector<int> cells = Match(members, places, previous, layout);
		for (std::size_t index = 0; index < cells.size(); ++index) {
			assigned[members[index]->id] = cells[index];
		}
	}
	return assigned;
}

/* Where a place lies between the two sides: its distance to the nearest own-side start
 * over that to it and to the nearest enemy start (0 at home, 1 at the enemy's start). */
inline double WayForward(const std::vector<Start>& starts, int allyTeam, float x, float z)
{
	double toOwn = std::numeric_limits<double>::infinity(), toEnemy = std::numeric_limits<double>::infinity();
	for (const Start& start : starts) {
		double& nearest = start.allyTeam == allyTeam ? toOwn : toEnemy;
		nearest = std::min(nearest, static_cast<double>(std::hypot(x - start.x, z - start.z)));
	}
	if (!std::isfinite(toOwn) || !std::isfinite(toEnemy) || toOwn + toEnemy <= 0.) {
		return 0.;
	}
	return toOwn / (toOwn + toEnemy);
}

}  // namespace reason8::general

#endif  // REASON8_GENERAL_INPUTS_H
