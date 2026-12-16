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
#include <limits>
#include <map>
#include <numeric>
#include <optional>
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

/* The classes of the army an eight-class general places, each on its own map
 * (reason8.army.general.PLACED_CLASSES). */
inline constexpr std::array<const char*, 8> PLACED_CLASS_NAMES = {"raider", "assault", "artillery", "antiair", "support", "air", "naval", "scout"};
/* The seven combat and support classes in the inputs and seven-class models
 * (reason8.army.general.CLASSES), excluding scouts. */
inline constexpr auto CLASS_NAMES = [] {
	std::array<const char*, PLACED_CLASS_NAMES.size() - 1> names{};
	std::copy_n(PLACED_CLASS_NAMES.begin(), names.size(), names.begin());
	return names;
}();
constexpr int CLASSES = static_cast<int>(CLASS_NAMES.size());
inline const std::array<const char*, 45> CELL_CHANNEL_NAMES = {"own_army", "own_scouts", "ally_army",
	"ally_structures", "enemy_army", "enemy_structures", "lost_metal", "own_structures", "ally_extractors", "damaged",
	"enemy_radar", "enemy_players", "own_builders", "own_commander", "own_extractors", "own_share", "event_ping",
	"event_help", "event_threat", "event_ally_threat", "event_big", "event_loss", "event_sighting", "event_arrival",
	"own_raider", "own_assault", "own_artillery", "own_antiair", "own_support", "own_air", "own_naval", "ally_raider",
	"ally_assault", "ally_artillery", "ally_antiair", "ally_support", "ally_air", "ally_naval", "enemy_raider",
	"enemy_assault", "enemy_artillery", "enemy_antiair", "enemy_support", "enemy_air", "enemy_naval"};
inline const std::array<const char*, 9> STATIC_NAMES = {
	"on_map", "x", "z", "front", "own_start", "ally_starts", "across_start", "enemy_starts", "metal_spots"};
inline const std::array<const char*, 13> GLOBAL_NAMES = {"minute", "army_metal", "army_units", "scout_metal", "tick",
	"ping", "help", "threat", "big", "loss", "sighting", "arrival", "hidden"};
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
enum StaticChannel { ON_MAP, X, Z, FRONT, OWN_START, ALLY_STARTS, ACROSS_START, ENEMY_STARTS, METAL_SPOTS };

/* The kinds of event, in the order of their channels. */
enum EventKind { PING, HELP, THREAT, ALLY_THREAT, BIG, LOSS, SIGHTING, ARRIVAL, EVENT_KINDS };
/* The player's, the allies' and the enemy's army of each class, after the events. */
constexpr int OWN_CLASS_CHANNEL = static_cast<int>(FIRST_EVENT_CHANNEL) + static_cast<int>(EVENT_KINDS);
constexpr int ALLY_CLASS_CHANNEL = OWN_CLASS_CHANNEL + CLASSES;
constexpr int ENEMY_CLASS_CHANNEL = ALLY_CLASS_CHANNEL + CLASSES;
static_assert(ENEMY_CLASS_CHANNEL + CLASSES == CELL_CHANNELS);
/* The channels holding metal (log1p of hundreds) and counts (log1p); the class
 * channels hold metal too. */
constexpr int LAST_METAL_CHANNEL = OWN_STRUCTURES;
constexpr int LAST_COUNT_CHANNEL = OWN_EXTRACTORS;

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
	// the side with fewer teams is matched in full via O(N^3) Hungarian assignment
	const bool transposed = first.size() > second.size();
	const std::size_t rows = transposed ? second.size() : first.size();
	const std::size_t columns = transposed ? first.size() : second.size();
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
				return pairs;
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
	std::vector<int> best(rows, -1);
	for (std::size_t column = 1; column <= columns; ++column) {
		if (match[column] > 0) {
			best[static_cast<std::size_t>(match[column] - 1)] = static_cast<int>(column - 1);
		}
	}
	for (std::size_t row = 0; row < rows; ++row) {
		if (best[row] < 0) {
			continue;
		}
		// a row is a team of the smaller side, its best column one of the other
		const std::size_t column = static_cast<std::size_t>(best[row]);
		const Start& one = transposed ? first[column] : first[row];
		const Start& other = transposed ? second[row] : second[column];
		pairs[one.team] = other.team;
		pairs[other.team] = one.team;
	}
	return pairs;
}

using StaticPlanes = std::array<float, STATIC_CHANNELS * CELLS>;

/* A player's map (reason8.army.general._static): which cells are on it, where they
 * are, how far towards the enemy, the starts and the metal spots, rounded. */
inline StaticPlanes MapInputs(const Layout& layout, const std::vector<Start>& starts, const Start* own, int acrossTeam,
	const std::vector<std::array<float, 2>>& spots)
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
		std::vector<const Start*> friends, enemies;
		for (const Start& start : starts) {
			(start.allyTeam == own->allyTeam ? friends : enemies).push_back(&start);
		}
		const auto nearest = [](const std::vector<const Start*>& group, double x, double z) {
			double best = std::numeric_limits<double>::infinity();
			for (const Start* start : group) {
				best = std::min(best, std::hypot(x - start->x, z - start->z));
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
		for (const Start* start : friends) {
			if (start->team != own->team) {
				plane(ALLY_STARTS, layout.CellOf(start->x, start->z)) += 1.;
			}
		}
		for (const Start* start : enemies) {
			plane(start->team == acrossTeam ? ACROSS_START : ENEMY_STARTS, layout.CellOf(start->x, start->z)) += 1.;
		}
	}
	for (const auto& spot : spots) {
		plane(METAL_SPOTS, layout.CellOf(spot[0], spot[1])) += 1.;
	}
	StaticPlanes rounded{};
	for (int index = 0; index < STATIC_CHANNELS * CELLS; ++index) {
		const double value = index / CELLS == METAL_SPOTS ? std::log1p(planes[index]) : planes[index];
		rounded[index] = RoundToHalf(static_cast<float>(value));
	}
	return rounded;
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
	int armyClass = -1;  // among CLASS_NAMES, for the army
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
};

using Grid = std::vector<float>;  // CHANNELS x CELLS

/* The network's inputs at a moment: the cells, the map's planes and the moment's
 * values on every cell, rounded to half precision. */
inline Grid Inputs(const View& view, const Layout& layout, const StaticPlanes& map)
{
	std::array<std::array<double, CELLS>, CELL_CHANNELS> cells{};
	for (const Friendly& unit : view.friends) {
		auto& at = cells;
		const int cell = layout.CellOf(unit.x, unit.z);
		if (unit.own) {
			at[OWN_ARMY][cell] += unit.army ? unit.metal : 0.;
			at[OWN_SCOUTS][cell] += unit.scout ? unit.metal : 0.;
			at[OWN_EXTRACTORS][cell] += unit.extractor;
			at[OWN_BUILDERS][cell] += unit.builder;
			at[OWN_COMMANDER][cell] += unit.commander;
			at[OWN_STRUCTURES][cell] += unit.structure && !unit.extractor ? unit.metal : 0.;
			if (unit.army && unit.armyClass >= 0 && unit.armyClass < CLASSES) {
				at[OWN_CLASS_CHANNEL + unit.armyClass][cell] += unit.metal;
			}
		} else {
			at[ALLY_ARMY][cell] += unit.army || unit.scout ? unit.metal : 0.;
			at[ALLY_EXTRACTORS][cell] += unit.extractor;
			at[ALLY_STRUCTURES][cell] += unit.structure && !unit.extractor ? unit.metal : 0.;
			if (unit.army && unit.armyClass >= 0 && unit.armyClass < CLASSES) {
				at[ALLY_CLASS_CHANNEL + unit.armyClass][cell] += unit.metal;
			}
		}
	}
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
		}
		if (enemy.armyClass >= 0 && enemy.armyClass < CLASSES) {
			cells[ENEMY_CLASS_CHANNEL + enemy.armyClass][cell] += enemy.metal;
		}
		if (!enemy.moves) {
			cells[ENEMY_STRUCTURES][cell] += enemy.metal;
		}
	}
	for (int cell = 0; cell < CELLS; ++cell) {
		cells[ENEMY_PLAYERS][cell] = static_cast<double>(owners[cell].size());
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
			} else if (channel <= LAST_METAL_CHANNEL || channel >= OWN_CLASS_CHANNEL) {
				packed = std::log1p(value / 100.f);
			} else if (channel <= LAST_COUNT_CHANNEL) {
				packed = std::log1p(value);
			}
			grid[static_cast<std::size_t>(channel) * CELLS + cell] = RoundToHalf(packed);
		}
	}
	std::ranges::copy(map, grid.begin() + static_cast<std::ptrdiff_t>(CELL_CHANNELS) * CELLS);
	std::array<float, GLOBAL_CHANNELS> globals{};
	globals[0] = static_cast<float>(view.timeFrame / MINUTE_SCALE);
	globals[1] = static_cast<float>(std::log1p(view.armyMetal / 1000.));
	globals[2] = static_cast<float>(std::log1p(static_cast<double>(view.armyUnits)) / 5.);
	globals[3] = static_cast<float>(std::log1p(view.scoutMetal / 100.));
	globals[4] = view.tick ? 1.f : 0.f;
	for (int kind = 0; kind < static_cast<int>(MOMENT_KIND_NAMES.size()); ++kind) {
		globals[5 + kind] = (view.kinds >> kind) & 1u ? 1.f : 0.f;
	}
	globals[12] = 0.f;  // the player's army is shown where it stands
	for (int index = 0; index < GLOBAL_CHANNELS; ++index) {
		const float value = RoundToHalf(globals[index]);
		std::fill_n(grid.begin() + static_cast<std::ptrdiff_t>(CELL_CHANNELS + STATIC_CHANNELS + index) * CELLS, CELLS, value);
	}
	return grid;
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
		waiting[stretch].push_back({kind, known});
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

/* The matching (a stopgap standing in for the officer; module docs). */
struct ArmyUnit {
	int id = -1;
	float x = 0.f, z = 0.f;
	float metal = 0.f;
	int armyClass = -1;  // among PLACED_CLASS_NAMES
	bool idle = false;
};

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
 * stopped where its order to the cell could take it. */
inline Placing PlacingOf(int cell, int unitCell, bool idle, const SentTo* last)
{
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
 * cell. A cell with no share gets none. */
inline Places PlacesOf(const std::array<float, CELLS>& shares, int count, const Places& before)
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
		const double wanted = share * count;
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
	for (int index = 0; given < count && index < CELLS; ++index) {
		const int cell = order[static_cast<std::size_t>(index)];
		const float raw = shares[static_cast<std::size_t>(cell)];
		if (std::isfinite(raw) && raw > 0.f) {  // never a cell off the map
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
 * places, and the units' travel into their cells adds up to the least it can.
 * Successive shortest paths, the Hungarian method with all places of a cell as
 * one column: each unit joins by the cheapest chain of moves of units placed
 * before it, found by Dijkstra's method over the K cells with places. A unit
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
			travel[at(unit, column)] = TravelInto(layout, cell, placed.x, placed.z) - (cell == previousCell ? KEEP_PLACE : 0.f);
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
	for (const ArmyUnit& unit : units) {
		if (unit.armyClass < 0 || unit.armyClass >= std::ssize(shares)) {
			continue;
		}
		byClass[static_cast<std::size_t>(unit.armyClass)].push_back(&unit);
		const auto found = previous.find(unit.id);
		if (found != previous.end() && found->second >= 0 && found->second < CELLS) {
			++before[static_cast<std::size_t>(unit.armyClass)][static_cast<std::size_t>(found->second)];
		}
	}
	std::unordered_map<int, int> assigned;
	for (int armyClass = 0; armyClass < std::ssize(shares); ++armyClass) {
		const std::vector<const ArmyUnit*>& members = byClass[static_cast<std::size_t>(armyClass)];
		const Places places = PlacesOf(shares[static_cast<std::size_t>(armyClass)], static_cast<int>(members.size()),
			before[static_cast<std::size_t>(armyClass)]);
		const std::vector<int> cells = Match(members, places, previous, layout);
		for (std::size_t index = 0; index < cells.size(); ++index) {
			assigned[members[index]->id] = cells[index];
		}
	}
	return assigned;
}

/* The cell the matching gives one more unit of a class, standing at `newcomer`'s
 * place: the class's units (`members`) and it shared out over the cells by the
 * class's map (PlacesOf) and matched to those places (Match), as Assign would at
 * the next decision. -1 when the map has no place. A factory's rally point:
 * `kept`, its cell now, stays while the map leaves a place there that neither a
 * unit of the class matched before holds nor one of the `heading` units on
 * their way there since, so that the point does not move for a change the
 * matching alone would make. */
inline int NewcomerCell(std::span<const ArmyUnit> members, const std::array<float, CELLS>& shares,
	const ArmyUnit& newcomer, const std::unordered_map<int, int>& previous, const Layout& layout, int kept = -1,
	int heading = 0)
{
	std::vector<const ArmyUnit*> units;
	units.reserve(members.size() + 1);
	Places before{};
	for (const ArmyUnit& unit : members) {
		units.push_back(&unit);
		const auto found = previous.find(unit.id);
		if (found != previous.end() && found->second >= 0 && found->second < CELLS) {
			++before[static_cast<std::size_t>(found->second)];
		}
	}
	units.push_back(&newcomer);
	const Places places = PlacesOf(shares, static_cast<int>(units.size()), before);
	if (kept >= 0 && kept < CELLS && places[static_cast<std::size_t>(kept)] > before[static_cast<std::size_t>(kept)] + heading) {
		return kept;
	}
	const std::vector<int> cells = Match(units, places, previous, layout);
	return cells.empty() ? -1 : cells.back();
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
