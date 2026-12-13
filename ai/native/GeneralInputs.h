/* Reason8 army general: the general's inputs, its moments, the tilt that
 * explores how far forward it sends the army, and the dispatcher that turns
 * its shares into orders. GPL-2.0-or-later.
 *
 * The inputs are those `reason8.army.general.pack` makes from the SQL of
 * tools/sql/army_general: per cell of CELL map units, on a SIDE x SIDE grid
 * flipped so that the player's start is in the low corner, what the player's
 * team knew at the moment (its army, scouts, structures, extractors and
 * builders, the allies', the enemy in sight and on radar, its units hurt and
 * lost, recent events weighed by their age), the map (the starts, how far
 * each cell is towards the enemy, the metal spots), and the moment (minute,
 * army size, scouts, tick or event and which events), every value rounded to
 * half precision as the packed examples hold it.
 *
 * The dispatcher is a stopgap standing in for the officer, the model that is
 * to place the army's units from the general's map (docs/research/
 * army-general.md, ADR 0006): each cell's target is its share of the army's
 * metal, and cells over their target send their nearest units to the nearest
 * cells under it, as attack-moves to the cell's centre.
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
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8::general {

constexpr int CELL = 1024;
constexpr int SIDE = 12;
constexpr int CELLS = SIDE * SIDE;
constexpr int SECOND = 30;
/* The settings of the moments and the inputs (tools.army_general_data.SETTINGS),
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

inline const std::array<const char*, 24> CELL_CHANNEL_NAMES = {"own_army", "own_scouts", "ally_army",
	"ally_structures", "enemy_army", "enemy_structures", "lost_metal", "own_structures", "ally_extractors", "damaged",
	"enemy_radar", "enemy_players", "own_builders", "own_commander", "own_extractors", "own_share", "event_ping",
	"event_help", "event_threat", "event_ally_threat", "event_big", "event_loss", "event_sighting", "event_arrival"};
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
	FIRST_EVENT_CHANNEL
};
/* The channels holding metal (log1p of hundreds) and counts (log1p). */
constexpr int LAST_METAL_CHANNEL = OWN_STRUCTURES;
constexpr int LAST_COUNT_CHANNEL = OWN_EXTRACTORS;
enum StaticChannel { ON_MAP, X, Z, FRONT, OWN_START, ALLY_STARTS, ACROSS_START, ENEMY_STARTS, METAL_SPOTS };

/* The kinds of event, in the order of their channels. */
enum EventKind { PING, HELP, THREAT, ALLY_THREAT, BIG, LOSS, SIGHTING, ARRIVAL, EVENT_KINDS };
inline const std::array<const char*, EVENT_KINDS> EVENT_KIND_NAMES = {
	"ping", "help", "threat", "ally_threat", "big", "loss", "sighting", "arrival"};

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

	int Column(float x) const { return std::clamp(static_cast<int>(std::floor(x / CELL)), 0, columns - 1); }
	int Row(float z) const { return std::clamp(static_cast<int>(std::floor(z / CELL)), 0, rows - 1); }
	/* The grid's cell of the map's column and row. */
	int Canonical(int column, int row) const
	{
		const int x = flipX ? columns - 1 - column : column;
		const int z = flipZ ? rows - 1 - row : row;
		return z * SIDE + x;
	}
	int CellOf(float x, float z) const { return Canonical(Column(x), Row(z)); }
	bool OnMap(int cell) const { return cell % SIDE < columns && cell / SIDE < rows; }
	/* The map's place at the middle of a grid cell. */
	void Centre(int cell, float& x, float& z) const
	{
		const int gridX = cell % SIDE, gridZ = cell / SIDE;
		const int column = flipX ? columns - 1 - gridX : gridX;
		const int row = flipZ ? rows - 1 - gridZ : gridZ;
		x = (static_cast<float>(column) + 0.5f) * CELL;
		z = (static_cast<float>(row) + 0.5f) * CELL;
	}
	/* Map units between the middles of two grid cells. */
	static float Between(int one, int other)
	{
		return CELL * std::hypot(static_cast<float>(one % SIDE - other % SIDE), static_cast<float>(one / SIDE - other / SIDE));
	}
};

struct Start {
	int team = -1;
	int allyTeam = -1;
	float x = 0.f, z = 0.f;
};

/* A start's counterpart across the front: the maps' layouts match after a reflection
 * over their midline (reason8.army.general.mirrored); false on a map with no front
 * known. */
inline bool Mirrored(const std::string& map, float width, float depth, float x, float z, float& mirroredX,
	float& mirroredZ)
{
	if (map.rfind("All That Glitters", 0) == 0) {
		mirroredX = x;
		mirroredZ = depth - z;
		return true;
	}
	if (map.rfind("Rosetta", 0) == 0) {
		mirroredX = width - x;
		mirroredZ = z;
		return true;
	}
	if (map.rfind("Supreme Isthmus", 0) == 0) {
		mirroredX = z;
		mirroredZ = x;
		return true;
	}
	return false;
}

/* Each team's opponent across the front: the enemy start nearest its mirrored start,
 * paired one to one between the two ally teams with the least total squared distance
 * (reason8.army.general.across_front). Empty with other than two ally teams or on a
 * map with no front known. */
inline std::map<int, int> AcrossFront(const std::string& map, const std::vector<Start>& starts, float width, float depth)
{
	std::map<int, std::vector<Start>> sides;
	for (const Start& start : starts) {
		sides[start.allyTeam].push_back(start);
	}
	std::map<int, int> pairs;
	if (sides.size() != 2) {
		return pairs;
	}
	std::vector<Start> first = sides.begin()->second, second = std::next(sides.begin())->second;
	const auto byTeam = [](const Start& one, const Start& other) { return one.team < other.team; };
	std::sort(first.begin(), first.end(), byTeam);
	std::sort(second.begin(), second.end(), byTeam);
	std::vector<std::vector<double>> cost(first.size(), std::vector<double>(second.size()));
	for (std::size_t row = 0; row < first.size(); ++row) {
		float mirroredX = 0.f, mirroredZ = 0.f;
		if (!Mirrored(map, width, depth, first[row].x, first[row].z, mirroredX, mirroredZ)) {
			return pairs;
		}
		for (std::size_t column = 0; column < second.size(); ++column) {
			const double dx = mirroredX - second[column].x, dz = mirroredZ - second[column].z;
			cost[row][column] = dx * dx + dz * dz;
		}
	}
	// the side with fewer teams is matched in full; teams are at most a handful
	const bool transposed = first.size() > second.size();
	const std::size_t rows = transposed ? second.size() : first.size();
	const std::size_t columns = transposed ? first.size() : second.size();
	const auto at = [&](std::size_t row, std::size_t column) { return transposed ? cost[column][row] : cost[row][column]; };
	std::vector<int> best(rows, -1), current(rows, -1);
	std::vector<bool> used(columns, false);
	double bestCost = std::numeric_limits<double>::infinity();
	const auto search = [&](auto& self, std::size_t row, double sum) -> void {
		if (sum >= bestCost) {
			return;
		}
		if (row == rows) {
			bestCost = sum;
			best = current;
			return;
		}
		for (std::size_t column = 0; column < columns; ++column) {
			if (used[column]) {
				continue;
			}
			used[column] = true;
			current[row] = static_cast<int>(column);
			self(self, row + 1, sum + at(row, column));
			used[column] = false;
		}
	};
	search(search, 0, 0.);
	for (std::size_t row = 0; row < rows; ++row) {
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
		if (!enemies.empty()) {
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
};

/* An enemy unit in the team's sight or on its radar only. */
struct Enemy {
	float x = 0.f, z = 0.f;
	bool inSight = true;
	int owner = -1;
	float metal = 0.f;
	bool mobileArmy = false;  // an army class or a scout
	bool moves = false;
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
		} else {
			at[ALLY_ARMY][cell] += unit.army || unit.scout ? unit.metal : 0.;
			at[ALLY_EXTRACTORS][cell] += unit.extractor;
			at[ALLY_STRUCTURES][cell] += unit.structure && !unit.extractor ? unit.metal : 0.;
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
		if (age < 0 || age >= EVENT_FRAMES) {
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
			} else if (channel <= LAST_METAL_CHANNEL) {
				packed = std::log1p(value / 100.f);
			} else if (channel <= LAST_COUNT_CHANNEL) {
				packed = std::log1p(value);
			}
			grid[static_cast<std::size_t>(channel) * CELLS + cell] = RoundToHalf(packed);
		}
	}
	std::copy(map.begin(), map.end(), grid.begin() + static_cast<std::ptrdiff_t>(CELL_CHANNELS) * CELLS);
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

/* When the general decides (tools/sql/army_general/05_moments.sql): every TICK_FRAMES,
 * and at the first event of each stretch of DEBOUNCE_FRAMES that makes a moment, but
 * not in the stretch a tick begins. An event becomes known when the AI hears of it,
 * at or after its frame: the moment is at the frame it is known, and has the kinds of
 * the stretch known by then. */
class MomentClock {
public:
	/* An event of the moment kind `kind` known at `known`, which happened at `frame`. */
	void Heard(int kind, int frame, int known)
	{
		if (kind < 0 || frame < TICK_FRAMES) {
			return;
		}
		const int stretch = frame / DEBOUNCE_FRAMES;
		if (stretch % (TICK_FRAMES / DEBOUNCE_FRAMES) == 0 || decided.count(stretch) > 0) {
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
			if (arrivedLast.count(place) == 0 || lastSnapshot != frame - SNAPSHOT_FRAMES) {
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

/* The share of the army's metal per cell the general wants, with the tilt: `tilt`
 * times each cell's way to the enemy added to its score before the shares are made
 * again to add up to one over the map. */
inline std::array<float, CELLS> Shares(const float* logShares, const StaticPlanes& map, double tilt)
{
	std::array<double, CELLS> scores{};
	double highest = -std::numeric_limits<double>::infinity();
	for (int cell = 0; cell < CELLS; ++cell) {
		if (map[ON_MAP * CELLS + cell] <= 0.f || !std::isfinite(logShares[cell])) {
			scores[cell] = -std::numeric_limits<double>::infinity();
			continue;
		}
		scores[cell] = logShares[cell] + tilt * map[FRONT * CELLS + cell];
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

/* How far the general's shares are tilted forward (the AI option general_tilt): not
 * at all, by a fixed β, or by a β drawn for each block of BLOCK_FRAMES from
 * EXPLORE_FROM on, uniformly from the levels (the AI option general_tilt_levels,
 * DEFAULT_LEVELS), from a random stream seeded by the game's seed and the team. The
 * tilt added to a cell's score is β times the scale. */
class Tilt {
public:
	static constexpr int EXPLORE_FROM = 90 * SECOND;
	static constexpr int BLOCK_FRAMES = 180 * SECOND;
	static constexpr const char* DEFAULT_LEVELS = "0,3";

	/* From the option's value: "0" or none, a number, or "explore"; false for
	 * another value. */
	bool Parse(const char* value)
	{
		explore = false;
		fixed = 0.;
		if (value == nullptr || *value == '\0') {
			return true;
		}
		if (std::strcmp(value, "explore") == 0) {
			explore = true;
			return true;
		}
		return Number(value, fixed);
	}

	/* The levels `explore` draws from, as numbers separated by commas; none
	 * keeps DEFAULT_LEVELS. False for another value. */
	bool ParseLevels(const char* value)
	{
		const std::string text = value == nullptr || *value == '\0' ? DEFAULT_LEVELS : value;
		std::vector<double> parsed;
		std::size_t from = 0;
		while (from <= text.size()) {
			const std::size_t comma = std::min(text.find(',', from), text.size());
			double level = 0.;
			if (!Number(text.substr(from, comma - from).c_str(), level)) {
				return false;
			}
			parsed.push_back(level);
			from = comma + 1;
		}
		levels = parsed;
		return true;
	}

	void Seed(std::uint64_t seed) { stream.seed(seed); }
	bool Explores() const { return explore; }
	const std::vector<double>& Levels() const { return levels; }

	/* β at `frame`, the chance it had of being drawn, and its block (-1 for none). */
	double Beta(int frame, double& probability, int& block)
	{
		block = -1;
		probability = 1.;
		if (!explore) {
			return fixed;
		}
		if (frame < EXPLORE_FROM) {
			return 0.;
		}
		block = (frame - EXPLORE_FROM) / BLOCK_FRAMES;
		while (static_cast<int>(drawn.size()) <= block) {
			std::uniform_int_distribution<int> pick(0, static_cast<int>(levels.size()) - 1);
			drawn.push_back(levels[static_cast<std::size_t>(pick(stream))]);
		}
		const double beta = drawn[static_cast<std::size_t>(block)];
		// a level listed twice is drawn twice as often
		probability = static_cast<double>(std::count(levels.begin(), levels.end(), beta)) / static_cast<double>(levels.size());
		return beta;
	}

private:
	static bool Number(const char* text, double& value)
	{
		char* end = nullptr;
		value = std::strtod(text, &end);
		return end != text && *end == '\0' && std::isfinite(value);
	}

	bool explore = false;
	double fixed = 0.;
	std::vector<double> levels = {0., 3.};
	std::mt19937_64 stream;
	std::vector<double> drawn;
};

/* The dispatcher (a stopgap standing in for the officer; module docs). */
struct ArmyUnit {
	int id = -1;
	float x = 0.f, z = 0.f;
	float metal = 0.f;
	bool idle = false;
};

/* The dispatcher's last order to a unit: when, to which cell, and that cell's share then. */
struct Sent {
	int frame = 0;
	int cell = -1;
	float share = 0.f;
};

struct Move {
	int from = -1;
	int to = -1;
	std::vector<int> units;
	float metal = 0.f;
};

/* A unit ordered this recently counts where it was sent, and is not ordered again
 * unless that cell's share halves. */
constexpr int ORDER_LOCK_FRAMES = 30 * SECOND;
/* A cell sends units only when over its target by this share of the army, and by
 * SURPLUS_METAL. */
constexpr float SURPLUS_SHARE = 0.10f;
constexpr float SURPLUS_METAL = 200.f;
/* The most gestures of one decision (ADR 0006). */
constexpr int MAX_GESTURES = 3;

/* Each cell's target is its share of the army's metal. A unit counts in the cell it
 * stands in, or in the one it was sent to in the last ORDER_LOCK_FRAMES. The cell
 * furthest over its target, by more than SURPLUS_SHARE of the army and SURPLUS_METAL,
 * sends units to the cell furthest under its target (the nearest of equals): its idle units first, then the
 * nearest to that cell, until the surplus or the shortfall is covered; up to
 * MAX_GESTURES times. */
inline std::vector<Move> Dispatch(const std::vector<ArmyUnit>& units, const std::array<float, CELLS>& shares,
	const std::unordered_map<int, Sent>& sent, int frame, const Layout& layout)
{
	double army = 0.;
	std::array<double, CELLS> current{};
	std::array<std::vector<const ArmyUnit*>, CELLS> movable;
	for (const ArmyUnit& unit : units) {
		army += unit.metal;
		int cell = layout.CellOf(unit.x, unit.z);
		bool free = true;
		const auto last = sent.find(unit.id);
		if (last != sent.end() && frame - last->second.frame < ORDER_LOCK_FRAMES) {
			cell = last->second.cell;
			free = shares[static_cast<std::size_t>(cell)] <= 0.5f * last->second.share;
		}
		current[static_cast<std::size_t>(cell)] += unit.metal;
		if (free) {
			movable[static_cast<std::size_t>(cell)].push_back(&unit);
		}
	}
	std::vector<Move> moves;
	if (army <= 0.) {
		return moves;
	}
	const double threshold = std::max(static_cast<double>(SURPLUS_SHARE) * army, static_cast<double>(SURPLUS_METAL));
	std::set<int> exhausted;
	while (static_cast<int>(moves.size()) < MAX_GESTURES) {
		int from = -1;
		double surplus = threshold;
		for (int cell = 0; cell < CELLS; ++cell) {
			const double over = current[cell] - shares[cell] * army;
			if (over > surplus && exhausted.count(cell) == 0 && !movable[cell].empty()) {
				from = cell;
				surplus = over;
			}
		}
		if (from < 0) {
			break;
		}
		// the cell furthest under its target: the nearest one under it is next to
		// home for an army at home, and sending there kept a tilted army at home
		int to = -1;
		double shortfall = 0.;
		float nearest = std::numeric_limits<float>::infinity();
		for (int cell = 0; cell < CELLS; ++cell) {
			const double under = shares[cell] * army - current[cell];
			const float distance = Layout::Between(from, cell);
			if (layout.OnMap(cell) && under > 0. && (under > shortfall || (under == shortfall && distance < nearest))) {
				shortfall = under;
				nearest = distance;
				to = cell;
			}
		}
		if (to < 0) {
			break;
		}
		const double amount = std::min(surplus, shares[to] * army - current[to]);
		float toX = 0.f, toZ = 0.f;
		layout.Centre(to, toX, toZ);
		std::vector<const ArmyUnit*>& candidates = movable[from];
		std::sort(candidates.begin(), candidates.end(), [toX, toZ](const ArmyUnit* one, const ArmyUnit* other) {
			if (one->idle != other->idle) {
				return one->idle;
			}
			const float first = std::hypot(one->x - toX, one->z - toZ), second = std::hypot(other->x - toX, other->z - toZ);
			return first != second ? first < second : one->id < other->id;
		});
		Move move;
		move.from = from;
		move.to = to;
		std::size_t taken = 0;
		while (taken < candidates.size() && (move.units.empty() || move.metal < amount)) {
			move.units.push_back(candidates[taken]->id);
			move.metal += candidates[taken]->metal;
			++taken;
		}
		candidates.erase(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(taken));
		current[from] -= move.metal;
		current[to] += move.metal;
		if (candidates.empty()) {
			exhausted.insert(from);
		}
		moves.push_back(std::move(move));
	}
	return moves;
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
