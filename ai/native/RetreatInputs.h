/* Reason8 learned retreat's inputs (docs/research/learned-retreat.md).
 * GPL-2.0-or-later.
 *
 * What the death-risk trees read of a hit army unit, built as
 * tools/sql/learned_retreat builds them from a game's state export: the
 * moments are the export's seconds (state frames, one before the engine's),
 * a unit is hit in a second when enemies damaged it in the 30 frames up to
 * it, and a fight ("episode") starts at a hit second with no hit in the
 * EPISODE_GAP frames before. Everything is what the unit's team knows: the
 * team's and its allies' army near the unit, and the enemy's army and
 * defences in the team's sight. */

#ifndef REASON8_RETREAT_INPUTS_H
#define REASON8_RETREAT_INPUTS_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace reason8::retreat {

constexpr int SECOND_FRAMES = 30;
/* Elmos around the unit that count as its fight (02_seconds.sql's `radius`). */
constexpr double RADIUS = 600.;
/* A hit after this many frames without one starts a new fight (`episode_gap`). */
constexpr int EPISODE_GAP = 600;
/* The longest look back: the damage of the last 5 s, the health 5 s before. */
constexpr int RECENT_FRAMES = 5 * SECOND_FRAMES;
constexpr int FRAMES_PER_MINUTE = 60 * SECOND_FRAMES;

/* The trees' inputs, in the order of tools/learned_retreat_train.py's INPUTS. */
constexpr std::size_t LEGACY_INPUTS = 20;
constexpr double EXPOSURE_RADIUS = 720.;
inline const std::array<const char*, 25> INPUT_NAMES = {
	"health_pct",
	"health_pct_5s_before",
	"damage_1s_share",
	"damage_5s_share",
	"metal",
	"max_health",
	"speed",
	"range",
	"minute",
	"frames_into_episode",
	"side_army_metal",
	"own_army_metal",
	"side_army_units",
	"seen_enemy_army_metal",
	"seen_enemy_army_units",
	"enemy_defence_metal",
	"home_distance",
	"front",
	"seen_balance",
	"class_index",
	"enemy_in_range_metal",
	"enemy_near_range_metal",
	"outranged_enemy_metal",
	"nearest_enemy_clearance",
	"own_commander_distance",
};
constexpr std::size_t INPUTS = INPUT_NAMES.size();
using Row = std::array<float, INPUTS>;

/* A unit type as the trees' training counts it (the model's units file). */
struct UnitType {
	bool army = false;    // of an army class, air too: counted around a hit unit
	bool defence = false;  // a defence: counted when an enemy's is in sight
	int classIndex = 0;   // 1 + its place among the rated classes; 0 for one not rated
	float metal = 0.f;
	float health = 0.f;
	float speed = 0.f;
	float range = 0.f;
};

/* A unit near the hit one: an army unit of either side, or an enemy defence. */
struct Neighbour {
	int unitId = -1;
	int team = -1;
	bool side = false;  // of the hit unit's ally team
	bool army = false;
	float x = 0.f, z = 0.f;
	float metal = 0.f;
	float range = 0.f;
	bool commander = false;
};

/* What the hit unit had around it within RADIUS (02_seconds.sql's neighbours
 * and near_defences). */
struct Around {
	double sideArmyMetal = 0.;
	double ownArmyMetal = 0.;
	long sideArmyUnits = 0;
	double seenEnemyArmyMetal = 0.;
	long seenEnemyArmyUnits = 0;
	double enemyDefenceMetal = 0.;
	double enemyInRangeMetal = 0.;
	double enemyNearRangeMetal = 0.;
	double outrangedEnemyMetal = 0.;
	double nearestEnemyClearance = RADIUS;
	double ownCommanderDistance = 9999.;
	bool exposed = false;
	bool hasCommander = false;
};

/* `neighbours` holds the side's army, the enemy's army in sight and the
 * enemy's defences in sight. */
inline Around CountAround(int unitId, int team, float x, float z, const std::vector<Neighbour>& neighbours, float ownRange = 0.f)
{
	Around around;
	for (const Neighbour& other : neighbours) {
		if (other.unitId == unitId) {
			continue;
		}
		const double dx = static_cast<double>(other.x) - x, dz = static_cast<double>(other.z) - z;
		const double distance = std::sqrt(dx * dx + dz * dz);
		if (other.commander) {
			if (other.side && other.team == team && (!around.hasCommander || distance < around.ownCommanderDistance)) {
				around.ownCommanderDistance = distance;
				around.hasCommander = true;
			}
			continue;
		}
		if (!other.side && other.range > 0.f) {
			const double clearance = distance - other.range;
			around.enemyInRangeMetal += clearance <= 0. ? other.metal : 0.;
			around.enemyNearRangeMetal += clearance <= 120. ? other.metal : 0.;
			around.outrangedEnemyMetal += distance <= RADIUS && other.range > ownRange ? other.metal : 0.;
			if (distance <= EXPOSURE_RADIUS) {
				around.exposed = true;
			}
			if (distance <= RADIUS) {
				around.nearestEnemyClearance = std::min(around.nearestEnemyClearance, clearance);
			}
		}
		if (distance > RADIUS) {
			continue;
		}
		if (!other.army) {
			around.enemyDefenceMetal += other.side ? 0. : other.metal;
			continue;
		}
		if (!other.side) {
			around.seenEnemyArmyMetal += other.metal;
			++around.seenEnemyArmyUnits;
			continue;
		}
		around.sideArmyMetal += other.metal;
		++around.sideArmyUnits;
		around.ownArmyMetal += other.team == team ? other.metal : 0.f;
	}
	return around;
}

/* One unit's enemy damage, health each second and fight. */
class UnitHits {
public:
	void Damaged(int frame, float damage) { damages.push_back({frame, damage}); }

	/* Enemy damage in the frames after `from` up to `to`. */
	double DamageIn(int from, int to) const
	{
		double sum = 0.;
		for (const Damage& damage : damages) {
			sum += damage.frame > from && damage.frame <= to ? damage.amount : 0.f;
		}
		return sum;
	}

	bool Hit(int moment) const { return DamageIn(moment - SECOND_FRAMES, moment) > 0.; }

	/* Its health percent at a moment it was looked at: each check, so the
	 * health 5 s before a half second is known too. */
	void Health(int moment, int healthPercent) { healths.push_back({moment, healthPercent}); }

	/* At a whole second: whether it starts a fight or goes on with one. */
	void Second(int moment)
	{
		if (Hit(moment)) {
			if (lastHit < 0 || moment - lastHit > EPISODE_GAP) {
				episodeStart = moment;
			}
			lastHit = moment;
		}
	}

	/* The frames since the fight of a hit at `moment` started: 0 for one that
	 * starts a fight. Between whole seconds the fight is the last second's. */
	int FramesIntoEpisode(int moment) const
	{
		if (lastHit < 0 || moment - lastHit > EPISODE_GAP) {
			return 0;
		}
		return moment - episodeStart;
	}

	/* Its health percent at `moment - RECENT_FRAMES`; NaN when it was not looked
	 * at then. */
	float HealthBefore(int moment) const
	{
		for (const Look& health : healths) {
			if (health.frame == moment - RECENT_FRAMES) {
				return static_cast<float>(health.healthPercent);
			}
		}
		return std::numeric_limits<float>::quiet_NaN();
	}

	/* Drops what no moment from `moment` on reads. */
	void Forget(int moment)
	{
		while (!damages.empty() && damages.front().frame <= moment - RECENT_FRAMES) {
			damages.pop_front();
		}
		while (!healths.empty() && healths.front().frame < moment - RECENT_FRAMES) {
			healths.pop_front();
		}
	}

	bool Empty() const { return damages.empty() && healths.empty() && lastHit < 0; }

private:
	struct Damage {
		int frame;
		float amount;
	};
	struct Look {
		int frame;
		int healthPercent;
	};
	std::deque<Damage> damages;
	std::deque<Look> healths;
	int lastHit = -1;
	int episodeStart = -1;
};

/* Where the unit's fight is from the starts: its own team's, and the
 * average of the enemy teams'. */
struct Homes {
	float ownX = 0.f, ownZ = 0.f;
	// NaN without an enemy start: `front` is then missing, as the queries' NULL
	float enemyX = std::numeric_limits<float>::quiet_NaN(), enemyZ = std::numeric_limits<float>::quiet_NaN();
};

/* The hit unit at the moment. */
struct Moment {
	int frame = 0;
	float x = 0.f, z = 0.f;
	int healthPercent = 0;
	float healthBefore = std::numeric_limits<float>::quiet_NaN();
	double damage1s = 0.;
	double damage5s = 0.;
	int framesIntoEpisode = 0;
};

inline float Distance(float x, float z, float toX, float toZ)
{
	const double dx = static_cast<double>(x) - toX, dz = static_cast<double>(z) - toZ;
	return static_cast<float>(std::sqrt(dx * dx + dz * dz));
}

/* The row in the order of INPUT_NAMES, as tools/learned_retreat_train.py's
 * `moments` reads 02_seconds.sql's columns. */
inline Row Inputs(const Moment& moment, const UnitType& type, const Around& around, const Homes& homes)
{
	const double nan = std::numeric_limits<double>::quiet_NaN();
	const double maxHealth = type.health;
	const double home = Distance(moment.x, moment.z, homes.ownX, homes.ownZ);
	const double enemyHome = Distance(moment.x, moment.z, homes.enemyX, homes.enemyZ);
	const double withUnit = around.sideArmyMetal + type.metal;
	const double seenEnemy = around.seenEnemyArmyMetal + around.enemyDefenceMetal;
	const std::array<double, INPUTS> values = {
		static_cast<double>(moment.healthPercent),
		moment.healthBefore,
		maxHealth > 0. ? moment.damage1s / maxHealth : nan,
		maxHealth > 0. ? moment.damage5s / maxHealth : nan,
		type.metal,
		type.health,
		type.speed,
		type.range,
		static_cast<double>(moment.frame) / FRAMES_PER_MINUTE,
		static_cast<double>(moment.framesIntoEpisode),
		around.sideArmyMetal,
		around.ownArmyMetal,
		static_cast<double>(around.sideArmyUnits),
		around.seenEnemyArmyMetal,
		static_cast<double>(around.seenEnemyArmyUnits),
		around.enemyDefenceMetal,
		home,
		home + enemyHome > 0. ? home / (home + enemyHome) : nan,
		withUnit + seenEnemy > 0. ? withUnit / (withUnit + seenEnemy) : nan,
		static_cast<double>(type.classIndex),
		around.enemyInRangeMetal,
		around.enemyNearRangeMetal,
		around.outrangedEnemyMetal,
		// Recoil reports midPos while Spring.GetUnitPosition exports the base.
		// Match the bands in 02_seconds.sql to limit the effect of this offset.
		120. * std::floor(around.nearestEnemyClearance / 120.),
		around.hasCommander ? 350. * std::floor(around.ownCommanderDistance / 350.) : 9999.,
	};
	Row row{};
	for (std::size_t index = 0; index < INPUTS; ++index) {
		row[index] = static_cast<float>(values[index]);
	}
	return row;
}

/* Whether `names` are INPUT_NAMES in order: the trees read the rows this
 * library builds. */
inline bool SameInputs(const std::vector<std::string>& names)
{
	if (names.size() != INPUTS && names.size() != LEGACY_INPUTS) {
		return false;
	}
	for (std::size_t index = 0; index < names.size(); ++index) {
		if (names[index] != INPUT_NAMES[index]) {
			return false;
		}
	}
	return true;
}

}  // namespace reason8::retreat

#endif  // REASON8_RETREAT_INPUTS_H
