/* Reason8 unified player: what kind of unit a type is and what the player's camera
 * shows, as the player network's samples have them (ADR 0006). Knows nothing of the
 * engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_VIEW_H
#define REASON8_UNIFIED_VIEW_H

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8::unified {

/* A place on the map, in map units. */
struct Point {
	float x = 0.f;
	float z = 0.f;

	bool operator==(const Point&) const = default;
};

inline float Distance(Point from, Point to) { return std::hypot(from.x - to.x, from.z - to.z); }

/* What the engine says of a unit type. */
struct UnitType {
	int id = 0;
	std::string name;
	bool isStatic = false;  // stands where it was built
	float buildSpeed = 0.f;
	std::vector<int> buildOptions;
	float extractsMetal = 0.f;
};

/* The network's classes of unit types, numbered as in its samples. */
enum class Role { ARMY, BUILDER, RESURRECTOR, FACTORY, COMMANDER, AIRCRAFT, ARTILLERY, STRUCTURE };

struct UnitTraits {
	std::string name;
	int vocabularyId = 0;  // the network's id of the type
	Role role = Role::ARMY;
	int tier = 1;
	bool isStatic = false;
	bool isFactory = false;
	bool isTurret = false;  // a construction turret
	bool isExtractor = false;
	float extractsMetal = 0.f;
	bool isTierTwoFactory = false;
	bool alertsAsCommander = false;
	int ecoClass = 0;  // 0=other, 1=t1_mex, 2=t2_mex, 3=t1_en, 4=t2_en, 5=conv, 6=nano, 7=def

	/* Whether the player ever selects it: a building without orders of its own is
	 * only a target. */
	bool IsSelectable() const { return !isStatic || isFactory || isTurret; }
};

/* The traits of every unit type of the game, told from names and build options by the
 * rules the samples were made with. They only have to agree with the samples: a rule
 * that misjudges a type misjudges it the same way in both. */
class UnitBook {
public:
	UnitBook() = default;

	UnitBook(std::span<const UnitType> types, const std::unordered_map<std::string, int>& vocabulary)
	{
		std::unordered_set<int> tierTwo;
		std::unordered_set<int> tierThree;
		for (const UnitType& type : types) {
			const std::string name = LowerCase(type.name);
			if (ContainsAny(name, GANTRY_NAMES)) {
				tierThree.insert(type.buildOptions.begin(), type.buildOptions.end());
			} else if (ContainsAny(name, TIER_TWO_FACTORY_NAMES)) {
				tierTwo.insert(type.buildOptions.begin(), type.buildOptions.end());
			}
		}
		for (const UnitType& type : types) {
			const std::string name = LowerCase(type.name);
			UnitTraits unit;
			unit.name = type.name;
			const auto known = vocabulary.find(type.name);
			unit.vocabularyId = known == vocabulary.end() ? 0 : known->second;
			unit.isStatic = type.isStatic;
			unit.isFactory = type.isStatic && !type.buildOptions.empty() && type.buildSpeed > 0.f;
			unit.isTurret = type.isStatic && !unit.isFactory && type.buildSpeed > 0.f;
			unit.isExtractor = type.extractsMetal > 0.f;
			unit.extractsMetal = type.extractsMetal;
			unit.isTierTwoFactory = ContainsAny(name, TIER_TWO_FACTORY_NAMES);
			unit.alertsAsCommander = Contains(name, COMMANDER_NAME);
			unit.ecoClass = EcoClassOf(name, unit);
			unit.role = RoleOf(type, unit, name);
			unit.tier = tierThree.contains(type.id) || ContainsAny(name, GANTRY_NAMES) ? 3
				: tierTwo.contains(type.id)                                            ? 2
																					   : 1;
			if (unit.vocabularyId != 0) {
				typeIds[unit.vocabularyId] = type.id;
			}
			traits[type.id] = std::move(unit);
		}
	}

	const UnitTraits& Of(int type) const
	{
		static const UnitTraits unknown;
		const auto found = traits.find(type);
		return found == traits.end() ? unknown : found->second;
	}

	/* The game's unit type with an id of the network's; nullopt when the game has none. */
	std::optional<int> TypeOf(int vocabularyId) const
	{
		const auto found = typeIds.find(vocabularyId);
		return found == typeIds.end() ? std::nullopt : std::optional(found->second);
	}

private:
	static constexpr std::string_view COMMANDER_NAME = "com";
	// The size of each list is its own: an empty name at the end would match every type.
	static constexpr auto GANTRY_NAMES = std::to_array<std::string_view>({"shltx", "gant"});
	static constexpr auto TIER_TWO_FACTORY_NAMES
		= std::to_array<std::string_view>({"alab", "avp", "aap", "asy", "alabt2", "avpt2"});
	static constexpr auto TIER_TWO_MEX_NAMES = std::to_array<std::string_view>({"moho", "uwmme", "advmex", "t2mex"});
	static constexpr auto TIER_ONE_ENERGY_NAMES = std::to_array<std::string_view>({"win", "sol", "tide", "geo"});
	static constexpr auto TIER_TWO_ENERGY_NAMES = std::to_array<std::string_view>({"fus", "ageo"});
	static constexpr auto CONVERTER_NAMES = std::to_array<std::string_view>({"makr", "mmkr", "fmkr", "econv"});
	static constexpr auto UTILITY_STATIC_NAMES = std::to_array<std::string_view>(
		{"rad", "jamt", "eyes", "stor", "drag", "fort", "mine", "gate", "targ", "sd", "amd", "fmd", "silo", "juno"});
	static constexpr auto RESURRECTORS = std::to_array<std::string_view>(
		{"armrectr", "cornecro", "legrezbot", "armrecl", "correcl", "legnavyrezsub"});
	static constexpr auto AIRCRAFT_NAMES = std::to_array<std::string_view>({"fig", "hawk", "vamp", "brawler", "kam",
		"bomber", "gunship", "lich", "peep", "fink", "blade", "pheon", "atorp", "seap", "air"});
	static constexpr auto ARTILLERY_NAMES = std::to_array<std::string_view>({"arty", "ham", "thud", "mart", "trem",
		"merl", "dipl", "cat", "vanguard", "sniper", "starlight", "rocket", "milo", "banish", "rock", "storm"});

	static int EcoClassOf(std::string_view name, const UnitTraits& unit)
	{
		if (unit.isExtractor) {
			return ContainsAny(name, TIER_TWO_MEX_NAMES) ? 2 : 1;
		}
		if (unit.isTurret) {
			return 6;
		}
		if (!unit.isStatic || unit.isFactory) {
			return 0;
		}
		if (ContainsAny(name, TIER_TWO_ENERGY_NAMES)) {
			return 4;
		}
		if (ContainsAny(name, TIER_ONE_ENERGY_NAMES) && !Contains(name, "ageo")) {
			return 3;
		}
		if (ContainsAny(name, CONVERTER_NAMES)) {
			return 5;
		}
		return ContainsAny(name, UTILITY_STATIC_NAMES) ? 0 : 7;
	}

	static Role RoleOf(const UnitType& type, const UnitTraits& unit, std::string_view name)
	{
		const bool builds = type.buildSpeed > 0.f;
		if (unit.alertsAsCommander && !type.isStatic && builds) {
			return Role::COMMANDER;
		}
		if (std::ranges::find(RESURRECTORS, type.name) != RESURRECTORS.end()) {
			return Role::RESURRECTOR;
		}
		if (unit.isFactory) {
			return Role::FACTORY;
		}
		if (builds) {
			return Role::BUILDER;
		}
		if (type.isStatic) {
			return Role::STRUCTURE;
		}
		if (ContainsAny(name, AIRCRAFT_NAMES)) {
			return Role::AIRCRAFT;
		}
		return ContainsAny(name, ARTILLERY_NAMES) ? Role::ARTILLERY : Role::ARMY;
	}

	static bool Contains(std::string_view name, std::string_view part) { return name.find(part) != std::string_view::npos; }

	static bool ContainsAny(std::string_view name, std::span<const std::string_view> parts)
	{
		return std::ranges::any_of(parts, [name](std::string_view part) { return Contains(name, part); });
	}

	static std::string LowerCase(std::string name)
	{
		std::ranges::transform(name, name.begin(), [](unsigned char letter) { return std::tolower(letter); });
		return name;
	}

	std::unordered_map<int, UnitTraits> traits;  // by unit type
	std::unordered_map<int, int> typeIds;        // by the network's id
};

/* Where the player looks. The network moves `place` and `distance`; the rest is how
 * the samples' players mostly held the camera, and how a game starts. */
struct Camera {
	Point place;  // on the ground, in the middle of the screen
	float height = 0.f;
	std::array<float, 3> direction = {0.f, -0.87f, -0.50f};
	float distance = 3000.f;
	float fieldOfView = 45.f;  // degrees, from the top of the screen to its bottom
	float aspect = 16.f / 9.f;
	int mode = 2;

	/* Whether `place` is on the ground; in the engine's other camera modes it is the
	 * camera's own. */
	bool LooksAtPlace() const { return mode == 1 || mode == 2; }

	bool operator==(const Camera&) const = default;
};

/* A point's place on the screen, from the middle in halves of the screen's height,
 * and how far in front of the camera it is. */
struct OnScreen {
	double across = 0.0;
	double up = 0.0;
	double depth = 0.0;
};

/* What is no farther in front of the camera is not on the screen, as in the samples. */
constexpr double NEAREST_DEPTH = 1.0;

/* `screen_coords` of the samples. The ground is taken as flat there too. */
inline OnScreen Project(const Camera& camera, Point point)
{
	using Vector = std::array<double, 3>;
	const auto dot = [](const Vector& a, const Vector& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
	const auto cross = [](const Vector& a, const Vector& b) {
		return Vector{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
	};
	const auto normalized = [&dot](const Vector& vector) {
		const double length = std::sqrt(dot(vector, vector));
		return length > 1e-6 ? Vector{vector[0] / length, vector[1] / length, vector[2] / length} : vector;
	};
	const Vector forward = normalized({camera.direction[0], camera.direction[1], camera.direction[2]});
	const Vector right = normalized(cross(forward, {0.0, 1.0, 0.0}));
	const Vector up = cross(right, forward);
	const double back = camera.LooksAtPlace() ? camera.distance : 0.0;
	const Vector eye = {camera.place.x - forward[0] * back, camera.height - forward[1] * back,
		camera.place.z - forward[2] * back};
	const double ground = camera.LooksAtPlace() ? camera.height : 0.0;
	const Vector offset = {point.x - eye[0], ground - eye[1], point.z - eye[2]};
	const double degrees = std::clamp<double>(camera.fieldOfView, 10.0, 120.0);
	const double halfHeight = std::tan(degrees * std::numbers::pi / 180.0 / 2.0);
	const double depth = dot(offset, forward);
	if (depth <= NEAREST_DEPTH) {
		return {0.0, 0.0, depth};  // beside or behind the camera: on no screen
	}
	return {dot(offset, right) / depth / halfHeight, dot(offset, up) / depth / halfHeight, depth};
}

/* Whether the camera shows a point, with the samples' margin around the screen for
 * the ground's height. */
inline bool Shows(const Camera& camera, Point point)
{
	constexpr double margin = 1.15;
	const OnScreen seen = Project(camera, point);
	return seen.depth > NEAREST_DEPTH && std::abs(seen.up) <= margin && std::abs(seen.across) <= camera.aspect * margin;
}

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_VIEW_H
