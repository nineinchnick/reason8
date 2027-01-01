/* Reason8 unified player: what the player knows and remembers, and the player
 * network's inputs made of it as its samples hold them (ADR 0006). A Board is what
 * the team sees at one frame; PlayerState keeps what outlasts the frame: alerts,
 * teammates' pings, the camera, the last selections and the last gestures. Knows
 * nothing of the engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_STATE_H
#define REASON8_UNIFIED_STATE_H

#include "UnifiedContract.h"
#include "UnifiedView.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8::unified {

struct MapInfo {
	float width = 0.f;
	float height = 0.f;
	int id = 0;  // its place in the network's list

	int Cell(Point point) const { return Line(point.z / height) * GRID + Line(point.x / width); }

	Point CellCentre(int cell) const
	{
		return {(cell % GRID + 0.5f) / GRID * width, (cell / GRID + 0.5f) / GRID * height};
	}

	Point Clamp(Point point) const { return {std::clamp(point.x, 0.f, width), std::clamp(point.z, 0.f, height)}; }

private:
	static int Line(float share) { return std::clamp(static_cast<int>(share * GRID), 0, GRID - 1); }
};

/* A team's resources as its player reads them at the top of the screen. */
struct Economy {
	struct Resource {
		float stored = 0.f;
		float storage = 0.f;
		float income = 0.f;
		float expense = 0.f;
		float excess = 0.f;
	};
	Resource metal;
	Resource energy;
	float wind = 0.f;
};

/* A unit the team has in sight, its own and its allies' among them. */
struct SeenUnit {
	int id = 0;
	int type = 0;
	int team = 0;
	Point place;
	float health = 1.f;  // of its full health
	float built = 1.f;   // of its construction
	int queueLen = 0;    // own unit's current command queue length
	bool isRepeating = false;
};

/* Half-span of the local 16x16 viewport grid around the camera center. */
inline float ViewportHalf(float distance) { return std::clamp(distance * 0.55f, 500.f, 4000.f); }

/* An enemy known from radar alone: neither its type nor its health is known. */
struct Blip {
	int id = 0;
	Point place;
};

/* A wreck, a rock or a tree. */
struct SeenFeature {
	int id = 0;
	Point place;
	float metal = 0.f;
	bool resurrectable = false;
};

/* What the team sees at one frame. */
struct Board {
	int frame = 0;
	Economy economy;
	std::vector<SeenUnit> own;
	std::vector<SeenUnit> allies;
	std::vector<SeenUnit> enemies;  // in sight
	std::vector<Blip> blips;
	std::vector<SeenFeature> features;
	std::vector<Point> vents;           // where geothermal plants can stand
	std::vector<Point> freeMetalSpots;  // unclaimed metal spots (no friendly or seen-enemy extractor)
	std::vector<Point> pendingExtractors;  // own queued/in-flight extractor build sites
	std::vector<Point> queuedBuilds;    // own queued/in-flight building blueprints (green ghosts on screen)
};

/* What the player did at one frame, for the memory of it. */
struct Gesture {
	int frame = 0;
	ActionKind action = ActionKind::OTHER_SPECIAL;
	bool shift = false;
	Camera camera;               // where the player looked as they gave it
	std::vector<int> selection;  // units; none for a map ping
	Point point;
	float logRadius = 0.f;  // of thousands of map units
};

enum class TargetKind { OWN, ALLY, ENEMY, BLIP, FEATURE, METAL_SPOT };

/* What one of the network's target slots holds. */
struct Target {
	TargetKind kind = TargetKind::OWN;
	int id = 0;
	int type = 0;  // 0 for a blip and for a feature
	Point place;
	bool resurrectable = false;
};

/* Whose slots the network's answers name: units of the player and targets. */
struct Slots {
	std::vector<int> units;
	std::vector<Target> targets;
};

class PlayerState {
public:
	PlayerState(MapInfo map, const UnitBook& book, float skillInput)
		: map(map), book(&book), skillInput(skillInput)
	{
		camera.place = {map.width / 2.f, map.height / 2.f};
	}

	const MapInfo& Map() const { return map; }
	const Camera& LastCamera() const { return camera; }
	int LastFrame() const { return lastFrame; }
	const std::unordered_set<int>& LastSelection() const { return lastSelection; }

	/* An enemy hurt a unit of the player. */
	void Hit(int frame, int unitId, int type, Point place)
	{
		lastHit[unitId] = frame;
		RaiseAlert(book->Of(type).alertsAsCommander ? AlertKind::COMMANDER : AlertKind::UNIT, frame, 0, place);
	}

	/* An enemy came in sight. Several in one place are one alert, as people see it. */
	void EnemySpotted(int frame, int type, Point place)
	{
		const int area = static_cast<int>(place.x / SPOTTED_AREA) * 1000 + static_cast<int>(place.z / SPOTTED_AREA);
		RaiseAlert(book->Of(type).tier >= 3 ? AlertKind::TIER_THREE_SPOTTED : AlertKind::SPOTTED, frame, area, place);
	}

	void TeammatePinged(int frame, Point place)
	{
		pings.push_back({frame, place});
		lastCall = std::max(lastCall, frame);
	}

	/* The frame of the last new alert or teammate's ping; under 0 before the first. */
	int LastCall() const { return lastCall; }

	/* The unit died, changed its owner or is a new one with the id of a dead one:
	 * nothing remembered of the id holds for it. */
	void Forget(int unitId)
	{
		lastSelection.erase(unitId);
		lastSelected.erase(unitId);
		lastHit.erase(unitId);
	}

	/* Fills what the network reads before it moves the camera: the state of the
	 * game, the minimap and the memory of the last gestures. */
	void FillOverview(const Board& board, Inputs& inputs)
	{
		InitCameraIfNeeded(board);
		DropOldNews(board.frame);
		std::ranges::fill(inputs.globals, 0.f);
		std::ranges::fill(inputs.minimap, 0.f);
		const Composition composition = FillMinimapUnits(board, inputs);
		FillMinimapNews(board.frame, inputs);
		FillGlobals(board, composition, inputs);
		std::ranges::copy(memory, inputs.memory.begin());
		ownTier = composition.ownTier;
		enemyTier = composition.enemyTier;
	}

	/* Fills the units the player may select, what they may point at, and the local
	 * 16x16 viewport occupancy grid, as seen from `view`. */
	Slots FillCloseUp(const Board& board, const Camera& view, Inputs& inputs) const
	{
		Slots slots;
		FillOwnUnits(board, view, inputs, slots);
		FillTargets(board, view, inputs, slots);
		FillViewportGrid(board, view, inputs);
		return slots;
	}

	/* Remembers a gesture given with `inputs`, whose overview was filled last. */
	void Remember(const Gesture& gesture, const Board& board, const Inputs& inputs)
	{
		const int pause = std::max(0, gesture.frame - lastFrame);
		const std::optional<int> firstType = FirstTypeByName(gesture.selection, board);
		std::ranges::copy(memory.begin() + MEMORY_FEATURES, memory.end(), memory.begin());
		std::ranges::copy(MemoryOf(gesture, board, inputs, pause, firstType), memory.end() - MEMORY_FEATURES);
		if (!gesture.selection.empty()) {
			lastSelection = {gesture.selection.begin(), gesture.selection.end()};
			lastSelectedType = firstType;
			for (int unitId : gesture.selection) {
				lastSelected[unitId] = gesture.frame;
			}
			if (lastSelection.size() >= 2 && firstType) {
				lastGrouped[*firstType] = gesture.frame;
			}
		}
		camera = gesture.camera;
		lastPause = pause;
		lastFrame = gesture.frame;
	}

private:
	// The samples' alerts: one of a kind in this many frames, and in an area this wide.
	static constexpr int ALERT_BUCKET = 150;
	static constexpr float SPOTTED_AREA = 1024.f;
	static constexpr int ALERT_MEMORY = 450;
	static constexpr int PING_MEMORY = 600;
	static constexpr int RECENT = 150;  // a hit, or an alert the player still answers
	static constexpr int GROUP_MEMORY = 1800;
	static constexpr float UNHURT = 0.99f;

	enum class AlertKind { UNIT, COMMANDER, SPOTTED, TIER_THREE_SPOTTED };

	struct Alert {
		AlertKind kind;
		int bucket;
		int area;
		int frame;  // of its first event
		Point total;
		int events = 0;

		Point Place() const { return {total.x / events, total.z / events}; }
	};

	struct Ping {
		int frame;
		Point place;
	};

	struct Composition {
		int ownTier = 1;
		int enemyTier = 1;
		int builders = 0;
		int resurrectors = 0;
		int army = 0;
		int aircraft = 0;
		int factories = 0;
		int idleBuilders = 0;
		int idleFactories = 0;
		int tierOneMexes = 0;
		int tierTwoMexes = 0;
		int tierOneEnergy = 0;
		int tierTwoEnergy = 0;
		int converters = 0;
		int nanos = 0;
		int defenses = 0;
		std::vector<Point> tierTwoFactories;
		std::optional<Point> commander;
	};

	template <typename Slot, std::size_t Features>
	struct Candidate {
		float priority = 0.f;
		Slot slot;
		int vocabularyId = 0;
		std::array<float, Features> features{};
	};

	void RaiseAlert(AlertKind kind, int frame, int area, Point place)
	{
		const int bucket = frame / ALERT_BUCKET;
		auto alert = std::ranges::find_if(alerts, [&](const Alert& known) {
			return known.kind == kind && known.bucket == bucket && known.area == area;
		});
		if (alert == alerts.end()) {
			alerts.push_back({.kind = kind, .bucket = bucket, .area = area, .frame = frame, .total = {}});
			alert = std::prev(alerts.end());
			lastCall = std::max(lastCall, frame);
		}
		alert->total.x += place.x;
		alert->total.z += place.z;
		++alert->events;
	}

	void DropOldNews(int frame)
	{
		std::erase_if(alerts, [frame](const Alert& alert) { return frame - alert.frame > ALERT_MEMORY; });
		std::erase_if(pings, [frame](const Ping& ping) { return frame - ping.frame > PING_MEMORY; });
		std::erase_if(lastHit, [frame](const auto& hit) { return frame - hit.second > RECENT; });
	}

	Composition FillMinimapUnits(const Board& board, Inputs& inputs) const
	{
		Composition composition;
		for (const SeenUnit& unit : board.own) {
			const UnitTraits& traits = book->Of(unit.type);
			Count(traits, unit, composition);
			++inputs.Minimap(map.Cell(unit.place), OwnChannel(traits));
		}
		for (const SeenUnit& unit : board.allies) {
			++inputs.Minimap(map.Cell(unit.place), ALLIES);
		}
		for (const SeenUnit& unit : board.enemies) {
			const UnitTraits& traits = book->Of(unit.type);
			composition.enemyTier = std::max(composition.enemyTier, traits.tier);
			++inputs.Minimap(map.Cell(unit.place), traits.isStatic ? ENEMY_BUILDINGS : ENEMY_UNITS);
		}
		for (const Blip& blip : board.blips) {
			++inputs.Minimap(map.Cell(blip.place), BLIPS);
		}
		for (const SeenFeature& feature : board.features) {
			inputs.Minimap(map.Cell(feature.place), FEATURE_METAL) += feature.metal;
		}
		for (const Point& spot : board.freeMetalSpots) {
			++inputs.Minimap(map.Cell(spot), FREE_METAL_SPOTS);
		}
		for (int cell = 0; cell < GRID * GRID; ++cell) {
			for (int channel = OWN_ARMY; channel <= FEATURE_METAL; ++channel) {
				inputs.Minimap(cell, channel) = std::log1p(inputs.Minimap(cell, channel));
			}
			inputs.Minimap(cell, FREE_METAL_SPOTS) = std::log1p(inputs.Minimap(cell, FREE_METAL_SPOTS));
		}
		return composition;
	}

	void FillMinimapNews(int frame, Inputs& inputs) const
	{
		inputs.Minimap(map.Cell(camera.place), LAST_CAMERA) = 1.f;
		const auto raise = [&inputs](int cell, int channel, float value) {
			float& now = inputs.Minimap(cell, channel);
			now = std::max(now, value);
		};
		for (const Alert& alert : alerts) {
			const float fresh = std::exp(-(frame - alert.frame) / 240.f);
			const int cell = map.Cell(alert.Place());
			switch (alert.kind) {
				case AlertKind::UNIT: raise(cell, UNIT_ALERTS, fresh); break;
				case AlertKind::COMMANDER: raise(cell, COMMANDER_ALERTS, fresh); break;
				case AlertKind::SPOTTED: raise(cell, SPOTTED_ALERTS, fresh); break;
				case AlertKind::TIER_THREE_SPOTTED: raise(cell, SPOTTED_ALERTS, 1.5f * fresh); break;
			}
		}
		for (const Ping& ping : pings) {
			raise(map.Cell(ping.place), PINGS, std::exp(-(frame - ping.frame) / 300.f));
		}
	}

	void FillGlobals(const Board& board, const Composition& composition, Inputs& inputs) const
	{
		const auto& [metal, energy, wind] = board.economy;
		const auto flag = [](bool holds) { return holds ? 1.f : 0.f; };
		const auto isRecent = [&board](const auto& news) { return board.frame - news.frame <= RECENT; };
		const bool isCalled = std::ranges::any_of(alerts, isRecent) || std::ranges::any_of(pings, isRecent);
		const bool commandsNearTierTwo = composition.commander
			&& std::ranges::any_of(composition.tierTwoFactories,
				[&](Point factory) { return Distance(*composition.commander, factory) <= 900.f; });
		const std::array<float, GLOBAL_FEATURES> values = {
			lastFrame / 54000.f,
			Log(metal.stored) / 10.f,
			metal.stored / std::max(1.f, metal.storage),
			Log(metal.income) / 6.f,
			Log(metal.expense) / 6.f,
			Log(metal.excess) / 6.f,
			Log(energy.stored) / 12.f,
			energy.stored / std::max(1.f, energy.storage),
			Log(energy.income) / 9.f,
			Log(energy.expense) / 9.f,
			Log(energy.excess) / 9.f,
			wind / 25.f,
			skillInput / 50.f,
			map.width / 16384.f,
			map.height / 16384.f,
			flag(map.id == 0),
			flag(map.id == 1),
			flag(map.id >= 2),
			camera.place.x / map.width,
			camera.place.z / map.height,
			Log(camera.distance) / 9.f,
			camera.fieldOfView / 90.f,
			camera.aspect / 2.f,
			flag(composition.ownTier >= 2),
			flag(composition.ownTier >= 3),
			flag(composition.enemyTier >= 2),
			flag(composition.enemyTier >= 3),
			Log(lastPause) / 7.f,
			flag(isCalled),
			Largest(inputs, UNIT_ALERTS),
			Largest(inputs, COMMANDER_ALERTS),
			Largest(inputs, PINGS),
			Log(composition.builders) / 4.f,
			Log(composition.resurrectors) / 4.f,
			Log(composition.army) / 5.f,
			Log(composition.aircraft) / 5.f,
			Log(composition.factories) / 3.f,
			flag(!composition.tierTwoFactories.empty()),
			flag(composition.commander.has_value()),
			flag(commandsNearTierTwo),
			Log(composition.idleBuilders) / 4.f,
			Log(composition.idleFactories) / 3.f,
			Log(composition.tierOneMexes) / 4.f,
			Log(composition.tierTwoMexes) / 3.f,
			Log(composition.tierOneEnergy) / 5.f,
			Log(composition.tierTwoEnergy) / 3.f,
			Log(composition.converters) / 4.f,
			Log(composition.nanos) / 4.f,
			Log(composition.defenses) / 4.f,
			Log(static_cast<float>(board.queuedBuilds.size())) / 4.f,
		};
		std::ranges::copy(values, inputs.globals.begin());
	}

	void FillOwnUnits(const Board& board, const Camera& view, Inputs& inputs, Slots& slots) const
	{
		std::vector<Candidate<int, OWN_FEATURES>> candidates;
		candidates.reserve(board.own.size());
		for (const SeenUnit& unit : board.own) {
			const UnitTraits& traits = book->Of(unit.type);
			if (!traits.IsSelectable()) {
				continue;
			}
			const bool isShown = Shows(view, unit.place);
			const bool wasLast = lastSelection.contains(unit.id);
			const auto hit = lastHit.find(unit.id);
			const bool isHit = hit != lastHit.end() && board.frame - hit->second <= RECENT;
			const auto grouped = lastGrouped.find(unit.type);
			const bool isGrouped = grouped != lastGrouped.end() && board.frame - grouped->second <= GROUP_MEMORY;
			const auto selected = lastSelected.find(unit.id);
			const float recency = selected == lastSelected.end() ? 0.f : std::exp(-(board.frame - selected->second) / 900.f);
			const bool isWorker = traits.role == Role::BUILDER || traits.role == Role::RESURRECTOR;
			const bool isFinished = Percent(unit.built) >= UNHURT;
			const bool isIdle = unit.queueLen == 0 && isFinished && !traits.isTurret;
			const bool isIdleEco = isIdle && (traits.isFactory || isWorker || traits.role == Role::COMMANDER);
			const auto flag = [](bool holds) { return holds ? 1.f : 0.f; };
			candidates.push_back({
				.priority = 4.5f * flag(wasLast) + 3.8f * flag(traits.isFactory) + 3.2f * flag(traits.role == Role::COMMANDER)
					+ 3.f * flag(isShown) + 2.f * flag(isHit) + 1.5f * flag(isGrouped) + 1.2f * flag(isWorker)
					+ 1.f * flag(isIdleEco) + recency - Distance(unit.place, view.place) / 6000.f,
				.slot = unit.id,
				.vocabularyId = traits.vocabularyId,
				.features = {
					unit.place.x / map.width,
					unit.place.z / map.height,
					(unit.place.x - view.place.x) / 2000.f,
					(unit.place.z - view.place.z) / 2000.f,
					flag(isShown),
					HealthInSamples(unit, traits),
					flag(isHit),
					flag(isFinished),
					flag(wasLast),
					flag(lastSelectedType == unit.type),
					recency,
					flag(isGrouped),
					flag(traits.role == Role::BUILDER),
					flag(traits.role == Role::RESURRECTOR),
					flag(traits.role == Role::FACTORY),
					flag(traits.role == Role::COMMANDER),
					flag(traits.role == Role::AIRCRAFT),
					flag(traits.role == Role::ARTILLERY),
					flag(traits.role == Role::ARMY),
					flag(isIdle),
					Log(static_cast<float>(unit.queueLen)) / 3.f,
					flag(traits.isFactory && unit.isRepeating),
					1.f,
				},
			});
		}
		slots.units = FillSlots(candidates, OWN_SLOTS, inputs.ownFeatures, inputs.ownDefs);
	}

	void FillTargets(const Board& board, const Camera& view, Inputs& inputs, Slots& slots) const
	{
		constexpr float hurtReach = 2600.f;  // how far from the camera's place the samples look for targets
		constexpr float unitReach = 2800.f;
		constexpr float healthyAllyReach = 2400.f;
		constexpr std::size_t mostHealthyAllies = 12;
		std::vector<Candidate<Target, TARGET_FEATURES>> candidates;
		const auto add = [&](const Target& target, float worth, float distance, int vocabularyId, float health,
							 bool isStatic, float metal) {
			const auto is = [&target](TargetKind kind) { return target.kind == kind ? 1.f : 0.f; };
			candidates.push_back({
				.priority = worth - distance / 3000.f,
				.slot = target,
				.vocabularyId = vocabularyId,
				.features = {
					target.place.x / map.width,
					target.place.z / map.height,
					(target.place.x - view.place.x) / 2000.f,
					(target.place.z - view.place.z) / 2000.f,
					health,
					is(TargetKind::OWN),
					is(TargetKind::ALLY),
					is(TargetKind::ENEMY),
					is(TargetKind::BLIP),
					isStatic ? 1.f : 0.f,
					is(TargetKind::FEATURE),
					target.resurrectable ? 1.f : 0.f,
					Log(metal) / 6.f,
					is(TargetKind::METAL_SPOT),
					1.f,
				},
			});
		};
		const auto addUnit = [&](TargetKind kind, const SeenUnit& unit, float worth) {
			const UnitTraits& traits = book->Of(unit.type);
			add({.kind = kind, .id = unit.id, .type = unit.type, .place = unit.place}, worth,
				Distance(unit.place, view.place), traits.vocabularyId, HealthInSamples(unit, traits), traits.isStatic, 0.f);
		};
		for (const SeenUnit& unit : board.own) {
			const UnitTraits& traits = book->Of(unit.type);
			const float distance = Distance(unit.place, view.place);
			if (distance >= unitReach) {
				continue;
			}
			const bool isHurt = HealthInSamples(unit, traits) < UNHURT;
			if (!isHurt && !traits.isStatic && !Shows(view, unit.place)) {
				continue;
			}
			const float worth = isHurt ? 3.f : (traits.isExtractor ? 2.6f : 1.6f);
			addUnit(TargetKind::OWN, unit, worth);
		}
		std::vector<std::pair<float, const SeenUnit*>> healthyAllies;
		for (const SeenUnit& unit : board.allies) {
			const UnitTraits& traits = book->Of(unit.type);
			const float distance = Distance(unit.place, view.place);
			if (HealthInSamples(unit, traits) < UNHURT) {
				if (distance < hurtReach) {
					addUnit(TargetKind::ALLY, unit, 2.2f);
				}
			} else if (!traits.isStatic && distance < healthyAllyReach && Shows(view, unit.place)) {
				healthyAllies.emplace_back(distance, &unit);
			}
		}
		if (healthyAllies.size() > mostHealthyAllies) {
			std::ranges::sort(healthyAllies, {}, [](const auto& pair) { return std::pair(pair.first, pair.second->id); });
			healthyAllies.resize(mostHealthyAllies);
		}
		for (const auto& [distance, unit] : healthyAllies) {
			(void)distance;
			addUnit(TargetKind::ALLY, *unit, 1.3f);
		}
		for (const SeenUnit& unit : board.enemies) {
			if (Distance(unit.place, view.place) < unitReach) {
				addUnit(TargetKind::ENEMY, unit, 3.2f);
			}
		}
		for (const Blip& blip : board.blips) {
			if (const float distance = Distance(blip.place, view.place); distance < unitReach) {
				add({.kind = TargetKind::BLIP, .id = blip.id, .place = blip.place}, 2.f, distance, 0, 0.f, false, 0.f);
			}
		}
		for (std::size_t spotIdx = 0; spotIdx < board.freeMetalSpots.size(); ++spotIdx) {
			const Point spot = board.freeMetalSpots[spotIdx];
			if (const float distance = Distance(spot, view.place); distance < unitReach && Shows(view, spot)) {
				add({.kind = TargetKind::METAL_SPOT, .id = static_cast<int>(spotIdx), .place = spot}, 3.4f, distance, 0,
					0.f, false, 0.f);
			}
		}
		for (const SeenFeature* feature : BestFeatures(board, view, hurtReach)) {
			add({.kind = TargetKind::FEATURE, .id = feature->id, .place = feature->place,
					.resurrectable = feature->resurrectable},
				2.5f + 0.2f * std::log1p(feature->metal), Distance(feature->place, view.place), 0, 0.f, false,
				feature->metal);
		}
		slots.targets = FillSlots(candidates, TARGET_SLOTS, inputs.targetFeatures, inputs.targetDefs);
	}

	/* Local 16x16 viewport occupancy grid (strictly gated by viewport visibility). */
	void FillViewportGrid(const Board& board, const Camera& view, Inputs& inputs) const
	{
		std::ranges::fill(inputs.vpGrid, 0.f);
		const float half = ViewportHalf(view.distance);
		const float span = 2.f * half;
		const float originX = view.place.x - half;
		const float originZ = view.place.z - half;
		const auto addPoint = [&](Point place, int channel) {
			if (!Shows(view, place)) {
				return;
			}
			const float u = (place.x - originX) / span;
			const float v = (place.z - originZ) / span;
			if (u < 0.f || u >= 1.f || v < 0.f || v >= 1.f) {
				return;
			}
			const int gx = static_cast<int>(u * VP_GRID);
			const int gz = static_cast<int>(v * VP_GRID);
			++inputs.VpGrid(gz * VP_GRID + gx, channel);
		};
		for (const SeenUnit& unit : board.own) {
			addPoint(unit.place, book->Of(unit.type).isStatic ? 0 : 2);
		}
		for (const Point& site : board.queuedBuilds) {
			addPoint(site, 0);
		}
		for (const SeenUnit& unit : board.allies) {
			if (book->Of(unit.type).isStatic) {
				addPoint(unit.place, 1);
			}
		}
		for (const SeenUnit& unit : board.enemies) {
			addPoint(unit.place, 3);
		}
		for (const Blip& blip : board.blips) {
			addPoint(blip.place, 3);
		}
		for (const Point& spot : board.freeMetalSpots) {
			addPoint(spot, 4);
		}
		for (const SeenFeature& feature : board.features) {
			addPoint(feature.place, 5);
		}
		for (float& value : inputs.vpGrid) {
			value = std::log1p(value);
		}
	}

	/* The features near the camera's place, the best by metal for the distance when
	 * there are many. */
	static std::vector<const SeenFeature*> BestFeatures(const Board& board, const Camera& view, float reach)
	{
		constexpr std::size_t most = 24;
		std::vector<const SeenFeature*> features;
		for (const SeenFeature& feature : board.features) {
			if (feature.metal > 5.f && Distance(feature.place, view.place) < reach) {
				features.push_back(&feature);
			}
		}
		if (features.size() > most) {
			std::ranges::sort(features, {}, [&view](const SeenFeature* feature) {
				return std::pair(-feature->metal / (Distance(feature->place, view.place) + 300.f), feature->id);
			});
			features.resize(most);
		}
		return features;
	}

	/* Puts the first candidates by priority into the network's slots, those of equal
	 * priority by their ids, as the engine's lists have no order to rely on, and
	 * returns what each slot holds. */
	template <typename Slot, std::size_t Features>
	static std::vector<Slot> FillSlots(std::vector<Candidate<Slot, Features>>& candidates, std::size_t most,
		std::vector<float>& features, std::vector<std::int64_t>& defs)
	{
		std::ranges::fill(features, 0.f);
		std::ranges::fill(defs, 0);
		std::ranges::sort(candidates, {}, [](const Candidate<Slot, Features>& candidate) {
			return std::tuple(-candidate.priority, KindIn(candidate.slot), IdIn(candidate.slot));
		});
		candidates.resize(std::min(candidates.size(), most));
		std::vector<Slot> slots;
		for (std::size_t index = 0; index < candidates.size(); ++index) {
			const auto& candidate = candidates[index];
			std::ranges::copy(candidate.features, features.begin() + index * Features);
			defs[index] = candidate.vocabularyId;
			slots.push_back(candidate.slot);
		}
		return slots;
	}

	static int IdIn(int unitId) { return unitId; }
	static int IdIn(const Target& target) { return target.id; }

	/* A feature can have a unit's id. */
	static int KindIn(int) { return 0; }
	static int KindIn(const Target& target) { return static_cast<int>(target.kind); }

	std::array<float, MEMORY_FEATURES> MemoryOf(const Gesture& gesture, const Board& board, const Inputs& inputs,
		int pause, std::optional<int> firstType) const
	{
		const auto flag = [](bool holds) { return holds ? 1.f : 0.f; };
		const bool isMove = gesture.action == ActionKind::MOVE || gesture.action == ActionKind::MOVE_FORMATION;
		const bool isRetreat = isMove && std::ranges::any_of(gesture.selection, [&](int unitId) {
			const auto hit = lastHit.find(unitId);
			return hit != lastHit.end() && board.frame - hit->second <= RECENT;
		});
		const bool hasPlace = HasPlace(gesture.action);
		const Purpose purpose = PurposeOf(gesture.action);
		const Role role = firstType ? book->Of(*firstType).role : Role::ARMY;
		return {
			Log(pause) / 7.f,
			static_cast<float>(gesture.action) / ACTION_KINDS,
			gesture.camera.place.x / map.width,
			gesture.camera.place.z / map.height,
			Log(gesture.camera.distance) / 9.f,
			hasPlace ? gesture.point.x / map.width : 0.5f,
			hasPlace ? gesture.point.z / map.height : 0.5f,
			flag(purpose == Purpose::ECONOMY),
			flag(purpose == Purpose::ARMY),
			flag(isRetreat),
			flag(gesture.shift),
			Log(gesture.selection.size()) / 5.f,
			ownTier / 3.f,
			enemyTier / 3.f,
			Log(board.economy.metal.income) / 6.f,
			Mean(inputs, ALLIES),
			Mean(inputs, ENEMY_UNITS) + Mean(inputs, BLIPS),
			static_cast<float>(role) / 7.f,
			flag(Distance(gesture.camera.place, camera.place) > 600.f),
			HasRadius(gesture.action) ? gesture.logRadius : 0.f,
			1.f,
		};
	}

	/* The type of a selection the samples describe it by: the first by name. */
	std::optional<int> FirstTypeByName(std::span<const int> selection, const Board& board) const
	{
		const std::unordered_set<int> selected(selection.begin(), selection.end());
		std::optional<int> first;
		for (const SeenUnit& unit : board.own) {
			if (selected.contains(unit.id) && (!first || book->Of(unit.type).name < book->Of(*first).name)) {
				first = unit.type;
			}
		}
		return first;
	}

	static void Count(const UnitTraits& traits, const SeenUnit& unit, Composition& composition)
	{
		composition.ownTier = std::max(composition.ownTier, traits.tier);
		switch (traits.ecoClass) {
			case 1: ++composition.tierOneMexes; break;
			case 2: ++composition.tierTwoMexes; break;
			case 3: ++composition.tierOneEnergy; break;
			case 4: ++composition.tierTwoEnergy; break;
			case 5: ++composition.converters; break;
			case 6: ++composition.nanos; break;
			case 7: ++composition.defenses; break;
			default: break;
		}
		const bool isIdle = unit.queueLen == 0 && Percent(unit.built) >= UNHURT && !traits.isTurret;
		if (traits.isFactory) {
			++composition.factories;
			if (isIdle) {
				++composition.idleFactories;
			}
			if (traits.isTierTwoFactory) {
				composition.tierTwoFactories.push_back(unit.place);
			}
			return;
		}
		if (isIdle && (traits.role == Role::BUILDER || traits.role == Role::RESURRECTOR || traits.role == Role::COMMANDER)) {
			++composition.idleBuilders;
		}
		switch (traits.role) {
			case Role::BUILDER: ++composition.builders; break;
			case Role::RESURRECTOR: ++composition.resurrectors; break;
			case Role::COMMANDER: composition.commander = unit.place; break;
			case Role::AIRCRAFT: ++composition.aircraft; break;
			case Role::ARMY:
			case Role::ARTILLERY: ++composition.army; break;
			case Role::FACTORY:
			case Role::STRUCTURE: break;
		}
	}

	/* The minimap's channels. */
	enum Channel {
		OWN_ARMY,
		OWN_BUILDINGS,
		OWN_WORKERS,
		OWN_AIRCRAFT,
		ALLIES,
		ENEMY_UNITS,
		ENEMY_BUILDINGS,
		BLIPS,
		FEATURE_METAL,
		LAST_CAMERA,
		UNIT_ALERTS,
		COMMANDER_ALERTS,
		SPOTTED_ALERTS,
		PINGS,
		FREE_METAL_SPOTS,
		CHANNELS,
	};
	static_assert(CHANNELS == MINIMAP_CHANNELS);

	/* Match BAR's Camera Startup widget: frame-0 camera opens on the team's commander
	 * (or mean starting unit) rather than map center. */
	void InitCameraIfNeeded(const Board& board)
	{
		if (cameraInitialized || board.own.empty()) {
			return;
		}
		cameraInitialized = true;
		const SeenUnit* commander = nullptr;
		float sumX = 0.f;
		float sumZ = 0.f;
		for (const SeenUnit& unit : board.own) {
			if (book->Of(unit.type).role == Role::COMMANDER && (commander == nullptr || unit.id < commander->id)) {
				commander = &unit;
			}
			sumX += unit.place.x;
			sumZ += unit.place.z;
		}
		camera.place = commander != nullptr
			? commander->place
			: Point{sumX / static_cast<float>(board.own.size()), sumZ / static_cast<float>(board.own.size())};
		camera.distance = 2200.f;
	}

	static Channel OwnChannel(const UnitTraits& traits)
	{
		if (traits.isStatic) {
			return OWN_BUILDINGS;
		}
		if (traits.role == Role::BUILDER || traits.role == Role::RESURRECTOR) {
			return OWN_WORKERS;
		}
		return traits.role == Role::AIRCRAFT ? OWN_AIRCRAFT : OWN_ARMY;
	}

	/* The state export wrote whole percents, rounded down. */
	static float Percent(float share) { return std::floor(100.f * std::max(0.f, share)) / 100.f; }

	/* The samples know a finished building's place but not its health: they have
	 * every one unhurt. */
	static float HealthInSamples(const SeenUnit& unit, const UnitTraits& traits)
	{
		return traits.isStatic && unit.built >= 1.f ? 1.f : Percent(unit.health);
	}

	static float Log(float value) { return std::log1p(std::max(0.f, value)); }

	static float Largest(const Inputs& inputs, int channel)
	{
		float largest = 0.f;
		for (int cell = 0; cell < GRID * GRID; ++cell) {
			largest = std::max(largest, inputs.Minimap(cell, channel));
		}
		return largest;
	}

	static float Mean(const Inputs& inputs, int channel)
	{
		float total = 0.f;
		for (int cell = 0; cell < GRID * GRID; ++cell) {
			total += inputs.Minimap(cell, channel);
		}
		return total / (GRID * GRID);
	}

	MapInfo map;
	const UnitBook* book;
	float skillInput;
	std::deque<Alert> alerts;
	std::deque<Ping> pings;
	int lastCall = -1;
	std::unordered_map<int, int> lastHit;  // unit -> frame
	Camera camera;                         // at the last gesture
	bool cameraInitialized = false;        // snapped to starting commander/base once units appear
	int lastFrame = 0;                     // of the last gesture
	int lastPause = 0;                     // before it
	std::unordered_set<int> lastSelection;
	std::optional<int> lastSelectedType;
	std::unordered_map<int, int> lastSelected;  // unit -> frame
	std::unordered_map<int, int> lastGrouped;   // unit type -> frame it was selected with others
	std::vector<float> memory = std::vector<float>(MEMORY_STEPS * MEMORY_FEATURES);  // oldest gesture first
	int ownTier = 1;    // at the overview filled last
	int enemyTier = 1;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_STATE_H
