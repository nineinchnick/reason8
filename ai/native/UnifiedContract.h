/* Reason8 unified player: the shapes and names the player network and the library
 * share (ADR 0006), version 1. The training packs its samples and the export writes
 * its manifest in the same order; UnifiedModel.h refuses a manifest that differs.
 * Knows nothing of the engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_CONTRACT_H
#define REASON8_UNIFIED_CONTRACT_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace reason8::unified {

constexpr int SCHEMA_VERSION = 4;

constexpr int GLOBAL_FEATURES = 50;
constexpr int GRID = 12;  // cells of the minimap and of the camera's places, each way
constexpr int MINIMAP_CHANNELS = 15;
constexpr int VP_GRID = 16;  // local viewport spatial grid, each way
constexpr int VP_CHANNELS = 6;
constexpr int VP_CELLS = VP_GRID * VP_GRID + 1;  // 0..255 in viewport, 256 outside
constexpr int VP_OFF_VALUES = VP_GRID * VP_GRID * 2;  // per-cell (ox, oz) sub-cell offsets
constexpr int MEMORY_STEPS = 16;
constexpr int MEMORY_FEATURES = 21;
constexpr int OWN_SLOTS = 64;
constexpr int OWN_FEATURES = 23;
constexpr int TARGET_SLOTS = 64;
constexpr int TARGET_FEATURES = 15;

/* The commands of one gesture, in the order of the network's answers. */
enum class ActionKind {
	MOVE,
	MOVE_FORMATION,
	FIGHT,
	FIGHT_FORMATION,
	PATROL,
	ATTACK_TARGET,
	ATTACK_GROUND,
	AREA_ATTACK,
	BUILD_STRUCTURE,
	BUILD_DRAG,
	PRODUCE_UNIT,
	FACTORY_REPEAT,
	AREA_REPAIR,
	AREA_RECLAIM,
	AREA_RESURRECT,
	AREA_RECLAIM_TYPE,
	AREA_GUARD,
	REPAIR_TARGET,
	RECLAIM_TARGET,
	RECLAIM_OWN_BUILDING,
	RESURRECT_TARGET,
	GUARD_TARGET,
	STOP,
	WAIT,
	SELF_DESTRUCT,
	SHARE_UNITS,
	PING,
	OTHER_SPECIAL,
};

constexpr std::array<std::string_view, 28> ACTION_NAMES = {
	"MOVE",
	"MOVE_FORMATION",
	"FIGHT",
	"FIGHT_FORMATION",
	"PATROL",
	"ATTACK_TARGET",
	"ATTACK_GROUND",
	"AREA_ATTACK",
	"BUILD_STRUCTURE",
	"BUILD_DRAG",
	"PRODUCE_UNIT",
	"FACTORY_REPEAT",
	"AREA_REPAIR",
	"AREA_RECLAIM",
	"AREA_RESURRECT",
	"AREA_RECLAIM_TYPE",
	"AREA_GUARD",
	"REPAIR_TARGET",
	"RECLAIM_TARGET",
	"RECLAIM_OWN_BUILDING",
	"RESURRECT_TARGET",
	"GUARD_TARGET",
	"STOP",
	"WAIT",
	"SELF_DESTRUCT",
	"SHARE_UNITS",
	"PING",
	"OTHER_SPECIAL",
};
constexpr int ACTION_KINDS = static_cast<int>(ACTION_NAMES.size());
static_assert(static_cast<int>(ActionKind::OTHER_SPECIAL) + 1 == ACTION_KINDS);

constexpr std::string_view NameOf(ActionKind action) { return ACTION_NAMES[static_cast<std::size_t>(action)]; }

/* What the network's memory of a gesture says it was for. */
enum class Purpose { ECONOMY, ARMY, OTHER };

constexpr Purpose PurposeOf(ActionKind action)
{
	switch (action) {
		case ActionKind::BUILD_STRUCTURE:
		case ActionKind::BUILD_DRAG:
		case ActionKind::PRODUCE_UNIT:
		case ActionKind::FACTORY_REPEAT:
		case ActionKind::AREA_REPAIR:
		case ActionKind::AREA_RECLAIM:
		case ActionKind::AREA_RESURRECT:
		case ActionKind::AREA_RECLAIM_TYPE:
		case ActionKind::REPAIR_TARGET:
		case ActionKind::RECLAIM_TARGET:
		case ActionKind::RECLAIM_OWN_BUILDING:
		case ActionKind::RESURRECT_TARGET:
		case ActionKind::SELF_DESTRUCT:
			return Purpose::ECONOMY;
		case ActionKind::MOVE:
		case ActionKind::MOVE_FORMATION:
		case ActionKind::FIGHT:
		case ActionKind::FIGHT_FORMATION:
		case ActionKind::PATROL:
		case ActionKind::ATTACK_TARGET:
		case ActionKind::ATTACK_GROUND:
		case ActionKind::AREA_ATTACK:
			return Purpose::ARMY;
		case ActionKind::AREA_GUARD:
		case ActionKind::GUARD_TARGET:
		case ActionKind::STOP:
		case ActionKind::WAIT:
		case ActionKind::SHARE_UNITS:
		case ActionKind::PING:
		case ActionKind::OTHER_SPECIAL:
			break;
	}
	return Purpose::OTHER;
}

/* Whether the samples give a command its place on the ground. AREA_RECLAIM_TYPE is not
 * among them: its circle is not in the samples, though the network answers one. */
constexpr bool HasPlace(ActionKind action)
{
	switch (action) {
		case ActionKind::MOVE:
		case ActionKind::MOVE_FORMATION:
		case ActionKind::FIGHT:
		case ActionKind::FIGHT_FORMATION:
		case ActionKind::PATROL:
		case ActionKind::ATTACK_GROUND:
		case ActionKind::AREA_ATTACK:
		case ActionKind::BUILD_STRUCTURE:
		case ActionKind::BUILD_DRAG:
		case ActionKind::AREA_REPAIR:
		case ActionKind::AREA_RECLAIM:
		case ActionKind::AREA_RESURRECT:
		case ActionKind::AREA_GUARD:
		case ActionKind::PING:
			return true;
		case ActionKind::ATTACK_TARGET:
		case ActionKind::PRODUCE_UNIT:
		case ActionKind::FACTORY_REPEAT:
		case ActionKind::AREA_RECLAIM_TYPE:
		case ActionKind::REPAIR_TARGET:
		case ActionKind::RECLAIM_TARGET:
		case ActionKind::RECLAIM_OWN_BUILDING:
		case ActionKind::RESURRECT_TARGET:
		case ActionKind::GUARD_TARGET:
		case ActionKind::STOP:
		case ActionKind::WAIT:
		case ActionKind::SELF_DESTRUCT:
		case ActionKind::SHARE_UNITS:
		case ActionKind::OTHER_SPECIAL:
			break;
	}
	return false;
}

/* Whether the samples give a command the radius of a circle around its place. */
constexpr bool HasRadius(ActionKind action)
{
	return action == ActionKind::AREA_ATTACK || action == ActionKind::AREA_REPAIR || action == ActionKind::AREA_RECLAIM
		|| action == ActionKind::AREA_RESURRECT || action == ActionKind::AREA_GUARD;
}

/* The network's inputs, each flattened row by row, for a batch of one. */
struct Inputs {
	std::vector<float> globals = std::vector<float>(GLOBAL_FEATURES);
	std::vector<float> minimap = std::vector<float>(GRID * GRID * MINIMAP_CHANNELS);
	std::vector<float> vpGrid = std::vector<float>(VP_GRID * VP_GRID * VP_CHANNELS);
	std::vector<float> memory = std::vector<float>(MEMORY_STEPS * MEMORY_FEATURES);
	std::vector<float> ownFeatures = std::vector<float>(OWN_SLOTS * OWN_FEATURES);
	std::vector<std::int64_t> ownDefs = std::vector<std::int64_t>(OWN_SLOTS);
	std::vector<float> targetFeatures = std::vector<float>(TARGET_SLOTS * TARGET_FEATURES);
	std::vector<std::int64_t> targetDefs = std::vector<std::int64_t>(TARGET_SLOTS);
	std::int64_t chosenSeed = -1;  // -1: argmax seed, 0..OWN_SLOTS-1: condition sel_logits on this seed slot
	std::vector<float> chosenSelection = std::vector<float>(OWN_SLOTS, -1.f);  // [0] < 0: use model's selection
	std::int64_t chosenAction = -1;  // -1: argmax action, 0..ACTION_KINDS-1: condition heads on this action
	std::int64_t chosenBuilt = -1;   // -1: argmax built, 0..defs-1: condition shift/place/target on this unit/building

	float& Minimap(int cell, int channel) { return minimap[cell * MINIMAP_CHANNELS + channel]; }
	float Minimap(int cell, int channel) const { return minimap[cell * MINIMAP_CHANNELS + channel]; }
	float& VpGrid(int cell, int channel) { return vpGrid[cell * VP_CHANNELS + channel]; }
	float VpGrid(int cell, int channel) const { return vpGrid[cell * VP_CHANNELS + channel]; }
};

/* The network's answers, as raw scores but for the two points (shares of the map's
 * sides) and the logarithm of the radius in thousands of map units. */
struct Outputs {
	std::vector<float> delay;
	std::vector<float> cameraJump;
	std::vector<float> cameraCell;
	std::vector<float> cameraDistance;
	std::vector<float> keepSelection;
	std::vector<float> seed;
	std::vector<float> selection;
	std::vector<float> action;
	std::vector<float> shift;
	std::vector<float> built;
	std::vector<float> targetBuilding;
	std::vector<float> point;
	std::vector<float> secondPoint;
	std::vector<float> logRadius;
	std::vector<float> target;
	std::vector<float> pointGrid;
	std::vector<float> pointOffset;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_CONTRACT_H
