/* Reason8 builders' work: what each builder of the team works on, as the state
 * export's work lines name it (reason8.headless.tables.WORK_TASKS), told from
 * its commands without the engine. GPL-2.0-or-later. */

#ifndef REASON8_WORK_TASK_H
#define REASON8_WORK_TASK_H

#include "Model.h"
#include "ModelInputs.h"
#include "NextOrder.h"
#include "OwnOrders.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string_view>
#include <unordered_set>

namespace reason8 {

enum class Work {
	NONE,
	BUILD,
	REPAIR,
	RECLAIM,
	RESURRECT,
	CAPTURE,
	RESTORE,
};

/* The engine's ids of the commands a builder's work is read from. */
constexpr int CMD_REPAIR_ID = 40;
constexpr int CMD_RECLAIM_ID = 90;
constexpr int CMD_RESTORE_ID = 110;
constexpr int CMD_RESURRECT_ID = 125;
constexpr int CMD_CAPTURE_ID = 130;

/* Whether a unit of `kind` (of Model.h) has a work task at all. The export
 * writes no work lines for factories, so the samples have none for them. */
inline bool HasWorkTask(float buildPower, std::string_view kind)
{
	return buildPower > 0.f && kind != FACTORY;
}

/* The command at the front of a builder's queue, with room for the longest
 * form of a repair or reclaim: the engine tells no more parameters than there
 * is room for, and the forms are told apart by their number. */
struct FrontCommand {
	int id = 0;
	int parameterCount = 0;
	std::array<float, 5> parameters{};
};

/* What a command names to work on. */
struct WorkTarget {
	enum class Kind {
		NONE,
		SITE,     // of a structure, at (x, z); `id` is its unit def
		UNIT,     // `id`
		FEATURE,  // `id`
		GROUND,   // to restore, `radius` around (x, z)
	};
	Kind kind = Kind::NONE;
	int id = -1;
	float x = 0.f;
	float z = 0.f;
	float radius = 0.f;
};

/* The ids of the running game: units have those below `units` and features, in
 * a command's parameter, those from it on. The unit types have 1 to
 * `unitDefinitions` (IsUnitDefId). */
struct GameIds {
	int units = 0;
	int unitDefinitions = 0;
};

/* The id a command's parameter holds, none for a number that is no id. */
inline std::optional<int> IdOf(float parameter)
{
	constexpr float PAST_THE_LARGEST_INT = 2147483648.f;
	if (!std::isfinite(parameter) || parameter < 0.f || parameter >= PAST_THE_LARGEST_INT) {
		return std::nullopt;
	}
	return static_cast<int>(parameter);
}

/* The target a repair, reclaim, resurrection or capture names. The player or a
 * guard gives its id alone. A fight or an area command that found work puts
 * the id in front with the area after it (x, y, z, radius). The area on its
 * own is still being searched: no target. Only a unit is repaired or captured
 * and only a feature is resurrected. */
inline WorkTarget NamedTarget(const FrontCommand& command, const GameIds& ids)
{
	if (command.parameterCount != 1 && command.parameterCount != 5) {
		return {};
	}
	const std::optional<int> id = IdOf(command.parameters[0]);
	if (!id.has_value()) {
		return {};
	}
	if (*id < ids.units) {
		return command.id == CMD_RESURRECT_ID ? WorkTarget{} : WorkTarget{.kind = WorkTarget::Kind::UNIT, .id = *id};
	}
	if (command.id == CMD_REPAIR_ID || command.id == CMD_CAPTURE_ID) {
		return {};
	}
	return {.kind = WorkTarget::Kind::FEATURE, .id = *id - ids.units};
}

/* What `command` works on. For a guard that is an approximation, nothing: the
 * engine (CBuilderCAI::ExecuteGuard) puts a repair in front of it to help
 * build or repair, which this reads, but it helps to reclaim, to resurrect
 * and to shape the ground with the guard itself in front. A builder that
 * helps so shows no work here, though the export names it. A build of a type
 * the game does not have works on nothing: the engine does not check the id it
 * is asked about. */
inline WorkTarget TargetOf(const FrontCommand& command, const GameIds& ids)
{
	const auto& parameters = command.parameters;
	if (command.id < 0) {
		// compared before it is negated: the smallest int has no opposite
		if (command.parameterCount < 3 || command.id < -ids.unitDefinitions) {
			return {};
		}
		return {.kind = WorkTarget::Kind::SITE, .id = -command.id, .x = parameters[0], .z = parameters[2]};
	}
	switch (command.id) {
		case CMD_REPAIR_ID:
		case CMD_RECLAIM_ID:
		case CMD_RESURRECT_ID:
		case CMD_CAPTURE_ID:
			return NamedTarget(command, ids);
		case CMD_RESTORE_ID:
			if (command.parameterCount < 4) {
				return {};
			}
			// the engine's own bounds (CBuilderCAI::ExecuteRestore)
			return {.kind = WorkTarget::Kind::GROUND, .x = parameters[0], .z = parameters[2],
				.radius = std::min(parameters[3], 200.f) * 0.7f};
	}
	return {};
}

/* Where a target is on the map, its radius, and whether it is a unit still
 * under construction. */
struct WorkPlace {
	float x = 0.f;
	float z = 0.f;
	float radius = 0.f;
	bool isBeingBuilt = false;
};

/* The work a command is for. */
inline Work WorkOf(int commandId)
{
	if (commandId < 0) {
		return Work::BUILD;
	}
	switch (commandId) {
		case CMD_REPAIR_ID: return Work::REPAIR;
		case CMD_RECLAIM_ID: return Work::RECLAIM;
		case CMD_RESURRECT_ID: return Work::RESURRECT;
		case CMD_CAPTURE_ID: return Work::CAPTURE;
		case CMD_RESTORE_ID: return Work::RESTORE;
	}
	return Work::NONE;
}

/* What `builder` works on, with `commandId` at the front of its queue for a
 * target at `place`, none when that is not known. The range the builder covers
 * is that to a target without a radius. On its way to the target it does not
 * work yet, and the export writes no line of it. A repair of a unit under
 * construction helps build it: that is how turrets and assisting builders
 * build, and the engine tells it as building. */
inline Work WorkUnderWay(int commandId, const std::optional<WorkPlace>& place, const BuildReach& builder)
{
	constexpr float NO_MARGIN = 0.f;
	if (!place.has_value()
		|| !WithinWorkReach(builder.x, builder.z, place->x, place->z, builder.range, place->radius, NO_MARGIN)) {
		return Work::NONE;
	}
	const Work work = WorkOf(commandId);
	return work == Work::REPAIR && place->isBeingBuilt ? Work::BUILD : work;
}

/* The policy's index of each work task, -1 for one it does not have. */
struct WorkTaskIds {
	int none = -1;
	int build = -1;
	int repair = -1;
	int reclaim = -1;
	int resurrect = -1;
	int capture = -1;
	int restore = -1;

	int Of(Work work) const
	{
		switch (work) {
			case Work::NONE: return none;
			case Work::BUILD: return build;
			case Work::REPAIR: return repair;
			case Work::RECLAIM: return reclaim;
			case Work::RESURRECT: return resurrect;
			case Work::CAPTURE: return capture;
			case Work::RESTORE: return restore;
		}
		return none;
	}
};

/* The builders seen working so far: the export writes no line for one that
 * has never worked, and `none` for one that stopped. */
class WorkedBuilders {
public:
	/* The task of a builder that works on `work` now: -1 when it never worked. */
	int TaskOf(int unitId, Work work, const WorkTaskIds& ids)
	{
		if (work != Work::NONE) {
			worked.insert(unitId);
		}
		return worked.contains(unitId) ? ids.Of(work) : -1;
	}

	void Forget(int unitId) { worked.erase(unitId); }

private:
	std::unordered_set<int> worked;
};

}  // namespace reason8

#endif  // REASON8_WORK_TASK_H
