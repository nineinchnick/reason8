/* Reason8 builders' work: what each builder of the team works on, as the state
 * export's work lines name it (reason8.headless.tables.WORK_TASKS), told from
 * its commands without the engine. GPL-2.0-or-later. */

#ifndef REASON8_WORK_TASK_H
#define REASON8_WORK_TASK_H

#include "Model.h"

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
constexpr int CMD_GUARD_ID = 25;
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

/* What a builder with `commandId` at the front of its queue works on. */
inline Work WorkOf(int commandId)
{
	if (commandId < 0) {
		return Work::BUILD;
	}
	switch (commandId) {
		case CMD_GUARD_ID: return Work::BUILD;  // helping what it guards build
		case CMD_REPAIR_ID: return Work::REPAIR;
		case CMD_RECLAIM_ID: return Work::RECLAIM;
		case CMD_RESURRECT_ID: return Work::RESURRECT;
		case CMD_CAPTURE_ID: return Work::CAPTURE;
		case CMD_RESTORE_ID: return Work::RESTORE;
	}
	return Work::NONE;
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
