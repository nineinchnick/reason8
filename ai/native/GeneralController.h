/* Reason8 army general controller: in `army_control=general` mode the army's
 * general (docs/reference/in-game.md, in the AI's folder at
 * reason8/army_general/) decides how much of each class of the army each cell
 * of the map holds, and a matching places the units. GPL-2.0-or-later.
 *
 * At each moment the general's training decides at (GeneralInputs.h: every
 * 30 s, and at a teammate's ping, a threat opening, a big fight, an extractor
 * or builder lost, enemy army first seen in a cell, the army arriving in a
 * cell), from what the team knows (ArmyControl.h's units, the enemy in sight
 * and on radar, the team's news of TeamNews.h):
 *
 *   1. the general's share of each class's metal per cell 60 s later;
 *   2. the matching, a labelled stopgap standing in for the officer, the
 *      model that is to place the units from the general's maps: each class's
 *      units are shared out over the cells by the class's map (the largest
 *      remainders); a unit keeps the cell it has while the counts allow it,
 *      and the rest are matched to the places left with the least total travel
 *      (GeneralInputs.h's Assign); every unit not in its cell, and not on its
 *      way there with the order it was given, gets an attack-move (FIGHT) to
 *      the cell's centre, all in one gesture: one action of the budget
 *      through the governor (ArmyControl::Give). Only nine-class
 *      models place scouts.
 *
 * Only a general trained on whole games plays: one trained up to a minute has
 * not learned what the time after it means.
 *
 * The events (docs/reference/event-file.md): `general_models`, a
 * `general_decision` for each moment, `general_gesture_resolved` when the
 * governor sends or replaces an order it held, `general_minute`,
 * `general_times`, and with the AI option log_inputs the inputs
 * (`general_inputs`) that `reason8 bot check --state` compares with the ones
 * its training builds from the replay and the state export. With a worker bundle
 * and a builder policy the general also triggers builder-manager moves.
 * Without that policy, log_inputs records only the worker warnings.
 * Lines go to the engine log with the prefix "Reason8 army general: team <id>: ". */

#ifndef REASON8_GENERAL_CONTROLLER_H
#define REASON8_GENERAL_CONTROLLER_H

#include "ArmyControl.h"

#include <memory>

namespace circuit {
class CCircuitAI;
}

namespace reason8 {

/* `learned` sends a hit unit whose risk of dying, by the trees in the
 * general's folder, is at or above the cut back to a haven, out of the
 * matching until it is repaired; on by default. */
constexpr const char* GENERAL_RETREAT_OPTION = "general_retreat";
/* The learned retreat's cut: empty takes the manifest's. */
constexpr const char* GENERAL_RETREAT_CUT_OPTION = "general_retreat_cut";
/* `blocks` shifts the plan at random for minutes at a time, to collect games that compare
 * plans (GeneralExplore.h); off by default. */
constexpr const char* GENERAL_EXPLORE_OPTION = "general_explore";

/* The general of an AI in `general` mode; null, with a notice that says why, when it
 * cannot play this game: its files do not read, or it does not know the map or the
 * number of players on it. */
std::unique_ptr<ArmyController> MakeGeneralController(circuit::CCircuitAI* circuit);

}  // namespace reason8

#endif  // REASON8_GENERAL_CONTROLLER_H
