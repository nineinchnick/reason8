/* Reason8 army general controller: in `army_control=general` mode the army's
 * general (docs/reference/army-general-model.md, in the AI's folder at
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
 *   2. the tilt (the AI option `general_tilt`): `0` (the default), a fixed β,
 *      or `explore`, a β drawn uniformly from the levels (the AI option
 *      `general_tilt_levels`, by default 0 and 3) for each 3-minute block
 *      from 1:30 on, from a random stream seeded by the game's seed and the
 *      team; β times the scale (the manifest's `tilt_scale`, or the AI option
 *      `general_tilt_scale`) times each cell's way to the enemy is added to
 *      every class's cell scores before the shares are made again;
 *   3. the matching, a labelled stopgap standing in for the officer, the
 *      model that is to place the units from the general's maps: each class's
 *      units are shared out over the cells by the class's map (the largest
 *      remainders) and matched to those places with the least total travel
 *      (GeneralInputs.h's Assign); every unit not in its cell, and not on its
 *      way there with the order it was given, gets an attack-move (FIGHT) to
 *      the cell's centre, all in one gesture: one action of the budget
 *      through the governor (ArmyControl::Give). Scouts are left out.
 *
 * A second labelled stopgap, `clamp_game_time` (on unless turned off), reads
 * any time after 18:00, the last moment of the training, as 18:00.
 *
 * The events (docs/reference/event-file.md): `general_models`, a
 * `general_decision` for each moment, `general_gesture_resolved` when the
 * governor sends or replaces an order it held, `general_minute`,
 * `general_times`, and with the AI option log_inputs the inputs
 * (`general_inputs`) that `reason8 bot check --state` compares with the ones
 * its training builds from the replay and the state export. Lines go to the
 * engine log with the prefix "Reason8 army general: team <id>: ". */

#ifndef REASON8_GENERAL_CONTROLLER_H
#define REASON8_GENERAL_CONTROLLER_H

namespace circuit {
class CCircuitAI;
}

namespace reason8 {

constexpr const char* GENERAL_TILT_OPTION = "general_tilt";
constexpr const char* GENERAL_TILT_LEVELS_OPTION = "general_tilt_levels";
constexpr const char* GENERAL_TILT_SCALE_OPTION = "general_tilt_scale";
/* A diagnostic, not for play: `retreat` sends a unit whose health falls to
 * BARb's retreat threshold of its type back to a haven, out of the matching
 * until it is repaired. */
constexpr const char* GENERAL_DIAGNOSTIC_OPTION = "general_diagnostic";
/* `learned` sends a hit unit whose risk of dying, by the trees in the
 * general's folder, is at or above the cut back to a haven, out of the
 * matching until it is repaired; off by default. */
constexpr const char* GENERAL_RETREAT_OPTION = "general_retreat";
/* The learned retreat's cut: empty takes the manifest's. */
constexpr const char* GENERAL_RETREAT_CUT_OPTION = "general_retreat_cut";

/* Hands the army of an AI in `general` mode to the general; does nothing in
 * the other modes. */
void StartGeneralController(circuit::CCircuitAI* circuit);

}  // namespace reason8

#endif  // REASON8_GENERAL_CONTROLLER_H
