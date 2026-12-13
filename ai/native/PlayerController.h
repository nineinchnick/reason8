/* Reason8 player army controller: in `army_control=player` mode, the four
 * player army models (docs/reference/army-control-models.md, in the AI's
 * folder at reason8/army_control/) command the whole army, as the players
 * they learned from would. GPL-2.0-or-later.
 *
 * Every interval of 6 frames, from what came before it (ControlInputs.h):
 *
 *   1. when: before the team's first MOVE the first MOVE model's chance that
 *      it comes now, afterwards the clock's four classes (nothing, another
 *      command, a MOVE of the same group, a MOVE of a new group), one drawn
 *      from its probabilities by a random stream seeded from the game's seed
 *      and the team, so that a start plays again the same way;
 *   2. which units: the selection trees (the replacement trees when the
 *      clock drew a MOVE of a new group), every unit whose chance reaches
 *      0.5, else the most likely one;
 *   3. where: the destination network's point for each unit;
 *   4. the command, MOVE to all the units in one frame, through the governor
 *      (one action of the budget, ArmyControl::Give).
 *
 * Two labelled stopgaps, each with an AI option that is on unless turned off
 * and logged each time it acts: `other_as_fight` sends the units an
 * attack-move (FIGHT) to the points when the clock draws its other-command
 * class (the models do not say which command), and `clamp_game_time` reads
 * any time after minute 20 as minute 20, the last one the models were
 * trained on. No other rule decides an order.
 *
 * The events (docs/reference/event-file.md): `control_models`, a
 * `control_decision` for each interval that acts, `control_army_minute`
 * with where the army's metal is, and with the AI option log_inputs the
 * inputs (`control_clock_inputs`, `control_move_inputs`) that `reason8 bot
 * check --state` compares with the ones it builds from the replay and the
 * state export. Lines go to the engine log with the prefix
 * "Reason8 army control: team <id>: ". */

#ifndef REASON8_PLAYER_CONTROLLER_H
#define REASON8_PLAYER_CONTROLLER_H

namespace circuit {
class CCircuitAI;
}

namespace reason8 {

constexpr const char* OTHER_AS_FIGHT_OPTION = "other_as_fight";
constexpr const char* CLAMP_GAME_TIME_OPTION = "clamp_game_time";

/* Hands the army of an AI in `player` mode to the player army models; does
 * nothing in the other modes. */
void StartPlayerController(circuit::CCircuitAI* circuit);

}  // namespace reason8

#endif  // REASON8_PLAYER_CONTROLLER_H
