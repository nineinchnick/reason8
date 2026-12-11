/* Reason8 command governor: keeps every unit command a CircuitAI (BARb) build
 * sends within the action budget of ADR 0004, holding back what does not fit
 * and sending it later in order (Budget.h). GPL-2.0-or-later. */

#ifndef REASON8_GOVERNOR_H
#define REASON8_GOVERNOR_H

#include <functional>

struct SSkirmishAICallback;

namespace reason8 {

/* Returns the callback the AI should use instead of `inner`: a copy whose
 * Engine_handleCommand goes through the governor. The AI option
 * `command_budget` sets the mode: "defer" (the default: hold commands over
 * the 30-40 band's budget and send them later), "count" (log only) or "off"
 * (every command passes at once). Also logs the engine the library was built
 * for and the one it runs in. */
const SSkirmishAICallback* InstallGovernor(int skirmishAIId, const SSkirmishAICallback* inner);

/* Sends the held commands that fit at `frame`. Called on every update event,
 * before the AI handles it. */
void UpdateGovernor(int skirmishAIId, int frame);

/* A unit of the AI was finished: its commands in this frame take no action,
 * as in BAR's APM gadget. Called on the unit-finished event, before the AI
 * handles it. */
void GovernorUnitFinished(int skirmishAIId, int unitId);

/* Whether the governor holds a command to `unitId` of the AI, not sent yet. */
bool GovernorHolds(int skirmishAIId, int unitId);

/* Sends STOP through the governor only if it can go immediately. A deferred
 * STOP could arrive after its queue had already finished or been replaced. */
bool TryStopNow(int skirmishAIId, int unitId);

/* Logs the last minute and the totals, and frees the governor's state. */
void ReleaseGovernor(int skirmishAIId);

/* Told of every unit command of an AI when it goes to the engine (held ones
 * when they are sent): the frame, the command's topic and its struct. */
using CommandObserver = std::function<void(int frame, int topic, const void* data)>;

/* Sets the observer of an AI's commands, in every mode of the governor. */
void SetCommandObserver(int skirmishAIId, CommandObserver observer);

/* The engine's own callback of an AI, without the governor; nullptr before
 * InstallGovernor. */
const SSkirmishAICallback* EngineCallback(int skirmishAIId);

}  // namespace reason8

#endif  // REASON8_GOVERNOR_H
