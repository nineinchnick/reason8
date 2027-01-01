/* Reason8 command governor: keeps every unit command a CircuitAI (BARb) build
 * sends within the action budget of ADR 0004, holding back what does not fit
 * and sending it later in order (Budget.h). GPL-2.0-or-later. */

#ifndef REASON8_GOVERNOR_H
#define REASON8_GOVERNOR_H

#include <functional>
#include <string_view>
#include <vector>

struct SSkirmishAICallback;

namespace reason8 {

struct Window;

/* Returns the callback the AI should use instead of `inner`: a copy whose
 * Engine_handleCommand goes through the governor. The AI option
 * `command_budget` sets the mode: "defer" (the default: hold commands over
 * the 30-40 band's budget and send them later), "count" (log only) or "off"
 * (every command passes at once). An unknown value plays as "defer" and writes
 * a notice. Also logs the engine the library was built for and the one it runs
 * in. */
const SSkirmishAICallback* InstallGovernor(int skirmishAIId, const SSkirmishAICallback* inner);

/* Sends the held commands that fit at `frame`. Called on every update event,
 * before the AI handles it. */
void UpdateGovernor(int skirmishAIId, int frame);

/* A one-second movement recovery belongs to the blocked build. Keep it
 * with the task, outside the queue of orders the player has already given.
 * Try again only until the original deadline or a change of command. */
struct BuildRecovery {
	int tag = 0;
	int deadline = -1;
	float x = 0.f;
	float y = 0.f;
	float z = 0.f;
	int expectedCommand = 0;
	// Finishing a waypoint resets Recoil's build retry count. Repeated
	// detours could otherwise keep the same blocked build alive forever.
	int sentTag = 0;

	bool Covers(int buildTag) const { return tag == buildTag || sentTag == buildTag; }
	void TrySend(int skirmishAIId, int unitId);
};

/* The player can have one constructor waiting to be given away. Give
 * sharing first use of the next action before sending held orders. */
void SetTransferRetry(int skirmishAIId, std::function<void(int)> retry);

/* Recoil sends a STOP inside a one-unit transfer. Check before reserving
 * the recipient. SendTransfer returns true only for an accepted request. Neither
 * goes while a player has sole control: the units are the player's. */
bool TransferFits(int skirmishAIId, int unitId, int frame);
bool SendTransfer(int skirmishAIId, int unitId, int recipient);

/* Gives the units to a player that sends its own commands with SendPlayerCommand and
 * SendPlayerPing, within `windows`, the caps of `band`, when the AI option
 * `command_budget` is "defer". From then on the governor keeps back every other command
 * of the AI to its units, its gifts and its map drawings, and holds nothing for later.
 * Call right after InstallGovernor. */
void GiveSoleControl(int skirmishAIId, std::string_view band, const std::vector<Window>& windows);

/* Whether the budget has room for one more gesture of the player at `frame`. */
bool PlayerHasRoom(int skirmishAIId, int frame);

/* Starts a gesture of the player: one action of the budget, whatever its commands are
 * and however soon it follows on the last (ADR 0004). False, and nothing charged,
 * without room for it. What the player then sends in this frame belongs to it. */
bool StartGesture(int skirmishAIId);

/* Sends one command of the gesture just started, with its topic's own struct, at once.
 * Upkeep needs no gesture. False when it was not sent, as it belongs to no gesture or
 * the unit is lost, or when the engine refused it: it is not tried again. */
bool SendPlayerCommand(int skirmishAIId, int topic, const void* data);

/* Marks a place on the map for the team as the gesture just started; false when it was
 * not sent, as for SendPlayerCommand. */
bool SendPlayerPing(int skirmishAIId, float* position);

/* Before the AI handles a unit event, withdraw unsent commands on loss or
 * id reuse, mark a newly finished unit's settings free for this frame and
 * send the ones kept for it. */
void GovernorUnitEvent(int skirmishAIId, int topic, const void* data);

/* Whether a unit command topic is an order that goes into the unit's queue, so
 * that a new one given without shift replaces the queue. The others set a
 * state (fire state, on/off, ...) and never replace anything. */
bool IsQueuedOrder(int topic);

/* Whether the governor holds a command to `unitId` of the AI, not sent yet. */
bool GovernorHolds(int skirmishAIId, int unitId);

/* Withdraws the orders held for `unitId` that a new order without shift
 * would replace, keeping its held settings: its new owner gives its own.
 * Returns how many were withdrawn. */
int GovernorWithdrawOrders(int skirmishAIId, int unitId);

/* Logs the last minute and the totals, and frees the governor's state. */
void ReleaseGovernor(int skirmishAIId);

/* What the commands to units have in common. The engine has a struct of its own for
 * each topic, and one must not be read as another's even where they begin alike. */
struct UnitCommand {
	int topic = 0;
	int unitId = -1;
	short options = 0;
};

/* Told of every unit command of an AI when it goes to the engine (held ones
 * when they are sent): the frame, the command, the topic's own struct for what
 * only that has, and whether it was given while the AI marked its commands. */
using CommandObserver = std::function<void(int frame, const UnitCommand& command, const void* data, bool marked)>;

/* Marks the commands the AI gives from now on, until called with false, so
 * that the observer can tell them from the others when they are sent. */
void MarkCommands(int skirmishAIId, bool on);

/* A marked order can fail after its caller has returned. When supplied,
 * this callback receives those rejections instead of the send observer. */
using CommandRejected = std::function<void(int frame, const UnitCommand& command)>;
void SetCommandObserver(int skirmishAIId, CommandObserver observer, CommandRejected rejected = {});

/* The engine's own callback of an AI, without the governor; nullptr before
 * InstallGovernor. */
const SSkirmishAICallback* EngineCallback(int skirmishAIId);

/* The file in the AI's folder that lets our library take BARb's AI option
 * `cheating`, which shows the AI every unit of the map. Only `reason8 bot build
 * --limits-only` installs it: BARbLimited keeps BARb's option. Reason8 sees only
 * what its team sees (ADR 0004), and so does any folder without the file or
 * with one that cannot be read. Both play under the same budget, but the
 * governor spares only Reason8 the commands of BARb's that buy nothing. Read
 * once, when the governor is installed. */
inline constexpr const char* CHEATING_MARKER = "reason8/honours_cheating";

/* Whether the AI plays with the engine's cheats when its option `cheating`
 * reads `requested`: only when requested and the AI's folder holds
 * CHEATING_MARKER. A request it does not take writes the notice
 * `cheating_ignored`. BARb sets its flag from this answer alone, where it
 * reads its options (Cheating.patch), before it enables the cheats. */
bool CheatingOn(int skirmishAIId, bool requested);

}  // namespace reason8

#endif  // REASON8_GOVERNOR_H
