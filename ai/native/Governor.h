/* Reason8 command governor: keeps every unit command a CircuitAI (BARb) build
 * sends within the action budget of ADR 0004, holding back what does not fit
 * and sending it later in order (Budget.h). GPL-2.0-or-later. */

#ifndef REASON8_GOVERNOR_H
#define REASON8_GOVERNOR_H

#include <cstddef>
#include <functional>
#include <optional>
#include <span>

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
 * the recipient. SendTransfer returns true only for an accepted request. */
bool TransferFits(int skirmishAIId, int unitId, int frame);
bool SendTransfer(int skirmishAIId, int unitId, int recipient);

/* Before the AI handles a unit event, withdraw unsent commands on loss or
 * id reuse and mark a newly finished unit's settings free for this frame. */
void GovernorUnitEvent(int skirmishAIId, int topic, const void* data);

/* Whether a unit command topic is an order that goes into the unit's queue, so
 * that a new one given without shift replaces the queue. The others set a
 * state (fire state, on/off, ...) and never replace anything. */
bool IsQueuedOrder(int topic);

/* A unit of another team of the ally team is gone, as an allied player
 * passed on: held commands aimed at it are not sent (the engine tells its
 * destruction only to its own team's AIs). */
void GovernorTargetLost(int skirmishAIId, int unitId);

/* A command that goes into a unit's queue: the frame it went to the engine
 * and the engine's id of the command. */
struct SentCommand {
	int frame = 0;
	int commandId = 0;
	bool operator==(const SentCommand&) const = default;
};

/* How long the governor keeps a command it sent, for the idle stretches to
 * find it in the queue: the engine carries out an AI's command when the
 * server sends it back, which takes more frames the faster the game runs, 3
 * to more than 30 in a headless game early on. */
constexpr int SENT_COMMAND_FRAMES = 150;

/* How many of a unit's latest commands the governor keeps, a batch's worth. */
constexpr std::size_t SENT_COMMANDS_KEPT = 16;

/* The latest commands of the AI to `unitId` that go into its queue, oldest
 * first, sent to the engine and taken, held ones when they are sent: those of
 * the last SENT_COMMAND_FRAMES, at most SENT_COMMANDS_KEPT. None since the
 * unit's id was last created, destroyed or moved team. Valid until the next
 * command or unit event. */
std::span<const SentCommand> GovernorSentCommands(int skirmishAIId, int unitId);

/* Whether the governor holds a command to `unitId` of the AI, not sent yet. */
bool GovernorHolds(int skirmishAIId, int unitId);

/* Withdraws the orders held for `unitId` that a new order without shift
 * would replace, keeping its held settings: its new owner gives its own.
 * Returns how many were withdrawn. */
int GovernorWithdrawOrders(int skirmishAIId, int unitId);

/* Logs the last minute and the totals, and frees the governor's state. */
void ReleaseGovernor(int skirmishAIId);

/* Told of every unit command of an AI when it goes to the engine (held ones
 * when they are sent): the frame, the command's topic and its struct, and
 * whether it was given while the AI marked its commands. */
using CommandObserver = std::function<void(int frame, int topic, const void* data, bool marked)>;

/* Marks the commands the AI gives from now on, until called with false, so
 * that the observer can tell them from the others when they are sent. */
void MarkCommands(int skirmishAIId, bool on);

/* A marked order can fail after its caller has returned. When supplied,
 * this callback receives those rejections instead of the send observer. */
using CommandRejected = std::function<void(int frame, int topic, const void* data)>;
void SetCommandObserver(int skirmishAIId, CommandObserver observer, CommandRejected rejected = {});

/* The engine's own callback of an AI, without the governor; nullptr before
 * InstallGovernor. */
const SSkirmishAICallback* EngineCallback(int skirmishAIId);

/* The file in the AI's folder that lets our library take BARb's AI option
 * `cheating`, which shows the AI every unit of the map. Only `reason8 bot build
 * --limits-only` installs it: BARbLimited keeps BARb's option. Reason8 sees only
 * what its team sees (ADR 0004), and so does any folder without the file or
 * with one that cannot be read. */
inline constexpr const char* CHEATING_MARKER = "reason8/honours_cheating";

/* Whether the AI plays with the engine's cheats when its option `cheating`
 * reads `requested`: only when requested and the AI's folder holds
 * CHEATING_MARKER. A request it does not take writes the notice
 * `cheating_ignored`. BARb sets its flag from this answer alone, where it
 * reads its options (Cheating.patch), before it enables the cheats. */
bool CheatingOn(int skirmishAIId, bool requested);

}  // namespace reason8

#endif  // REASON8_GOVERNOR_H
