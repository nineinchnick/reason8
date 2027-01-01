/* Reason8 unified player: one network plays the whole team as a person does: it looks
 * at a place, selects units and gives them a command, again and again (ADR 0006).
 * While it plays, BARb and the other models give no command. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_CONTROLLER_H
#define REASON8_UNIFIED_CONTROLLER_H

namespace reason8 {

/* The network's manifest in the AI's folder, beside the graph it names. */
inline constexpr const char* UNIFIED_PLAYER_MANIFEST = "reason8/unified_player.json";

/* Starts the unified player and gives it sole control of the units when the AI's folder
 * holds its manifest and the AI option `unified_player` is not "off". A manifest or a
 * network that cannot be played writes a notice, and the other models play. Call right
 * after InstallGovernor. */
void InstallUnifiedPlayer(int skirmishAIId);

bool UnifiedPlayerOn(int skirmishAIId);

/* An event of the engine for a player that is on, instead of BARb's own handling. */
void UnifiedPlayerEvent(int skirmishAIId, int topic, const void* data);

/* Writes the player's totals and frees it, before the governor's release. */
void ReleaseUnifiedPlayer(int skirmishAIId);

}  // namespace reason8

#endif  // REASON8_UNIFIED_CONTROLLER_H
