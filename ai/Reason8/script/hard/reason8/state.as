/*
 * Reason8 state log: with our BARb library, what the team's game looks like
 * now (live_state.as), logged every 30 s of game time while units go idle, for
 * `reason8 bot check` to compare with the state export.
 */

#include "common.as"
#include "live_state.as"


namespace Reason8 {

const int STATE_LOG_FRAMES = 30 * SECOND;
int nextStateFrame = 0;  // the next periodic state line, at or after this frame

// What the team's game looks like now, read from the engine by our library.
void LogState()
{
	if (!LIVE_STATE)
		return;
	Log("state at frame " + ai.frame + ": wind " + CurrentWind()
		+ ", metal " + Resource("metal", "current") + " of " + Resource("metal", "storage")
		+ " +" + Resource("metal", "income") + " -" + Resource("metal", "expense")
		+ ", energy " + Resource("energy", "current") + " of " + Resource("energy", "storage")
		+ " +" + Resource("energy", "income") + " -" + Resource("energy", "expense")
		+ ", standing " + Standing());
	LogStateEvent();
}

void LogStateEvery30Seconds()
{
	if (ai.frame < nextStateFrame)
		return;
	LogState();
	nextStateFrame = ai.frame - ai.frame % STATE_LOG_FRAMES + STATE_LOG_FRAMES;
}

}  // namespace Reason8
