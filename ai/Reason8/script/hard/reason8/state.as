/*
 * Reason8 state: with our BARb library, what the team's game looks like now
 * (live_state.as), written to the event file every 30 s of game time while
 * units go idle, for `reason8 bot check` to compare with the state export.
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
