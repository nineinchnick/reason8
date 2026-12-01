/*
 * Reason8: what the scripts of the Reason8 AI share: splitting the tables that
 * reason8/bot/build.py generates, and the log.
 *
 * What the scripts report (the state, the reaction delays, the start position,
 * the first contact) goes to the library's event file (live_state.as); Log
 * writes a line for people to the engine log, with the prefix "Reason8 bot:".
 */

#include "../../define.as"
#include "../../unit.as"
#include "../../task.as"


namespace Reason8 {

// The parts of `text` between the separators.
array<string> Split(const string& in text, const string& in separator)
{
	array<string> parts;
	if (text.length() == 0)
		return parts;
	uint start = 0;
	while (true) {
		const int found = text.findFirst(separator, start);
		if (found < 0) {
			parts.insertLast(text.substr(start));
			return parts;
		}
		parts.insertLast(text.substr(start, uint(found) - start));
		start = uint(found) + separator.length();
	}
	return parts;
}

void Log(const string& in message)
{
	AiLog("Reason8 bot: team " + ai.teamId + ": " + message);
}

}  // namespace Reason8
