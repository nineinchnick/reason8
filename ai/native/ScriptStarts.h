/* The teams' starts in the start script, under the engine's numbers.
 *
 * The script may leave gaps in its team and ally team numbers; the engine
 * closes them (CGameSetup::RemapTeams, RemapAllyteams) and does not check a
 * number an AI asks about. A script's own number may therefore name another
 * team, or none at all.
 *
 * GPL-2.0-or-later. */

#ifndef REASON8_SCRIPT_STARTS_H
#define REASON8_SCRIPT_STARTS_H

#include "GeneralInputs.h"
#include "TeamPings.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace reason8 {

namespace general {

/* The start of every team with a place in the script ([teamN] with StartPosX and
 * StartPosZ, as `reason8.bot.game` writes it), in the order of the engine's
 * numbers. `allyTeamOf` gives a team's ally team in the running game, or -1 for a
 * team the engine does not have, whose start is left out. */
template <typename AllyTeamOf>
std::vector<Start> ScriptStarts(const std::string& script, AllyTeamOf allyTeamOf)
{
	const auto sections = PingHost::Sections(script);
	std::vector<Start> starts;
	int engineTeam = -1;
	for (const int number : PingHost::Numbered(sections, "team", PingHost::SCRIPT_TEAMS)) {
		++engineTeam;  // a team without a place has a number too
		const auto& keys = sections.at({"game", "team" + std::to_string(number)});
		const auto x = keys.find("startposx");
		const auto z = keys.find("startposz");
		if (x == keys.end() || z == keys.end()) {
			continue;
		}
		const int allyTeam = allyTeamOf(engineTeam);
		if (allyTeam < 0) {
			continue;
		}
		starts.push_back({engineTeam, allyTeam, static_cast<float>(std::strtod(x->second.c_str(), nullptr)),
			static_cast<float>(std::strtod(z->second.c_str(), nullptr))});
	}
	return starts;
}

}  // namespace general

}  // namespace reason8

#endif  // REASON8_SCRIPT_STARTS_H
