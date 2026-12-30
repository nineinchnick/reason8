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

#include <charconv>
#include <string>
#include <string_view>
#include <vector>

namespace reason8 {

namespace general {

/* Parses a signed base-10 integer coordinate after trimming ASCII whitespace.
 * Matches Recoil's TeamBase::SetValue (atoi) on valid signed decimal integers,
 * including one optional leading '+' or '-', while rejecting empty strings,
 * fractional or exponent forms, overflow, and trailing characters. */
inline bool ParseSignedInt(std::string_view raw, int& value)
{
	std::string_view text = PingHost::TrimAsciiSpace(raw);
	if (text.empty()) {
		return false;
	}
	if (text.front() == '+') {
		text.remove_prefix(1);
		if (text.empty() || text.front() == '-' || text.front() == '+') {
			return false;
		}
	}
	int parsed = 0;
	const char* end = text.data() + text.size();
	const auto [next, error] = std::from_chars(text.data(), end, parsed);
	if (error != std::errc{} || next != end) {
		return false;
	}
	value = parsed;
	return true;
}

/* The start of every team with a place in the script ([teamN] with StartPosX and
 * StartPosZ, as `reason8.bot.game` writes it), in the order of the engine's
 * numbers. `allyTeamOf` gives a team's ally team in the running game, or -1 for a
 * team the engine does not have, whose start is left out. If a playing team has
 * malformed or out-of-range integer coordinates, its start is skipped and the
 * first error is recorded in `*error` when supplied. */
template <typename AllyTeamOf>
std::vector<Start> ScriptStarts(const std::string& script, AllyTeamOf allyTeamOf, std::string* error = nullptr)
{
	if (error != nullptr) {
		error->clear();
	}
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
		int posX = 0;
		int posZ = 0;
		const bool validX = ParseSignedInt(x->second, posX);
		const bool validZ = ParseSignedInt(z->second, posZ);
		if (!validX || !validZ) {
			if (error != nullptr && error->empty()) {
				const char* field = !validX && !validZ ? "startposx and startposz"
					: !validX                          ? "startposx"
					                                   : "startposz";
				*error = "team" + std::to_string(number) + " has invalid " + field;
			}
			continue;
		}
		starts.push_back({engineTeam, allyTeam, static_cast<float>(posX), static_cast<float>(posZ)});
	}
	return starts;
}

}  // namespace general

}  // namespace reason8

#endif  // REASON8_SCRIPT_STARTS_H
