/* Reason8 team pings: who would see the markers the bot puts on the map for its
 * team, from the start script (PingHost), since the engine sends an AI's marker
 * as its hosting player's. When and what the bot pings is learned
 * (GeneralPings.h). Nothing here needs the engine: GeneralController.cpp asks,
 * and test_team_pings.cpp tests it. GPL-2.0-or-later. */

#ifndef REASON8_TEAM_PINGS_H
#define REASON8_TEAM_PINGS_H

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace reason8 {

/* Who would see a bot's markers: the engine sends an AI's marker as its
 * hosting player's, seen by that player's allies, or by spectators only when
 * the host spectates. */
namespace PingHost {

enum Seen { ALLIES, SPECTATORS, ENEMIES, UNKNOWN };

/* The sections of a start script (`[name] { key=value; ... }`), each a map of
 * its keys, names and keys in lower case; nested sections are listed by their
 * own name. */
inline std::map<std::string, std::map<std::string, std::string>> Sections(const std::string& script)
{
	std::map<std::string, std::map<std::string, std::string>> found;
	std::vector<std::string> open;  // the sections around, innermost last
	std::string pending;           // a name waiting for its brace
	std::size_t at = 0;
	const auto lower = [](std::string text) {
		std::ranges::transform(text, text.begin(), [](unsigned char c) { return std::tolower(c); });
		return text;
	};
	const auto trim = [](const std::string& text) {
		const std::size_t begin = text.find_first_not_of(" \t\r\n");
		const std::size_t end = text.find_last_not_of(" \t\r\n");
		return begin == std::string::npos ? std::string() : text.substr(begin, end - begin + 1);
	};
	while (at < script.size()) {
		const char c = script[at];
		if (c == '[') {
			const std::size_t close = script.find(']', at);
			if (close == std::string::npos) {
				break;
			}
			pending = lower(trim(script.substr(at + 1, close - at - 1)));
			at = close + 1;
		} else if (c == '{') {
			open.push_back(pending);
			found[pending];
			pending.clear();
			++at;
		} else if (c == '}') {
			if (!open.empty()) {
				open.pop_back();
			}
			++at;
		} else if (c == ';' || std::isspace(static_cast<unsigned char>(c))) {
			++at;
		} else {
			// a value runs to the semicolon: names may hold brackets ("[TAG]name")
			const std::size_t end = script.find_first_of(";{}", at);
			const std::string statement = script.substr(at, end == std::string::npos ? std::string::npos : end - at);
			const std::size_t equals = statement.find('=');
			if (equals != std::string::npos && !open.empty()) {
				found[open.back()][lower(trim(statement.substr(0, equals)))] = trim(statement.substr(equals + 1));
			}
			at = end == std::string::npos ? script.size() : end;
		}
	}
	return found;
}

/* The numbers of the sections named `prefix` and a number, in order: the
 * engine numbers teams by their place among them, closing gaps in the script's
 * numbering (CGameSetup::RemapTeams). */
inline std::vector<int> Numbered(const std::map<std::string, std::map<std::string, std::string>>& sections, const std::string& prefix)
{
	std::vector<int> found;
	for (const auto& [name, keys] : sections) {
		if (name.size() > prefix.size() && name.starts_with(prefix)
			&& std::all_of(name.begin() + prefix.size(), name.end(), [](unsigned char c) { return std::isdigit(c); })) {
			found.push_back(std::atoi(name.c_str() + prefix.size()));
		}
	}
	std::ranges::sort(found);
	return found;
}

/* Who sees the markers of the AI of team `team` (the engine's number) in ally
 * team `allyTeam`, by the start script; `allyTeamOf` gives a team's ally team,
 * or -1 for a team the engine does not have. The host is named by the AI's
 * section (`[ai<n>]` with `team=<team>`, `host=<player>`); the script numbers
 * teams as it lists them, the engine without gaps. */
template <typename AllyTeamOf>
Seen Of(const std::string& script, int team, int allyTeam, AllyTeamOf allyTeamOf)
{
	const auto sections = Sections(script);
	const std::vector<int> teams = Numbered(sections, "team");
	const auto engineTeam = [&teams](const std::string& raw) {
		const auto at = std::ranges::find(teams, std::atoi(raw.c_str()));
		return at == teams.end() ? -1 : static_cast<int>(at - teams.begin());
	};
	for (const int number : Numbered(sections, "ai")) {
		const auto section = sections.find("ai" + std::to_string(number));
		if (section == sections.end()) {
			continue;  // named with leading zeros: not a script the engine writes
		}
		const auto& keys = section->second;
		const auto teamKey = keys.find("team");
		const auto hostKey = keys.find("host");
		if (teamKey == keys.end() || engineTeam(teamKey->second) != team) {
			continue;
		}
		if (hostKey == keys.end()) {
			return UNKNOWN;
		}
		const auto player = sections.find("player" + std::to_string(std::atoi(hostKey->second.c_str())));
		if (player == sections.end()) {
			return UNKNOWN;
		}
		const auto spectator = player->second.find("spectator");
		if (spectator != player->second.end() && std::atoi(spectator->second.c_str()) != 0) {
			return SPECTATORS;
		}
		const auto playerTeam = player->second.find("team");
		if (playerTeam == player->second.end()) {
			return UNKNOWN;
		}
		const int hostTeam = engineTeam(playerTeam->second);
		const int hostAllyTeam = hostTeam < 0 ? -1 : allyTeamOf(hostTeam);
		if (hostAllyTeam < 0) {
			return UNKNOWN;
		}
		return hostAllyTeam == allyTeam ? ALLIES : ENEMIES;
	}
	return UNKNOWN;
}

}  // namespace PingHost

}  // namespace reason8

#endif  // REASON8_TEAM_PINGS_H
