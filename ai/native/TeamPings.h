/* Reason8 team pings: who would see the markers the bot puts on the map for its
 * team, from the start script (PingHost), since the engine sends an AI's marker
 * as its hosting player's. When and what the bot pings is learned
 * (GeneralPings.h). Nothing here needs the engine: GeneralController.cpp asks,
 * and test_team_pings.cpp tests it. GPL-2.0-or-later. */

#ifndef REASON8_TEAM_PINGS_H
#define REASON8_TEAM_PINGS_H

#include <algorithm>
#include <cctype>
#include <charconv>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace reason8 {

/* Who would see a bot's markers: the engine sends an AI's marker as its
 * hosting player's, seen by that player's allies, or by spectators only when
 * the host spectates. */
namespace PingHost {

enum Seen { ALLIES, SPECTATORS, ENEMIES, UNKNOWN };

/* The numbers the engine looks for in a script's names (MAX_TEAMS and MAX_PLAYERS of
 * its GlobalConstants.h); it reads as many AIs as players. */
constexpr int SCRIPT_TEAMS = 255;
constexpr int SCRIPT_PLAYERS = 251;

/* The sections of a start script, each with its keys, by the names of the sections
 * around it and its own: `[GAME] { [AI0] { Host=0; } }` has {"game", "ai0"}. */
using Path = std::vector<std::string>;
using ScriptSections = std::map<Path, std::map<std::string, std::string>>;

/* The first place from `at` on that is no whitespace and no comment. */
inline std::size_t AfterSpace(const std::string& script, std::size_t at)
{
	while (at < script.size()) {
		if (std::isspace(static_cast<unsigned char>(script[at]))) {
			++at;
		} else if (script.compare(at, 2, "//") == 0) {
			at = std::min(script.find_first_of("\r\n", at), script.size());
		} else if (const std::size_t end = script.find("*/", at + 2);
			script.compare(at, 2, "/*") == 0 && end != std::string::npos) {
			at = end + 2;
		} else {
			break;
		}
	}
	return at;
}

/* Reads a start script as the engine does (gamedata/parse_tdf.lua): names and keys in
 * lower case and otherwise as they stand, a space in them included; a value up to its
 * semicolon, whatever brackets and braces it holds; of two elements of a section with
 * one name, the later. Nothing of a script the engine refuses. */
inline ScriptSections Sections(const std::string& script)
{
	ScriptSections found;
	Path open;  // the sections around, innermost last
	const auto lower = [](std::string text) {
		std::ranges::transform(text, text.begin(), [](unsigned char c) { return std::tolower(c); });
		return text;
	};
	const auto drop = [&found](const Path& path) {
		auto section = found.lower_bound(path);
		while (section != found.end() && section->first.size() >= path.size()
			&& std::equal(path.begin(), path.end(), section->first.begin())) {
			section = found.erase(section);
		}
	};
	for (std::size_t at = AfterSpace(script, 0); at < script.size(); at = AfterSpace(script, at)) {
		if (script[at] == '}') {
			if (open.empty()) {
				return {};
			}
			open.pop_back();
			++at;
			continue;
		}
		if (script[at] == '[') {
			const std::size_t close = script.find(']', at);
			if (close == std::string::npos || close == at + 1) {
				return {};
			}
			const std::string name = lower(script.substr(at + 1, close - at - 1));
			at = AfterSpace(script, close + 1);
			if (at == script.size() || script[at] != '{') {
				return {};
			}
			++at;
			found[open].erase(name);
			open.push_back(name);
			drop(open);
			found[open];
			continue;
		}
		const std::size_t keyEnd = script.find_first_of("= \t\r\n\v\f", at);
		const std::size_t equals = script.find_first_not_of(" \t", keyEnd);
		if (keyEnd == at || equals == std::string::npos || script[equals] != '=') {
			return {};
		}
		const std::string key = lower(script.substr(at, keyEnd - at));
		std::size_t begin = script.find_first_not_of(" \t", equals + 1);
		if (begin == std::string::npos) {
			return {};
		}
		std::size_t end = script.find_first_of("\r\n;", begin);
		at = end;
		if (script[begin] == '"') {
			const std::size_t quote = script.find_first_of("\r\n\"", begin + 1);
			const std::size_t semicolon = quote == std::string::npos || script[quote] != '"'
				? std::string::npos : script.find_first_not_of(" \t", quote + 1);
			if (semicolon != std::string::npos && script[semicolon] == ';') {
				++begin;  // a quoted value may hold semicolons
				end = quote;
				at = semicolon;
			}
		}
		if (at == std::string::npos || script[at] != ';') {
			return {};
		}
		Path replaced = open;
		replaced.push_back(key);
		drop(replaced);
		found[open][key] = script.substr(begin, end - begin);
		at = std::min(script.find_first_not_of(';', at), script.size());
	}
	return open.empty() ? found : ScriptSections();
}

/* The numbers below `limit` that name a section of the game with `prefix` before them,
 * in order: the engine numbers teams by their place among them, closing gaps in the
 * script's numbering (CGameSetup::RemapTeams). */
inline std::vector<int> Numbered(const ScriptSections& sections, const std::string& prefix, int limit)
{
	std::vector<int> found;
	for (int number = 0; number < limit; ++number) {
		if (sections.contains({"game", prefix + std::to_string(number)})) {
			found.push_back(number);
		}
	}
	return found;
}

inline std::string_view TrimAsciiSpace(std::string_view text)
{
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
		text.remove_prefix(1);
	}
	while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
		text.remove_suffix(1);
	}
	return text;
}

/* Parses a non-negative base-10 integer after trimming ASCII whitespace,
 * permitting one optional leading '+' to match Recoil's integer parsing.
 * Rejects empty strings, negative values, double signs, overflow, and trailing
 * characters. */
inline bool ParseNonNegativeInt(std::string_view raw, int& value)
{
	std::string_view text = TrimAsciiSpace(raw);
	if (text.empty()) {
		return false;
	}
	if (text.front() == '+') {
		text.remove_prefix(1);
		if (text.empty()) {
			return false;
		}
	}
	if (text.front() == '-' || text.front() == '+') {
		return false;
	}
	int parsed = -1;
	const char* end = text.data() + text.size();
	const auto [next, error] = std::from_chars(text.data(), end, parsed);
	if (error != std::errc{} || next != end || parsed < 0) {
		return false;
	}
	value = parsed;
	return true;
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
	const std::vector<int> teams = Numbered(sections, "team", SCRIPT_TEAMS);
	const auto engineTeam = [&teams](std::string_view raw) {
		int scriptTeam = -1;
		if (!ParseNonNegativeInt(raw, scriptTeam)) {
			return -1;
		}
		const auto at = std::ranges::find(teams, scriptTeam);
		return at == teams.end() ? -1 : static_cast<int>(at - teams.begin());
	};
	for (const int number : Numbered(sections, "ai", SCRIPT_PLAYERS)) {
		const auto& keys = sections.at({"game", "ai" + std::to_string(number)});
		const auto teamKey = keys.find("team");
		const auto hostKey = keys.find("host");
		if (teamKey == keys.end() || engineTeam(teamKey->second) != team) {
			continue;
		}
		int hostPlayer = -1;
		if (hostKey == keys.end() || !ParseNonNegativeInt(hostKey->second, hostPlayer)
			|| hostPlayer >= SCRIPT_PLAYERS) {
			return UNKNOWN;
		}
		const auto player = sections.find({"game", "player" + std::to_string(hostPlayer)});
		if (player == sections.end()) {
			return UNKNOWN;
		}
		const auto spectator = player->second.find("spectator");
		if (spectator != player->second.end()) {
			int isSpectator = 0;
			if (!ParseNonNegativeInt(spectator->second, isSpectator)) {
				return UNKNOWN;
			}
			if (isSpectator != 0) {
				return SPECTATORS;
			}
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
