/* Reason8 team pings: the bot tells its team about big fights with a marker on
 * the map, as players do, not with chat. GPL-2.0-or-later.
 *
 *   - Fight, FightLedger: the bot's fights, a threat's events (ArmyState.h)
 *     at one place and in one stretch of time, and what the team knows of
 *     each: the most enemy army it saw there and its own army then, the value
 *     it lost there and how many structures, and the value of the enemy it saw
 *     destroyed there.
 *   - PingRule: when a fight is worth a ping: "Need help" while a fight that
 *     is big or on course to be goes badly, "Held here" or "Lost here" when a
 *     big fight is over.
 *   - TeamBoard: what the bots of one ally team have pinged, shared by the bots
 *     of a process, so that they do not ping the same fight and the team keeps
 *     to a rate a player's team keeps.
 *   - PingHost: who would see the markers, from the start script: the engine
 *     sends an AI's marker as its hosting player's.
 *
 * The thresholds come from players' replays and the army table
 * (docs/research/team-pings.md). Nothing here needs the engine: ArmyAnswers.cpp
 * reads the game, and test_team_pings.cpp tests the rest. */

#ifndef REASON8_TEAM_PINGS_H
#define REASON8_TEAM_PINGS_H

#include "ArmyState.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace reason8 {

namespace pings {

constexpr int SECOND = army::SECOND;
constexpr int MINUTE = 60 * SECOND;

/* The kinds of ping, their labels on the map and their names in the log. */
enum Kind { NEED_HELP, HELD, LOST, KINDS };
/* "Bot:" first: the engine shows the marker as its host's, so teammates of a
 * human host can tell the bot's from the host's own. */
inline const char* const LABELS[KINDS] = {"Bot: Need help", "Bot: Held here", "Bot: Lost here"};
inline const char* const NAMES[KINDS] = {"need_help", "held", "lost"};

/* An event of a threat this close to one of a fight's events joins that
 * fight, and a loss this close counts for it
 * (reason8.evaluation.fights.AROUND); the enemy army seen within THREAT_REACH
 * of its latest event is the enemy there, the own army within AROUND_THREAT
 * the bot's. */
constexpr float FIGHT_REACH = army::AROUND_THREAT;
/* A fight is over this long after its latest event, as a threat closes (but
 * without the threat's 2 minutes at most: a long fight is over when it stops). */
constexpr int OVER_AFTER = army::OPEN_AFTER;

/* A fight is big when the enemy army seen there at most, the value lost there
 * and the enemy's value seen destroyed there add up to this much metal: about
 * one fight in five of a player's, one a player's 20 minutes. */
constexpr float BIG_VALUE = 5000.f;
/* Going badly: the enemy army seen now at least this many times the own army
 * near it, ... */
constexpr float OUTNUMBERED = 2.f;
/* ... and the bot has started to lose there, ... */
constexpr float LOSSES_STARTED = 500.f;
/* ... in a fight that is big or on course to be: this much enemy army seen now.
 * Of the bot's fights outnumbered twice by this much with losses started, 94%
 * ended big (2,000 and 300 lost: 78%, and 60% more of them, which pinged
 * above players' rate). */
constexpr float ON_COURSE_ENEMY = 3000.f;
/* "Need help" only while the fight goes on: its latest event no older than this. */
constexpr int TROUBLE_RECENT = 10 * SECOND;
/* Over and held: the enemy lost at least this much there, and this many times
 * what the bot lost; over and lost: the bot lost at least LOST_VALUE there, and
 * this many times what it saw the enemy lose. */
constexpr float OUTCOME_RATIO = 2.f;
constexpr float HELD_KILLED = 1500.f;
constexpr float LOST_VALUE = 2500.f;

/* The limits. No ping before this: no fight of a player is big this early. */
constexpr int FIRST_PING = 2 * MINUTE;
/* A bot pings at most once in this long. */
constexpr int BOT_GAP = 30 * SECOND;
/* An ally team pings at most this many times in any minute of game time. */
constexpr int TEAM_PER_MINUTE = 2;
/* A ping of the team within this of a place, this recently, and of the same
 * sort (help, or how a fight ended) is about the same fight. */
constexpr float SAME_FIGHT_REACH = 1500.f;
constexpr int SAME_FIGHT_WITHIN = 2 * MINUTE;

/* Why a ping that the rule wanted was held back. */
enum Limit { ALLOWED, TOO_EARLY, BOT_LIMIT, TEAM_LIMIT, SAME_FIGHT, LIMITS };
inline const char* const LIMIT_NAMES[LIMITS] = {"allowed", "too_early", "bot_gap", "team_per_minute", "same_fight"};

}  // namespace pings

/* What the team knows of one fight, as far as it could see. */
struct FightTally {
	float enemyMost = 0.f;      // the most enemy army seen near it at a snapshot
	float ownAtMost = 0.f;      // the own army near it at that snapshot
	float enemyNow = 0.f;       // at the latest snapshot
	float ownNow = 0.f;
	float ownLost = 0.f;        // the team's finished units the enemy destroyed there
	int structuresLost = 0;
	float enemyLost = 0.f;      // the enemy it saw destroyed there, of a type it saw
	bool over = false;          // its outcome is judged
	bool helped = false;        // it had its "Need help"
	int helpHeldBack = pings::ALLOWED;  // why "Need help" was held back, the first time
	bool big = false;           // it was big at any time

	float Involved() const { return enemyMost + ownLost + enemyLost; }
};

/* One fight: the events of one threat at one place, from its first event until
 * OVER_AFTER after its latest. A threat goes on as long as events of its kind
 * come within a minute, wherever they are; a fight is the part of it in one
 * place and one stretch of time. */
struct Fight {
	int id = -1;
	int threatId = -1;
	int kind = -1;
	std::vector<int> frames;  // its events, in time
	std::vector<float> xs, zs;
	// the box around its events, to tell cheaply that a place is far from all of them
	float minX = std::numeric_limits<float>::max(), maxX = std::numeric_limits<float>::lowest();
	float minZ = std::numeric_limits<float>::max(), maxZ = std::numeric_limits<float>::lowest();
	FightTally tally;

	/* An event at (x, z) at `frame`, kept in time: one known late (a health
	 * drop) goes where it happened. */
	void Add(int frame, float x, float z)
	{
		const auto at = std::upper_bound(frames.begin(), frames.end(), frame) - frames.begin();
		frames.insert(frames.begin() + at, frame);
		xs.insert(xs.begin() + at, x);
		zs.insert(zs.begin() + at, z);
		minX = std::min(minX, x);
		maxX = std::max(maxX, x);
		minZ = std::min(minZ, z);
		maxZ = std::max(maxZ, z);
	}

	int First() const { return frames.front(); }
	int Last() const { return frames.back(); }
	int KnownAt(int frame) const
	{
		return static_cast<int>(std::upper_bound(frames.begin(), frames.end(), frame) - frames.begin());
	}
	/* Whether one of its events known at `frame` lies within FIGHT_REACH of (x, z). */
	bool Near(int frame, float x, float z) const
	{
		// a long fight has thousands of events, and every loss on the map asks
		if (x < minX - pings::FIGHT_REACH || x > maxX + pings::FIGHT_REACH || z < minZ - pings::FIGHT_REACH
			|| z > maxZ + pings::FIGHT_REACH) {
			return false;
		}
		for (int index = KnownAt(frame) - 1; index >= 0; --index) {
			if (std::hypot(xs[index] - x, zs[index] - z) <= pings::FIGHT_REACH) {
				return true;
			}
		}
		return false;
	}
};

/* When a fight is worth a ping (pings::BIG_VALUE and the rest). */
namespace PingRule {

/* Whether `fight` is over at `frame`. */
inline bool Over(const Fight& fight, int frame)
{
	return frame > fight.Last() + pings::OVER_AFTER;
}

/* Whether `fight` at `frame` goes badly while it goes on: the bot outnumbered
 * and losing, in a fight that is big or on course to be. */
inline bool NeedsHelp(const Fight& fight, int frame)
{
	const FightTally& tally = fight.tally;
	return frame - fight.Last() <= pings::TROUBLE_RECENT
		&& tally.enemyNow > 0.f && tally.enemyNow >= pings::OUTNUMBERED * tally.ownNow
		&& tally.ownLost >= pings::LOSSES_STARTED
		// a big fight with little enemy left in sight only while the bot is losing it:
		// a straggler near a fight it won is no call for help
		&& (tally.enemyNow >= pings::ON_COURSE_ENEMY
			|| (tally.Involved() >= pings::BIG_VALUE && tally.ownLost > tally.enemyLost));
}

/* How a big fight ended: HELD, LOST, or -1 for neither (or not big). */
inline int Outcome(const FightTally& tally)
{
	if (tally.Involved() < pings::BIG_VALUE) {
		return -1;
	}
	if (tally.enemyLost >= pings::HELD_KILLED && tally.enemyLost >= pings::OUTCOME_RATIO * tally.ownLost) {
		return pings::HELD;
	}
	if (tally.ownLost >= pings::LOST_VALUE && tally.ownLost >= pings::OUTCOME_RATIO * tally.enemyLost) {
		return pings::LOST;
	}
	return -1;
}

/* Whether (x, z) at `frame` lies in `fight`: within FIGHT_REACH of one of its
 * events known by then, from its first event until it is over. */
inline bool InFight(const Fight& fight, int frame, float x, float z)
{
	return frame >= fight.First() && !Over(fight, frame) && fight.Near(frame, x, z);
}

}  // namespace PingRule

/* A bot's fights, from its threats' events. */
class FightLedger {
public:
	/* An event of threat `threatId` of `kind` at (x, z): it joins the threat's
	 * fight that is not over and has an event within FIGHT_REACH, or begins
	 * another. Its fight. */
	Fight& Event(int threatId, int kind, int frame, float x, float z)
	{
		for (Fight& fight : fights) {
			if (fight.threatId != threatId || fight.tally.over || PingRule::Over(fight, frame)) {
				continue;
			}
			if (fight.Near(std::max(frame, fight.Last()), x, z)) {
				fight.Add(frame, x, z);
				return fight;
			}
		}
		Fight fight;
		fight.id = nextId++;
		fight.threatId = threatId;
		fight.kind = kind;
		fight.Add(frame, x, z);
		fights.push_back(fight);
		return fights.back();
	}

	/* A finished unit of the team worth `value` the enemy destroyed at (x, z):
	 * it counts for every fight it lies in. */
	void OwnLost(int frame, float x, float z, float value, bool structure)
	{
		for (Fight& fight : fights) {
			if (!fight.tally.over && PingRule::InFight(fight, frame, x, z)) {
				fight.tally.ownLost += value;
				fight.tally.structuresLost += structure ? 1 : 0;
			}
		}
	}

	/* An enemy unit worth `value` destroyed at (x, z) while the team saw it. */
	void EnemyLost(int frame, float x, float z, float value)
	{
		for (Fight& fight : fights) {
			if (!fight.tally.over && PingRule::InFight(fight, frame, x, z)) {
				fight.tally.enemyLost += value;
			}
		}
	}

	/* The enemy army and the own army seen near `fight` at a snapshot. */
	static void Seen(Fight& fight, float enemy, float own)
	{
		FightTally& tally = fight.tally;
		if (tally.over) {
			return;
		}
		tally.enemyNow = enemy;
		tally.ownNow = own;
		if (enemy > tally.enemyMost) {
			tally.enemyMost = enemy;
			tally.ownAtMost = own;
		}
	}

	std::deque<Fight>& All() { return fights; }

	/* Forgets the fights judged and over for FORGET_AFTER at `frame`. */
	void Prune(int frame)
	{
		for (auto fight = fights.begin(); fight != fights.end();) {
			fight = fight->tally.over && frame - fight->Last() > FORGET_AFTER ? fights.erase(fight) : std::next(fight);
		}
	}

private:
	static constexpr int FORGET_AFTER = 2 * pings::MINUTE;
	std::deque<Fight> fights;
	int nextId = 0;
};

/* What the bots of one ally team pinged, shared by those of a process. */
class TeamBoard {
public:
	/* Whether a bot may ping `kind` at (x, z) at `frame`, by the team's limits;
	 * records it when it may. */
	int Ask(int frame, float x, float z, int kind)
	{
		const bool help = kind == pings::NEED_HELP;
		int lastMinute = 0;
		for (const Placed& ping : recent) {
			if (frame - ping.frame < pings::MINUTE) {
				++lastMinute;
			}
			if (frame - ping.frame <= pings::SAME_FIGHT_WITHIN && (ping.kind == pings::NEED_HELP) == help
				&& std::hypot(ping.x - x, ping.z - z) <= pings::SAME_FIGHT_REACH) {
				return pings::SAME_FIGHT;
			}
		}
		if (lastMinute >= pings::TEAM_PER_MINUTE) {
			return pings::TEAM_LIMIT;
		}
		recent.push_back({frame, x, z, kind});
		while (!recent.empty() && frame - recent.front().frame > std::max(pings::SAME_FIGHT_WITHIN, pings::MINUTE)) {
			recent.pop_front();
		}
		return pings::ALLOWED;
	}

private:
	struct Placed {
		int frame;
		float x, z;
		int kind;
	};
	std::deque<Placed> recent;
};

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
	const auto engineTeam = [&teams](const std::string& raw) {
		const auto at = std::ranges::find(teams, std::atoi(raw.c_str()));
		return at == teams.end() ? -1 : static_cast<int>(at - teams.begin());
	};
	for (const int number : Numbered(sections, "ai", SCRIPT_PLAYERS)) {
		const auto& keys = sections.at({"game", "ai" + std::to_string(number)});
		const auto teamKey = keys.find("team");
		const auto hostKey = keys.find("host");
		if (teamKey == keys.end() || engineTeam(teamKey->second) != team) {
			continue;
		}
		if (hostKey == keys.end()) {
			return UNKNOWN;
		}
		const auto player = sections.find({"game", "player" + std::to_string(std::atoi(hostKey->second.c_str()))});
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
