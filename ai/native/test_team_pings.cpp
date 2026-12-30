/* Tests of TeamPings.h: who would see the bot's markers. ai/native/build.sh
 * compiles and runs it before it builds the library:
 *
 *   g++ -std=c++20 -O2 -I ai/native ai/native/test_team_pings.cpp -o test_team_pings
 *
 * GPL-2.0-or-later. */

#include "TeamPings.h"

#include <cstdio>
#include <string>

using namespace reason8;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_team_pings.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

void TestHost()
{
	const std::string script =
		"[GAME]\n{\n\tMapName=Supreme Isthmus;\n\t[PLAYER0]\n\t{\n\t\tName=Host;\n\t\tSpectator=1;\n\t\tTeam=0;\n\t}\n"
		"\t[player1]\n\t{\n\t\tname=Ally;\n\t\tspectator=0;\n\t\tteam=1;\n\t}\n"
		"\t[player2]\n\t{\n\t\tspectator=0;\n\t\tteam=3;\n\t}\n"
		"\t[AI0]\n\t{\n\t\tHost=0;\n\t\tTeam=0;\n\t\tShortName=Reason8;\n\t\t[Options]\n\t\t{\n\t\t\tteam_pings=on;\n\t\t}\n\t}\n"
		"\t[ai1]\n\t{\n\t\thost=1;\n\t\tteam=2;\n\t}\n"
		"\t[ai2]\n\t{\n\t\thost=2;\n\t\tteam=4;\n\t}\n"
		"\t[ai3]\n\t{\n\t\thost=7;\n\t\tteam=5;\n\t}\n"
		"\t[TEAM0]\n\t{\n\t\tAllyTeam=0;\n\t}\n\t[team1] { }\n\t[team2] { }\n\t[team3] { }\n\t[team4] { }\n\t[team5] { }\n}\n";
	const auto allyOf = [](int team) { return team <= 2 ? 0 : 1; };
	const auto sections = PingHost::Sections(script);
	EXPECT(sections.at({"game", "ai0"}).at("host") == "0" && sections.at({"game", "ai0", "options"}).at("team_pings") == "on");
	EXPECT(sections.at({"game"}).at("mapname") == "Supreme Isthmus");
	EXPECT(PingHost::Of(script, 0, 0, allyOf) == PingHost::SPECTATORS);
	EXPECT(PingHost::Of(script, 2, 0, allyOf) == PingHost::ALLIES);
	EXPECT(PingHost::Of(script, 4, 0, allyOf) == PingHost::ENEMIES);  // hosted by a player of the other side
	EXPECT(PingHost::Of(script, 5, 1, allyOf) == PingHost::UNKNOWN);   // a host the script does not list
	EXPECT(PingHost::Of(script, 9, 1, allyOf) == PingHost::UNKNOWN);   // no section for the team
	EXPECT(PingHost::Of("", 0, 0, allyOf) == PingHost::UNKNOWN);

	// the engine numbers teams without the script's gaps, and an AI without a host is unknown
	const std::string gaps =
		"[game]\n{\n[team0]\n{\nallyteam=0;\n}\n[team5]\n{\nallyteam=0;\n}\n[team7]\n{\nallyteam=1;\n}\n"
		"[player3]\n{\nname=[TAG]someone;\nspectator=0;\nteam=7;\n}\n"
		"[ai0]\n{\nhost=3;\nteam=5;\n}\n[ai1]\n{\nteam=0;\n}\n}\n";
	const auto remapped = [](int team) { return team == 2 ? 1 : (team >= 0 && team < 2 ? 0 : -1); };
	EXPECT(PingHost::Of(gaps, 1, 0, remapped) == PingHost::ENEMIES);  // team5 is the engine's 1, team7 its 2
	EXPECT(PingHost::Of(gaps, 5, 0, remapped) == PingHost::UNKNOWN);
	EXPECT(PingHost::Of(gaps, 0, 0, remapped) == PingHost::UNKNOWN);  // no host
	EXPECT(PingHost::Sections(gaps).at({"game", "player3"}).at("name") == "[TAG]someone");
	const auto noTeams = [](int) { return -1; };
	EXPECT(PingHost::Of(gaps, 1, 0, noTeams) == PingHost::UNKNOWN);  // a team the engine does not have

	// one section a line, as `reason8 bot game` writes them
	const std::string oneLine =
		"[GAME]\n{\n\tGameType=Beyond All Reason test-32018-ad135b9;\n"
		"\t[AI0] { Host=0; IsFromDemo=0; Name=Reason8-P1; ShortName=Reason8; Team=0; [OPTIONS] { batch_cap=1; } }\n"
		"\t[AI8] { Host=0; Name=BARb-P1; ShortName=BARb; Team=8; }\n"
		"\t[PLAYER0] { IsFromDemo=0; Name=Runner; Team=0; Spectator=1; Rank=0; }\n"
		"\t[TEAM0] { Side=Armada; AllyTeam=0; }\n\t[TEAM8] { Side=Cortex; AllyTeam=1; }\n}\n";
	EXPECT(PingHost::Sections(oneLine).at({"game"}).at("gametype") == "Beyond All Reason test-32018-ad135b9");
	EXPECT(PingHost::Sections(oneLine).at({"game", "ai0", "options"}).at("batch_cap") == "1");
	EXPECT(PingHost::Of(oneLine, 0, 0, allyOf) == PingHost::SPECTATORS);
	EXPECT(PingHost::Of(oneLine, 1, 1, allyOf) == PingHost::SPECTATORS);  // team8 is the engine's 1

	// only the game's own sections count, team0 to team254 and player0 to player250
	const std::string strangers =
		"[ai0] { host=1; team=0; }\n"
		"[game]\n{\n"
		"\t[ai1] { host=1; team=4; [options] { mode=1; [team1] { } [player1] { spectator=1; } [ai0] { host=1; team=4; } } }\n"
		"\t[ai2] { host=1; team=255; }\n\t[ai251] { host=1; team=2; }\n"
		"\t[player1] { spectator=0; team=2; }\n"
		"\t[team2] { }\n\t[team4] { }\n\t[team255] { }\n\t[team4294967299] { }\n}\n";
	EXPECT(PingHost::Of(strangers, 1, 0, allyOf) == PingHost::ALLIES);   // team4, after team2 alone
	EXPECT(PingHost::Of(strangers, 0, 0, allyOf) == PingHost::UNKNOWN);  // its ai0 and ai251 are not the game's
	EXPECT(PingHost::Of(strangers, 2, 0, allyOf) == PingHost::UNKNOWN);  // team255 is no team
}

/* As the engine's parse_tdf.lua reads them. */
void TestSections()
{
	const auto keysOf = [](const std::string& body) { return PingHost::Sections("[g] {" + body + "}")[{"g"}]; };
	using Keys = std::map<std::string, std::string>;
	EXPECT((keysOf("Name = pilot}x; B={y ;;; c=;") == Keys{{"name", "pilot}x"}, {"b", "{y "}, {"c", ""}}));
	EXPECT((keysOf("a=\"x;}y\" ; b=\"x\"y; c=\"x;") == Keys{{"a", "x;}y"}, {"b", "\"x\"y"}, {"c", "\"x"}}));
	EXPECT((keysOf("// a=1; }\n/* b=2; } */ c=http://3; /d=4;") == Keys{{"c", "http://3"}, {"/d", "4"}}));
	EXPECT((keysOf("a=1; A=2;") == Keys{{"a", "2"}}));

	const auto sections = PingHost::Sections("[A ] { } [a\\b] // here\n { } [c] { [d] { x=1; } } [C] { [e] { } }");
	std::vector<PingHost::Path> paths;
	for (const auto& [path, keys] : sections) {
		if (!path.empty()) {
			paths.push_back(path);
		}
	}
	EXPECT((paths == std::vector<PingHost::Path>{{"a "}, {"a\\b"}, {"c"}, {"c", "e"}}));

	// the engine starts no game with these
	for (const char* refused : {"[g] { a=1; ", "[g] { } }", "[g] { a=1\n; }", "[g] { a; }", "[g] a=1;", "[] { }", "[g", "a=", "a"}) {
		EXPECT(PingHost::Sections(refused).empty());
	}
}

/* Malformed Host, Team, or Spectator values never collapse to 0 (player0/team0/non-spectator). */
void TestMalformedNumbers()
{
	const auto allyOf = [](int team) { return team == 0 ? 0 : 1; };
	// player0 is an allied non-spectator so an unchecked atoi fallback to 0 would falsely return ALLIES or SPECTATORS.
	const std::string base =
		"[GAME]\n{\n"
		"\t[PLAYER0] { Spectator=0; Team=0; }\n"
		"\t[PLAYER1] { Spectator=true; Team=0; }\n"
		"\t[PLAYER2] { Spectator=; Team=0; }\n"
		"\t[PLAYER3] { Spectator=abc; Team=0; }\n"
		"\t[PLAYER4] { Spectator=0; Team=abc; }\n"
		"\t[PLAYER5] { Spectator=0; Team=; }\n"
		"\t[PLAYER6] { Spectator= 1 ; Team=0; }\n"
		"\t[PLAYER7] { Spectator= 0 ; Team= 0 ; }\n"
		"\t[PLAYER8] { Spectator=+1; Team=+0; }\n"
		"\t[PLAYER9] { Spectator=-1; Team=0; }\n"
		"\t[TEAM0] { AllyTeam=0; }\n"
		"\t[TEAM1] { AllyTeam=1; }\n";

	// Malformed Host= must return UNKNOWN instead of matching player0.
	for (const char* badHost : {"Host=abc;", "Host=;", "Host=-1;", "Host=0abc;", "Host=99999999999999999999;",
			 "Host=++0;", "Host=+-0;", "Host=+;"}) {
		const std::string script = base + "\t[AI0] { " + badHost + " Team=0; }\n}\n";
		EXPECT(PingHost::Of(script, 0, 0, allyOf) == PingHost::UNKNOWN);
	}

	// Malformed Team= on an AI must not match team0.
	for (const char* badTeam : {"Team=abc;", "Team=;", "Team=-1;", "Team=0abc;", "Team=++0;", "Team=+;"}) {
		const std::string script = base + "\t[AI0] { Host=0; " + badTeam + " }\n}\n";
		EXPECT(PingHost::Of(script, 0, 0, allyOf) == PingHost::UNKNOWN);
	}

	// Malformed Spectator= on the host player must return UNKNOWN rather than assuming non-spectator.
	for (const int player : {1, 2, 3, 9}) {
		const std::string script = base + "\t[AI0] { Host=" + std::to_string(player) + "; Team=0; }\n}\n";
		EXPECT(PingHost::Of(script, 0, 0, allyOf) == PingHost::UNKNOWN);
	}

	// Malformed Team= on the host player must return UNKNOWN rather than matching team0.
	for (const int player : {4, 5}) {
		const std::string script = base + "\t[AI0] { Host=" + std::to_string(player) + "; Team=0; }\n}\n";
		EXPECT(PingHost::Of(script, 0, 0, allyOf) == PingHost::UNKNOWN);
	}

	// Valid integers with surrounding whitespace or a single leading '+' still parse cleanly.
	const std::string paddedSpec = base + "\t[AI0] { Host= 6 ; Team= 0 ; }\n}\n";
	EXPECT(PingHost::Of(paddedSpec, 0, 0, allyOf) == PingHost::SPECTATORS);
	const std::string paddedAlly = base + "\t[AI0] { Host= 7 ; Team= 0 ; }\n}\n";
	EXPECT(PingHost::Of(paddedAlly, 0, 0, allyOf) == PingHost::ALLIES);
	const std::string plusSigned = base + "\t[AI0] { Host=+8; Team=+0; }\n}\n";
	EXPECT(PingHost::Of(plusSigned, 0, 0, allyOf) == PingHost::SPECTATORS);
	const std::string plusAlly = base + "\t[AI0] { Host=+0; Team=+0; }\n}\n";
	EXPECT(PingHost::Of(plusAlly, 0, 0, allyOf) == PingHost::ALLIES);
}

}  // namespace

int main()
{
	TestSections();
	TestHost();
	TestMalformedNumbers();
	if (failures > 0) {
		std::fprintf(stderr, "test_team_pings: %d failed\n", failures);
		return 1;
	}
	std::printf("test_team_pings: ok\n");
	return 0;
}
