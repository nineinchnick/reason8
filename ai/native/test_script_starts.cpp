/* Tests of ScriptStarts.h: the starts of a script with gaps in its numbers are those
 * of the same script without them, under numbers the engine has. ai/native/build.sh
 * compiles and runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_script_starts.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_script_starts
 *
 * GPL-2.0-or-later. */

#include "ScriptStarts.h"

#include <cstddef>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace reason8;
using general::ScriptStarts;
using general::Start;

namespace {

int failures = 0;

#define EXPECT(condition)                                                        \
	do {                                                                         \
		if (!(condition)) {                                                      \
			std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
			++failures;                                                          \
		}                                                                        \
	} while (false)

/* The running game's teams, Gaia last. It counts the questions about a team it does not
 * have, on which the engine would read past its own. */
struct Teams {
	std::vector<int> allyTeams;
	int outOfRange = 0;

	int operator()(int team)
	{
		if (team < 0 || team >= static_cast<int>(allyTeams.size())) {
			++outOfRange;
			return -1;
		}
		return allyTeams[static_cast<std::size_t>(team)];
	}
};

struct ScriptTeam {
	std::string name;
	int allyTeam = 0;
	std::string place;
};

std::string Script(const std::vector<ScriptTeam>& teams)
{
	std::string script = "[GAME]\n{\n\tMapName=Supreme Isthmus v2.1;\n";
	for (const ScriptTeam& team : teams) {
		script += "\t[" + team.name + "] { Side=Armada; AllyTeam=" + std::to_string(team.allyTeam) + "; " + team.place + " }\n";
	}
	return script + "}\n";
}

std::string At(int x, int z)
{
	return "StartPosX=" + std::to_string(x) + "; StartPosZ=" + std::to_string(z) + ";";
}

bool Same(const std::vector<Start>& left, const std::vector<Start>& right)
{
	if (left.size() != right.size()) {
		return false;
	}
	for (std::size_t index = 0; index < left.size(); ++index) {
		if (left[index].team != right[index].team || left[index].allyTeam != right[index].allyTeam
			|| left[index].x != right[index].x || left[index].z != right[index].z) {
			return false;
		}
	}
	return true;
}

void CheckSparseNumbersAreTheEnginesDenseOnes()
{
	Teams teams{{0, 0, 1, 1, 2}};
	const std::vector<Start> dense = ScriptStarts(Script({{"TEAM0", 0, At(100, 200)}, {"TEAM1", 0, At(300, 400)},
		{"TEAM2", 1, At(500, 600)}, {"TEAM3", 1, At(700, 800)}}), std::ref(teams));
	EXPECT(Same(dense, {{0, 0, 100.f, 200.f}, {1, 0, 300.f, 400.f}, {2, 1, 500.f, 600.f}, {3, 1, 700.f, 800.f}}));

	// team 10 comes after team 9, whatever the order of the script or of the letters
	const std::vector<Start> sparse = ScriptStarts(Script({{"team200", 7, At(700, 800)}, {"team10", 7, At(500, 600)},
		{"team9", 3, At(300, 400)}, {"team2", 3, At(100, 200)}}), std::ref(teams));
	EXPECT(Same(sparse, dense));
	EXPECT(teams.outOfRange == 0);
}

void CheckATeamWithoutAPlaceKeepsItsNumber()
{
	Teams teams{{0, 0, 1, 1, 2}};
	const std::vector<Start> starts = ScriptStarts(Script({{"team1", 0, ""}, {"team4", 0, At(300, 400)},
		{"team6", 1, "StartPosX=500;"}, {"team8", 1, At(700, 800)}}), std::ref(teams));
	EXPECT(Same(starts, {{1, 0, 300.f, 400.f}, {3, 1, 700.f, 800.f}}));
	EXPECT(teams.outOfRange == 0);
}

void CheckATeamTheEngineLacksHasNoStart()
{
	Teams teams{{0, 1}};
	const std::vector<Start> starts = ScriptStarts(
		Script({{"team0", 0, At(100, 200)}, {"team1", 1, At(300, 400)}, {"team2", 1, At(500, 600)}}), std::ref(teams));
	EXPECT(Same(starts, {{0, 0, 100.f, 200.f}, {1, 1, 300.f, 400.f}}));
}

void CheckOnlySectionsTheEngineReadsCount()
{
	Teams teams{{0, 1, 2}};
	const std::vector<Start> starts = ScriptStarts(Script({{"team03", 0, At(1, 2)}, {"team3", 0, At(100, 200)},
		{"teamcolors", 0, At(3, 4)}, {"team05", 0, At(5, 6)}, {"team6", 1, At(300, 400)}}), std::ref(teams));
	EXPECT(Same(starts, {{0, 0, 100.f, 200.f}, {1, 1, 300.f, 400.f}}));
	EXPECT(ScriptStarts("", std::ref(teams)).empty());

	// the engine looks for team0 to team254; a number past an int must not wrap onto one
	const std::vector<Start> bounds = ScriptStarts(Script({{"team255", 0, At(1, 2)}, {"team254", 1, At(300, 400)},
		{"team4294967297", 0, At(3, 4)}, {"team99999999999999999999", 0, At(5, 6)}, {"team0", 0, At(100, 200)}}),
		std::ref(teams));
	EXPECT(Same(bounds, starts));
	EXPECT(teams.outOfRange == 0);
}

void CheckOnlyTheGamesOwnTeamsCount()
{
	Teams teams{{0, 1, 2}};
	const std::string nested =
		"[TEAM0] { StartPosX=1; StartPosZ=2; }\n"
		"[GAME]\n{\n"
		"\t[AI0] { Team=2; Host=0; [OPTIONS] { mode=1; [TEAM1] { StartPosX=3; StartPosZ=4; } } }\n"
		"\t[TEAM2] { AllyTeam=0; StartPosX=100; StartPosZ=200; [TEAM3] { StartPosX=5; StartPosZ=6; } }\n"
		"\t[TEAM4] { AllyTeam=1; StartPosX=300; StartPosZ=400; }\n"
		"}\n";
	EXPECT(Same(ScriptStarts(nested, std::ref(teams)), {{0, 0, 100.f, 200.f}, {1, 1, 300.f, 400.f}}));

	// a name is what stands between its brackets, and a backslash in it no path
	const std::string named =
		"[GAME\\TEAM0] { StartPosX=1; StartPosZ=2; }\n"
		"[GAME]\n{\n"
		"\t[TEAM1 ] { StartPosX=3; StartPosZ=4; }\n\t[ TEAM1] { StartPosX=3; StartPosZ=4; }\n"
		"\t[TEAM2] { AllyTeam=0; StartPosX=100; StartPosZ=200; }\n"
		"\t[TEAM4] { AllyTeam=1; StartPosX=300; StartPosZ=400; }\n"
		"}\n";
	EXPECT(Same(ScriptStarts(named, std::ref(teams)), {{0, 0, 100.f, 200.f}, {1, 1, 300.f, 400.f}}));
	EXPECT(teams.outOfRange == 0);
}

void CheckBracesInAPlayersNameEndNoSection()
{
	for (const std::string name : {"pilot}x", "{pilot", "}}[TEAM0]{", "\"a;}b\""}) {
		Teams teams{{0, 1, 2}};
		const std::string script =
			"[GAME]\n{\n\t[PLAYER0] { Name=" + name + "; Team=2; }\n"
			"\t[TEAM2] { AllyTeam=0; StartPosX=100; StartPosZ=200; }\n"
			"\t[TEAM4] { AllyTeam=1; StartPosX=300; StartPosZ=400; }\n}\n";
		EXPECT(Same(ScriptStarts(script, std::ref(teams)), {{0, 0, 100.f, 200.f}, {1, 1, 300.f, 400.f}}));
	}
}

void CheckMalformedStartPositionsAreRejected()
{
	// Recoil's TeamBase reads StartPosX/StartPosZ as decimal integers (atoi), so
	// fractional and exponent forms must be rejected alongside non-numeric text.
	for (const std::string badPlace : {
			 "StartPosX=abc; StartPosZ=200;",
			 "StartPosX=; StartPosZ=200;",
			 "StartPosX=100.5; StartPosZ=200;",
			 "StartPosX=1e3; StartPosZ=200;",
			 "StartPosX=100; StartPosZ=nan;",
			 "StartPosX=inf; StartPosZ=200;",
			 "StartPosX=100; StartPosZ=-inf;",
			 "StartPosX=100px; StartPosZ=200;",
			 "StartPosX=100 200; StartPosZ=200;",
			 "StartPosX=++500; StartPosZ=200;",
			 "StartPosX=+-10; StartPosZ=200;",
			 "StartPosX=+; StartPosZ=200;",
			 "StartPosX=-; StartPosZ=200;",
			 "StartPosX=99999999999999999999; StartPosZ=200;",
		 }) {
		Teams teams{{0, 1, 2}};
		std::string error;
		const std::vector<Start> starts = ScriptStarts(
			Script({{"team0", 0, badPlace}, {"team1", 1, At(300, 400)}}), std::ref(teams), &error);
		EXPECT(Same(starts, {{1, 1, 300.f, 400.f}}));
		EXPECT(!error.empty() && error.find("team0") != std::string::npos);
	}

	// Non-UTF-8 bytes in a start coordinate produce a pure ASCII error without echoing raw bytes.
	{
		Teams teams{{0, 1, 2}};
		std::string error;
		const std::string rawInvalid = "StartPosX=\xFF\xFE\x80; StartPosZ=200;";
		const std::vector<Start> starts = ScriptStarts(
			Script({{"team0", 0, rawInvalid}, {"team1", 1, At(300, 400)}}), std::ref(teams), &error);
		EXPECT(Same(starts, {{1, 1, 300.f, 400.f}}));
		EXPECT(error == "team0 has invalid startposx");
		for (unsigned char byte : error) {
			EXPECT(byte >= 0x20 && byte <= 0x7E);
		}
	}

	// Whitespace-padded and signed decimal integer coordinates parse with no error.
	Teams teams{{0, 1, 2}};
	std::string error = "stale error";
	const std::vector<Start> valid = ScriptStarts(
		Script({{"team0", 0, "StartPosX =  +500 ; StartPosZ = -10 ;"}, {"team1", 1, At(300, 400)}}),
		std::ref(teams), &error);
	EXPECT(error.empty());
	EXPECT(Same(valid, {{0, 0, 500.f, -10.f}, {1, 1, 300.f, 400.f}}));
}

}  // namespace

int main()
{
	CheckSparseNumbersAreTheEnginesDenseOnes();
	CheckATeamWithoutAPlaceKeepsItsNumber();
	CheckATeamTheEngineLacksHasNoStart();
	CheckOnlySectionsTheEngineReadsCount();
	CheckOnlyTheGamesOwnTeamsCount();
	CheckBracesInAPlayersNameEndNoSection();
	CheckMalformedStartPositionsAreRejected();
	if (failures > 0) {
		std::fprintf(stderr, "test_script_starts: %d checks failed\n", failures);
		return 1;
	}
	std::puts("test_script_starts: all checks passed");
	return 0;
}
