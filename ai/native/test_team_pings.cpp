/* Tests of TeamPings.h: when a fight is worth a ping, what counts for a fight,
 * the team's limits, and who would see the markers. ai/native/build.sh
 * compiles and runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_team_pings.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_team_pings
 *
 * GPL-2.0-or-later. */

#include "TeamPings.h"

#include <algorithm>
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

Fight MakeFight(std::vector<int> frames, float x, float z)
{
	Fight fight;
	for (const int frame : frames) {
		fight.Add(frame, x, z);
	}
	return fight;
}

void TestNeedsHelp()
{
	Fight fight = MakeFight({300 * army::SECOND, 310 * army::SECOND}, 1000.f, 1000.f);
	FightTally& tally = fight.tally;
	tally.enemyMost = 3000.f;
	tally.enemyNow = 3000.f;
	tally.ownNow = 1500.f;
	tally.ownLost = 500.f;
	tally.enemyLost = 900.f;
	// outnumbered twice by 3,000 with losses started: on course to be big (4,400 so far), help
	// while it goes on, even when the enemy lost more so far
	EXPECT(PingRule::NeedsHelp(fight, 315 * army::SECOND));
	EXPECT(PingRule::NeedsHelp(fight, 320 * army::SECOND));  // its latest event 10 s old
	EXPECT(!PingRule::NeedsHelp(fight, 321 * army::SECOND));
	const FightTally base = tally;
	// less enemy now and not big yet: not on course
	tally.enemyNow = 2999.f;
	tally.ownNow = 0.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
	// ... but big already is enough while the bot is losing it
	tally.enemyMost = 4000.f;
	tally.ownLost = 1000.f;
	EXPECT(PingRule::NeedsHelp(fight, 315 * army::SECOND));  // 4000 + 1000 + 900 >= 5000, lost more
	tally.ownLost = 900.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));  // no more than the enemy: a straggler of a fight won
	// big at exactly 5,000
	tally.enemyMost = 3100.f;
	tally.ownLost = 1000.f;
	EXPECT(PingRule::NeedsHelp(fight, 315 * army::SECOND));
	tally.enemyMost = 3099.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
	// the straggler of a won fight: big, little enemy left, no own army near
	tally = base;
	tally.enemyNow = 150.f;
	tally.ownNow = 70.f;
	tally.ownLost = 600.f;
	tally.enemyLost = 3000.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
	// not outnumbered twice
	tally = base;
	tally.ownNow = 1501.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
	// no enemy in sight now: nothing to say how badly it goes
	tally = base;
	tally.enemyNow = 0.f;
	tally.ownNow = 0.f;
	tally.enemyMost = 9000.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
	// losses not started
	tally = base;
	tally.ownLost = 499.f;
	EXPECT(!PingRule::NeedsHelp(fight, 315 * army::SECOND));
}

void TestOutcome()
{
	FightTally held;
	held.enemyMost = 2000.f;
	held.ownLost = 1000.f;
	held.enemyLost = 2000.f;
	EXPECT(PingRule::Outcome(held) == pings::HELD);
	held.ownLost = 1001.f;  // the enemy lost less than twice as much
	EXPECT(PingRule::Outcome(held) == -1);

	FightTally lost;
	lost.enemyMost = 1000.f;
	lost.ownLost = 3000.f;
	lost.enemyLost = 1500.f;
	EXPECT(PingRule::Outcome(lost) == pings::LOST);
	lost.enemyLost = 1501.f;
	EXPECT(PingRule::Outcome(lost) == -1);
	// small fights end without a ping, however they went
	FightTally modest;
	modest.ownLost = 2400.f;
	modest.enemyLost = 100.f;
	modest.enemyMost = 2000.f;
	EXPECT(PingRule::Outcome(modest) == -1);
	// big, but neither side lost enough: no ping
	FightTally standoff;
	standoff.enemyMost = 9000.f;
	standoff.ownLost = 1000.f;
	standoff.enemyLost = 1400.f;
	EXPECT(PingRule::Outcome(standoff) == -1);
}

void TestLedger()
{
	FightLedger ledger;
	const int front = ledger.Event(0, army::FRONT, 100 * army::SECOND, 1000.f, 1000.f).id;
	EXPECT(ledger.Event(0, army::FRONT, 120 * army::SECOND, 1000.f, 1000.f).id == front);
	const int economy = ledger.Event(1, army::ECONOMY, 110 * army::SECOND, 1500.f, 1000.f).id;
	// the same threat far away is another fight
	const int away = ledger.Event(0, army::FRONT, 110 * army::SECOND, 5000.f, 5000.f).id;
	EXPECT(economy != front && away != front && ledger.All().size() == 3);
	const auto find = [&ledger](int id) -> Fight& {
		for (Fight& fight : ledger.All()) {
			if (fight.id == id) {
				return fight;
			}
		}
		return ledger.All().front();
	};
	// within 1,000 of both the front and the economy fight: counts for both
	ledger.OwnLost(115 * army::SECOND, 1250.f, 1000.f, 300.f, true);
	EXPECT(find(front).tally.ownLost == 300.f && find(front).tally.structuresLost == 1);
	EXPECT(find(economy).tally.ownLost == 300.f);
	EXPECT(find(away).tally.ownLost == 0.f);
	// before a fight's first event, or once it is over, a loss is not its
	ledger.OwnLost(99 * army::SECOND, 1000.f, 1000.f, 50.f, false);
	EXPECT(find(front).tally.ownLost == 300.f);
	ledger.OwnLost(120 * army::SECOND + pings::OVER_AFTER + 1, 1000.f, 1000.f, 50.f, false);
	EXPECT(find(front).tally.ownLost == 300.f);
	// only near events known by then
	ledger.Event(0, army::FRONT, 200 * army::SECOND, 5500.f, 5000.f);
	ledger.EnemyLost(150 * army::SECOND, 5900.f, 5000.f, 400.f);
	EXPECT(find(away).tally.enemyLost == 0.f);
	ledger.EnemyLost(150 * army::SECOND, 1000.f, 1100.f, 400.f);
	EXPECT(find(front).tally.enemyLost == 400.f && find(economy).tally.enemyLost == 0.f);
	// the most enemy seen and the own army then; nothing changes once it is over
	FightLedger::Seen(find(front), 2000.f, 500.f);
	FightLedger::Seen(find(front), 1000.f, 900.f);
	const FightTally& tally = find(front).tally;
	EXPECT(tally.enemyMost == 2000.f && tally.ownAtMost == 500.f && tally.enemyNow == 1000.f && tally.ownNow == 900.f);
	find(front).tally.over = true;
	FightLedger::Seen(find(front), 5000.f, 0.f);
	ledger.OwnLost(121 * army::SECOND, 1000.f, 1000.f, 50.f, false);
	EXPECT(find(front).tally.enemyMost == 2000.f && find(front).tally.ownLost == 300.f);
	// an event of the threat after its fight is judged begins another fight there
	const int again = ledger.Event(0, army::FRONT, 130 * army::SECOND, 1000.f, 1000.f).id;
	EXPECT(again != front);
	// a long fight is over 30 s after its latest event, whatever its length
	const Fight siege = MakeFight({0, 200 * army::SECOND}, 0.f, 0.f);
	EXPECT(!PingRule::Over(siege, 230 * army::SECOND) && PingRule::Over(siege, 230 * army::SECOND + 1));
	// judged fights are forgotten 2 minutes after their latest event
	const std::size_t before = ledger.All().size();
	ledger.Prune(120 * army::SECOND + 2 * pings::MINUTE + 1);
	EXPECT(ledger.All().size() == before - 1);
}

void TestBoard()
{
	TeamBoard board;
	const int minute = pings::MINUTE;
	EXPECT(board.Ask(3 * minute, 0.f, 0.f, pings::NEED_HELP) == pings::ALLOWED);
	// the same fight: another help within 1,500 and 2 minutes is held back ...
	EXPECT(board.Ask(3 * minute + 10 * army::SECOND, 1000.f, 1000.f, pings::NEED_HELP) == pings::SAME_FIGHT);
	// ... but how it ended is not
	EXPECT(board.Ask(3 * minute + 20 * army::SECOND, 1000.f, 1000.f, pings::LOST) == pings::ALLOWED);
	// two in any minute for the team, across the turn of a game minute too
	EXPECT(board.Ask(3 * minute + 50 * army::SECOND, 9000.f, 9000.f, pings::NEED_HELP) == pings::TEAM_LIMIT);
	EXPECT(board.Ask(4 * minute + 21 * army::SECOND, 9000.f, 9000.f, pings::NEED_HELP) == pings::ALLOWED);
	// a held back ping does not count
	EXPECT(board.Ask(4 * minute + 30 * army::SECOND, 20000.f, 9000.f, pings::HELD) == pings::ALLOWED);
	EXPECT(board.Ask(4 * minute + 40 * army::SECOND, 20000.f, 2000.f, pings::HELD) == pings::TEAM_LIMIT);
	// the same place later is another fight
	EXPECT(board.Ask(6 * minute, 0.f, 0.f, pings::NEED_HELP) == pings::ALLOWED);
	// held, then lost at the same place: both say how a fight ended, the same fight
	EXPECT(board.Ask(6 * minute + 10 * army::SECOND, 20000.f, 9000.f, pings::LOST) == pings::SAME_FIGHT);
}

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

void TestLabels()
{
	// short enough to read at a glance, and marked as the bot's
	for (const char* label : pings::LABELS) {
		const std::string text = label;
		EXPECT(text.size() <= 14 && text.starts_with("Bot: ") && std::ranges::count(text, ' ') <= 2);
	}
}

}  // namespace

int main()
{
	TestNeedsHelp();
	TestOutcome();
	TestLedger();
	TestBoard();
	TestSections();
	TestHost();
	TestLabels();
	if (failures > 0) {
		std::fprintf(stderr, "test_team_pings: %d failed\n", failures);
		return 1;
	}
	std::printf("test_team_pings: ok\n");
	return 0;
}
