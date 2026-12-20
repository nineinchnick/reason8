/* Tests of ArmyState.h: the threats, the hurt units, the army's current orders
 * and groups, the remembered enemy and the encoding of a decision point,
 * against values worked out by hand from reason8.analysis.army,
 * reason8.context.army and reason8.army.samples. ai/native/build.sh compiles
 * and runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_army_state.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_army_state
 *
 * GPL-2.0-or-later. */

#include "ArmyState.h"

#include "json/json.h"

#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace reason8;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_army_state.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

void TestThreats()
{
	ThreatBook book;
	const auto [first, began] = book.Add(army::FRONT, 300, 100.f, 200.f);
	EXPECT(began && first->id == 0 && first->First() == 300);
	const int id = first->id;
	// within a minute of the last: the same threat; a minute and a frame: another
	EXPECT(!book.Add(army::FRONT, 300 + army::EPISODE_GAP, 110.f, 200.f).second);
	const auto later = book.Add(army::FRONT, 300 + 2 * army::EPISODE_GAP + 1, 0.f, 0.f);
	EXPECT(later.second && later.first->id == 1);
	// another kind is another threat
	EXPECT(book.Add(army::ECONOMY, 400, 0.f, 0.f).second);
	Threat* threat = book.Find(id);
	EXPECT(threat->frames.size() == 2);
	// a health drop known late goes where it happened, and the threat starts there
	EXPECT(!book.Find(2)->StartsAt(400));
	book.Add(army::ECONOMY, 390, 5.f, 5.f);
	const Threat* economy = book.Find(2);
	EXPECT(economy->frames.front() == 390 && economy->xs.front() == 5.f);
	EXPECT(economy->StartsAt(390));
	// a later event moves nothing, nor one at the first event's frame
	book.Add(army::ECONOMY, 395, 7.f, 7.f);
	EXPECT(!economy->StartsAt(395) && economy->xs.front() == 5.f);
	book.Add(army::ECONOMY, 390, 6.f, 6.f);
	EXPECT(!economy->StartsAt(390) && economy->xs.front() == 5.f);

	// open from its first event to 30 s after the latest known, at most 2 minutes
	Threat open;
	open.kind = army::FRONT;
	open.frames = {1000, 1100};
	open.xs = {0.f, 10.f};
	open.zs = {0.f, 0.f};
	EXPECT(!open.OpenAt(999) && open.OpenAt(1000) && open.OpenAt(1099));
	EXPECT(open.OpenAt(1000 + army::OPEN_AFTER) && open.OpenAt(1001 + army::OPEN_AFTER));  // a later event keeps it open
	EXPECT(open.OpenAt(1100 + army::OPEN_AFTER) && !open.OpenAt(1101 + army::OPEN_AFTER));
	open.frames = {1000, 1000 + army::OPEN_LONGEST - 10};
	EXPECT(open.OpenAt(1000 + army::OPEN_LONGEST) && !open.OpenAt(1001 + army::OPEN_LONGEST));
	EXPECT(open.KnownAt(999) == 0 && open.KnownAt(1000) == 1);

	// open threats linked within MERGE_RADIUS, one to the next, are one: the
	// first three, numbered in the order of their first member
	const std::vector<int> joined = MergePlaces({{0.f, 0.f}, {700.f, 0.f}, {1400.f, 0.f}, {5000.f, 0.f}});
	EXPECT((joined == std::vector<int>{0, 0, 0, 1}));
	EXPECT((MergePlaces({{5000.f, 0.f}, {0.f, 0.f}}) == std::vector<int>{0, 1}));

	// over a minute after its last event and closed: forgotten
	ThreatBook pruned;
	pruned.Add(army::SIGHTED, 0, 0.f, 0.f);
	EXPECT(pruned.Prune(army::EPISODE_GAP).empty());
	EXPECT(pruned.Prune(army::EPISODE_GAP + 1).size() == 1 && pruned.All().empty());
	EXPECT(pruned.Add(army::SIGHTED, army::EPISODE_GAP + 2, 0.f, 0.f).second);
}

void TestKinds()
{
	const army::Classes classes = army::Classes::From({"commander", "builder", "factory", "scout", "raider", "assault", "artillery",
		"antiair", "support", "air", "naval", "defence", "structure", "other"});
	EXPECT(army::HurtKind(classes, 0, 0.f) == army::COMMANDER);
	EXPECT(army::HurtKind(classes, 1, 0.f) == army::ECONOMY && army::HurtKind(classes, 12, 0.f) == army::ECONOMY);
	EXPECT(army::HurtKind(classes, 4, army::HOME) == army::FRONT && army::HurtKind(classes, 4, army::HOME + 1.f) == army::AWAY);
	EXPECT(army::HurtKind(classes, 11, 0.f) == army::FRONT && army::HurtKind(classes, 3, 9000.f) == army::AWAY);
	EXPECT(army::HurtKind(classes, 13, 0.f) == -1);
	EXPECT(army::SightingClass(classes, 4) && army::SightingClass(classes, 0) && !army::SightingClass(classes, 3));
	EXPECT(!army::SightingClass(classes, 11) && !army::SightingClass(classes, 1));
}

void TestHurt()
{
	HurtLog log;
	EXPECT(log.FirstHit(5, 1) && !log.FirstHit(5, 1) && log.FirstHit(5, 2) && log.FirstHit(5, -1));
	log.Forget(5);
	EXPECT(log.FirstHit(5, 1));

	// a drop of 3 percent between snapshots with the team damaged in between: an
	// event at the first damage written after the earlier snapshot
	EXPECT(log.Snapshot(150, {{7, 100}, {8, 100}}).empty());
	log.TeamDamaged(140);  // written at 150, before the snapshot's frame is over: not after it
	log.TeamDamaged(161);  // written at 180
	log.TeamDamaged(200);  // written at 210
	const auto dropped = log.Snapshot(300, {{7, 97}, {8, 98}});
	EXPECT(dropped.size() == 1 && dropped[0].first == 7 && dropped[0].second == 180);
	// no damage by an enemy since: no event
	EXPECT(log.Snapshot(450, {{7, 50}}).empty());

	HurtEvent event;
	event.frame = 1000;
	event.unitId = 7;
	log.Add(event);
	event.frame = 990;
	event.unitId = 8;
	log.Add(event);
	const auto recent = log.Recent(1000);
	EXPECT(recent.size() == 2 && recent[0].frame == 990);
	EXPECT(log.Recent(990 + army::RECENT_HURT).size() == 1);
	EXPECT(log.Recent(989).empty());

	// a loss with no destroyer named counts when an enemy hurt the unit within
	// HIT_BEFORE, the loss itself not being a hurt
	EXPECT(log.HurtWithin(7, 1000 + army::HIT_BEFORE) && !log.HurtWithin(7, 1001 + army::HIT_BEFORE));
	event.frame = 1500;
	event.unitId = 9;
	event.how = HurtEvent::LOST;
	log.Add(event);
	EXPECT(!log.HurtWithin(9, 1500));
	log.Forget(7);
	EXPECT(!log.HurtWithin(7, 1000));
}

/* The examples of tests/models/army_losses.json, which the army table's
 * hurt_events gives alike (tests/analysis/test_army.py). */
void TestLossExamples(const std::string& path)
{
	std::ifstream file(path, std::ios::binary);
	Json::CharReaderBuilder builder;
	Json::Value document;
	std::string errors;
	if (!file || !Json::parseFromStream(builder, file, &document, &errors)) {
		std::fprintf(stderr, "cannot read the loss examples %s: %s\n", path.c_str(), errors.c_str());
		++failures;
		return;
	}
	constexpr int EXPLOSION = 7;
	const std::map<std::string, int> weapons = {
		{"weapon", 5}, {"explosion", EXPLOSION}, {"reclaim", -12 /* the engine's DAMAGE_RECLAIMED, negated */}, {"crash", -8}};
	for (const Json::Value& example : document["examples"]) {
		const std::string destroyer = example["destroyer"].asString();
		Harm harm;
		harm.attackerNamed = destroyer == "enemy_in_sight" || destroyer == "teammate";
		harm.attackerAlly = destroyer == "teammate";
		harm.weaponDefId = weapons.at(example["weapon"].asString());
		harm.explosion = harm.weaponDefId == EXPLOSION;
		constexpr int UNIT = 7;
		constexpr int DESTROYED = 100 * army::SECOND;
		HurtLog log;
		if (!example["hit_seconds_before"].isNull()) {
			HurtEvent hit;
			hit.unitId = UNIT;
			hit.frame = DESTROYED - example["hit_seconds_before"].asInt() * army::SECOND;
			log.Add(hit);
		}
		const bool lost = LostToTheEnemy(harm, log.HurtWithin(UNIT, DESTROYED));
		if (lost != example["lost"].asBool()) {
			std::fprintf(stderr, "loss example \"%s\": lost %d\n", example["name"].asCString(), lost);
			++failures;
		}
	}
}

GivenCommand Move(int unitId, float x, float z)
{
	GivenCommand command;
	command.unitId = unitId;
	command.command = 10;  // CMD_MOVE
	command.order = 0;
	command.hasPlace = true;
	command.placed = true;
	command.x = x;
	command.z = z;
	return command;
}

void TestOrders()
{
	OrderLog log;
	// one move to three units in a frame, one of them no army unit: one step to two
	log.Command(100, Move(3, 100.f, 0.f), true);
	log.Command(100, Move(1, 200.f, 0.f), false);
	log.Command(100, Move(2, 300.f, 30.f), true);
	log.Flush();
	EXPECT(log.Steps() == 1);
	const CurrentOrder order = log.Of(2, 100);
	EXPECT(order.order == 0 && order.frame == 100 && order.x == 200.f && order.z == 10.f && order.group == 0);
	EXPECT(log.Of(1, 100).order == -1 && log.Of(2, 99).order == -1);
	// the same command to the same lead unit within 6 frames: the step repeated
	log.Command(105, Move(1, 0.f, 0.f), false);
	log.Command(105, Move(3, 0.f, 0.f), true);
	log.Flush();
	EXPECT(log.Steps() == 1 && log.Of(3, 200).frame == 100);
	// later: a new step; half of the units or more shared: the same group
	log.Command(200, Move(3, 50.f, 0.f), true);
	log.Flush();
	EXPECT(log.Steps() == 2 && log.Of(3, 200).group == 0 && log.Of(3, 200).frame == 200);
	// a stop to another unit: no place, another group
	GivenCommand stop;
	stop.unitId = 9;
	stop.command = 0;
	stop.order = 6;
	log.Command(300, stop, true);
	log.Flush();
	const CurrentOrder stopped = log.Of(9, 300);
	EXPECT(stopped.order == 6 && std::isnan(stopped.x) && stopped.group == 1);
	// a group unused for a minute is not joined again
	log.Command(300 + army::GROUP_WINDOW + 1, Move(9, 0.f, 0.f), true);
	log.Flush();
	EXPECT(log.Of(9, 10000).group == 2);
	// an attack on a unit points at the first command's target
	GivenCommand attack;
	attack.unitId = 4;
	attack.command = 20;
	attack.order = 3;
	attack.hasPlace = true;
	attack.x = 7.f;
	attack.z = 8.f;
	log.Command(5000, attack, true);
	attack.unitId = 5;
	attack.x = 70.f;
	log.Command(5000, attack, true);
	log.Flush();
	EXPECT(log.Of(5, 5000).x == 7.f && log.Of(5, 5000).group == log.Of(4, 5000).group);
	// many groups at once: joining one in the middle keeps every other
	OrderLog crowded;
	for (int unit = 0; unit < 50; ++unit) {
		crowded.Command(10 + unit * 10, Move(1000 + unit, 0.f, 0.f), true);
	}
	crowded.Command(700, Move(1020, 0.f, 0.f), true);
	crowded.Command(710, Move(1000, 0.f, 0.f), true);
	crowded.Flush();
	EXPECT(crowded.Steps() == 52 && crowded.Of(1020, 700).group == 20 && crowded.Of(1000, 710).group == 0);
	EXPECT(crowded.Of(1049, 700).group == 49);
	// two gestures in a frame become steps in the order they were sent: the later one
	// is the units' current order, whatever its command's id
	OrderLog ordered;
	GivenCommand halt;
	halt.unitId = 77;
	halt.command = 0;
	halt.order = 6;
	ordered.Command(50, Move(77, 1.f, 1.f), true);
	ordered.Command(50, halt, true);
	ordered.Flush();
	EXPECT(ordered.Of(77, 50).order == 6);
	EXPECT(KeptGroups({5, -1, 5, 9, 2}) == (std::vector<int>{0, -1, 0, 1, 2}));
	std::vector<int> many;
	for (int group = 0; group < 20; ++group) {
		many.push_back(group);
	}
	EXPECT(KeptGroups(many)[15] == 15 && KeptGroups(many)[16] == -1);
}

void TestMemory()
{
	EnemyMemory memory;
	memory.Seen(1, 100, 10.f, 20.f, 7, true);
	memory.Seen(2, 100, 50.f, 50.f, -1, true);
	memory.Seen(3, 100, 500.f, 500.f, 9, false);
	memory.Present(std::set<int>{1, 2, 3}, 100);
	EXPECT(memory.At(100).empty());
	memory.Present(std::set<int>{3}, 160);
	memory.Present(std::set<int>{}, 170);
	auto found = memory.At(200);
	EXPECT(found.size() == 3);
	// the units come by id, whatever order the memory took them in
	EnemyMemory reversed;
	for (const int unitId : {1, 2, 3}) {
		reversed.Seen(unitId, 100, 10.f, 20.f, 7, true);
	}
	reversed.Present(std::set<int>{}, 110);
	const auto ordered = reversed.At(200);
	EXPECT(ordered.size() == 3 && ordered[0].unitId == 1 && ordered[1].unitId == 2 && ordered[2].unitId == 3);
	for (const auto& enemy : found) {
		if (enemy.unitId == 1) EXPECT(enemy.defId == 7 && enemy.until == 160 && enemy.x == 10.f);
		if (enemy.unitId == 2) EXPECT(enemy.defId == -1 && enemy.moves);
		if (enemy.unitId == 3) EXPECT(enemy.until == 170 && !enemy.moves);
	}
	// a contact the team sees with less than no health, a crashing aircraft, is
	// in sight by its owner and keeps its type once it leaves before a snapshot
	EnemyMemory crashing;
	crashing.Seen(5, 100, 10.f, 20.f, 7, true);
	crashing.Present(std::set<int>{}, 105);
	const auto fallen = crashing.At(200);
	EXPECT(fallen.size() == 1 && fallen[0].defId == 7);
	// a blip on radar the team then sees is Gaia's, a ruin, or a unit that became
	// the team's or an ally's: forgotten, not remembered as an enemy
	EnemyMemory blips;
	blips.Seen(6, 100, 10.f, 20.f, -1, true);
	blips.Seen(8, 100, 30.f, 20.f, 9, false);
	blips.Forget(6);
	blips.Forget(8);
	blips.Present(std::set<int>{}, 120);
	EXPECT(blips.At(200).empty() && blips.Size() == 0);
	// an enemy the team saw destroyed is gone: a mobile unit and a structure, in
	// sight or remembered; one that left sight alive stays remembered
	EnemyMemory killed;
	killed.Seen(1, 100, 10.f, 20.f, 7, true);
	killed.Seen(2, 100, 50.f, 50.f, 9, false);
	killed.Seen(3, 100, 90.f, 90.f, 7, true);
	killed.Seen(4, 100, 70.f, 70.f, -1, true);
	killed.Present(std::set<int>{1, 2, 4}, 130);
	killed.Destroyed(1, 140);
	killed.Destroyed(2, 140);
	killed.Destroyed(4, 140);
	EnemyMemory::Remembered where;
	EXPECT(!killed.Find(1, where) && killed.Find(3, where) && killed.Dying(1, 140) && !killed.Dying(3, 140));
	// the engine lists a destroyed unit for a frame or more: the next snapshot
	// and a late event must not bring it back
	killed.Seen(1, 150, 10.f, 20.f, -1, true);
	killed.Seen(2, 150, 50.f, 50.f, -1, true);
	killed.Present(std::set<int>{1, 2}, 150);
	// 4, no longer listed, stays dead for its window too
	EXPECT(killed.Dying(1, 150) && killed.Dying(2, 150) && killed.Dying(4, 150));
	killed.Present(std::set<int>{}, 160);
	found = killed.At(200);
	EXPECT(found.size() == 1 && found[0].unitId == 3 && found[0].until == 130);
	// out of sight and radar while its death script runs, it comes back still dead
	killed.Seen(1, 170, 10.f, 20.f, 7, true);
	killed.Present(std::set<int>{1}, 170);
	EXPECT(killed.Dying(1, 170) && !killed.Find(1, where));
	// after its window a unit under its id is another, seen as any other: the engine
	// frees a destroyed unit's id no sooner
	const int later = 140 + army::DYING_FRAMES + 1;
	EXPECT(!killed.Dying(1, later));
	killed.Seen(1, later, 30.f, 40.f, 7, true);
	killed.Present(std::set<int>{}, later + 30);
	EXPECT(killed.At(later + 60).size() == 2);
	// one the game stopped listing before the engine told of its end, as an
	// aircraft that crashes, is forgotten when it is told
	killed.Destroyed(3, later + 35);
	EXPECT(!killed.Find(3, where));
	killed.Present(std::set<int>{}, later + 40);
	EXPECT(killed.At(later + 60).size() == 1 && killed.At(later + 60)[0].unitId == 1);
	// an id the engine lists at every snapshot, a new unit having taken it, is
	// left out for DYING_FRAMES at most: after that it is seen as any other
	EnemyMemory reused;
	reused.Seen(9, 1000, 10.f, 10.f, 7, false);
	reused.Destroyed(9, 1010);
	for (int frame = 1030; frame <= 1010 + army::DYING_FRAMES; frame += 30) {
		reused.Seen(9, frame, 60.f, 60.f, 9, false);
		reused.Present(std::set<int>{9}, frame);
		EXPECT(reused.Dying(9, frame) && !reused.Find(9, where));
	}
	const int after = 1010 + army::DYING_FRAMES + 1;
	EXPECT(!reused.Dying(9, after));
	reused.Seen(9, after, 60.f, 60.f, 9, false);
	EXPECT(reused.Find(9, where) && where.x == 60.f);
	reused.Present(std::set<int>{9}, after);
	reused.Present(std::set<int>{}, after + 30);
	found = reused.At(after + 60);
	EXPECT(found.size() == 1 && found[0].unitId == 9 && found[0].until == after + 30);
	// mobile units are forgotten after two minutes, structures are not
	found = memory.At(160 + army::REMEMBER_MOBILE + 1);
	EXPECT(found.size() == 1 && found[0].unitId == 3);
	// a structure out of sight long enough whose place the team sees is gone; one
	// that left sight since, a mobile unit and one whose place it does not see stay
	EnemyMemory gone;
	gone.Seen(1, 100, 10.f, 20.f, 7, true);
	gone.Seen(3, 100, 500.f, 500.f, 9, false);
	gone.Seen(4, 100, 900.f, 900.f, 9, false);
	gone.Seen(5, 100, 500.f, 600.f, 9, false);
	gone.Present(std::set<int>{5}, 160);
	gone.Present(std::set<int>{}, 400);
	int asked = 0;
	const auto sees = [&](float x, float) {
		++asked;
		return x == 500.f;
	};
	gone.ForgetGone(159, sees);  // 3 left sight at 160: a frame short
	EXPECT(asked == 0 && gone.At(450).size() == 4);
	gone.ForgetGone(160, sees);
	found = gone.At(450);
	EXPECT(asked == 2 && found.size() == 3);
	for (const auto& enemy : found) {
		EXPECT(enemy.unitId != 3);
	}
	gone.ForgetGone(400, sees);  // 5 left at 400, and its place is in sight
	EXPECT(asked == 4 && gone.At(450).size() == 2);
	// seen again: no longer remembered
	memory.Seen(3, 9000, 500.f, 500.f, 9, false);
	EXPECT(memory.At(9000).empty());
}

void TestTypeFollowsContact()
{
	const auto remembered = [](EnemyMemory& memory, int unitId, int frame) {
		for (const EnemyMemory::Remembered& enemy : memory.At(frame)) {
			if (enemy.unitId == unitId) {
				return enemy;
			}
		}
		return EnemyMemory::Remembered{};
	};
	// a tank seen, then on radar only with contact unbroken: the engine still gives
	// its type, and the memory keeps the type the last contact had
	EnemyMemory memory;
	memory.Seen(4, 100, 10.f, 20.f, 7, true);
	memory.Seen(4, 130, 40.f, 20.f, 7, true);
	memory.Present(std::set<int>{4}, 130);
	memory.Present(std::set<int>{}, 160);
	EXPECT(remembered(memory, 4, 190).defId == 7);
	// contact broken, then the tank back on radar: a blip, as the engine shows it,
	// before and after its place is forgotten
	memory.Seen(4, 200, 60.f, 20.f, -1, true);
	memory.Present(std::set<int>{4}, 200);
	memory.Present(std::set<int>{}, 230);
	const EnemyMemory::Remembered blip = remembered(memory, 4, 260);
	EXPECT(blip.unitId == 4 && blip.defId == -1 && blip.moves && blip.x == 60.f);
	const int forgotten = 230 + army::REMEMBER_MOBILE + 1;
	EXPECT(memory.At(forgotten).empty());
	memory.Seen(4, forgotten + 30, 300.f, 400.f, -1, true);
	memory.Present(std::set<int>{4}, forgotten + 30);
	memory.Present(std::set<int>{}, forgotten + 60);
	const EnemyMemory::Remembered tank = remembered(memory, 4, forgotten + 90);
	EXPECT(tank.unitId == 4 && tank.defId == -1 && tank.moves && tank.x == 300.f);
	// a structure on radar again after contact broke keeps the type it was seen with,
	// as its ghost: while remembered, and after its place was forgotten
	memory.Seen(5, 100, 500.f, 500.f, 9, false);
	memory.SeenUnderWater(5, true);
	memory.Present(std::set<int>{5}, 100);
	memory.Present(std::set<int>{}, 130);
	memory.Seen(5, 160, 500.f, 500.f, -1, true);
	memory.Present(std::set<int>{5}, 160);
	memory.Present(std::set<int>{}, 190);
	const EnemyMemory::Remembered ghost = remembered(memory, 5, 200);
	EXPECT(ghost.unitId == 5 && ghost.defId == 9 && !ghost.moves && ghost.underWater);
	memory.ForgetGone(190, [](float, float) { return true; });
	EXPECT(remembered(memory, 5, 200).unitId == -1);
	memory.Seen(5, 300, 500.f, 500.f, -1, true);
	memory.Present(std::set<int>{5}, 300);
	memory.Present(std::set<int>{}, 330);
	const EnemyMemory::Remembered tower = remembered(memory, 5, 360);
	EXPECT(tower.unitId == 5 && tower.defId == 9 && !tower.moves && tower.underWater);
	// a unit seen destroyed or no longer an enemy leaves no type to a later blip
	memory.Destroyed(4, forgotten + 120);
	memory.Forget(5);
	const int later = forgotten + 120 + army::DYING_FRAMES + 1;
	for (const int unitId : {4, 5}) {
		memory.Seen(unitId, later, 50.f, 50.f, -1, true);
	}
	memory.Present(std::set<int>{4, 5}, later);
	memory.Present(std::set<int>{}, later + 30);
	for (const int unitId : {4, 5}) {
		const EnemyMemory::Remembered gone = remembered(memory, unitId, later + 60);
		EXPECT(gone.unitId == unitId && gone.defId == -1 && gone.moves);
	}
	// a structure the team then sees as a mobile unit leaves no ghost behind
	memory.Seen(6, 100, 10.f, 10.f, 7, false);
	memory.Seen(6, 130, 10.f, 10.f, 8, true);
	memory.Present(std::set<int>{6}, 130);
	memory.Present(std::set<int>{}, 160);
	EXPECT(remembered(memory, 6, 190).defId == 8);
	memory.Seen(6, 200, 70.f, 70.f, -1, true);
	memory.Present(std::set<int>{6}, 200);
	memory.Present(std::set<int>{}, 230);
	const EnemyMemory::Remembered untyped = remembered(memory, 6, 260);
	EXPECT(untyped.unitId == 6 && untyped.defId == -1 && untyped.moves);
	// a structure seen destroyed leaves no ghost to a later blip under its id
	memory.Seen(7, 100, 90.f, 90.f, 9, false);
	memory.Present(std::set<int>{7}, 100);
	memory.Destroyed(7, 110);
	const int reused = 110 + army::DYING_FRAMES + 1;
	memory.Seen(7, reused, 90.f, 90.f, -1, true);
	memory.Present(std::set<int>{7}, reused);
	memory.Present(std::set<int>{}, reused + 30);
	const EnemyMemory::Remembered newcomer = remembered(memory, 7, reused + 60);
	EXPECT(newcomer.unitId == 7 && newcomer.defId == -1 && newcomer.moves);
}

void TestForgottenComeByUnit()
{
	EnemyMemory memory;
	for (const int unitId : {9, 3, 7, 12, 1}) {
		memory.Seen(unitId, 100, 10.f * unitId, 10.f, 9, false);
	}
	memory.Present(std::set<int>{}, 110);
	std::vector<EnemyMemory::Remembered> forgotten;
	memory.ForgetGone(110, [](float, float) { return true; }, &forgotten);
	std::vector<int> order;
	for (const EnemyMemory::Remembered& gone : forgotten) {
		order.push_back(gone.unitId);
	}
	EXPECT(order == (std::vector<int>{1, 3, 7, 9, 12}));
}

void TestEntities()
{
	ArmyEntities entities;
	ArmyEntities::ArmyUnit closest;
	closest.id = 11;
	closest.type = 3;
	closest.x = 100.4f;
	closest.z = -0.5f;
	closest.health = 80;
	closest.order.order = 0;
	closest.order.x = 300.f;
	closest.order.z = 0.f;
	closest.order.frame = 1000 - 45;  // 1.5 s before: rounds to 2
	closest.order.group = 42;
	ArmyEntities::ArmyUnit distant = closest;
	distant.id = 12;
	distant.x = 900.f;
	distant.order = CurrentOrder();
	ArmyEntities::ArmyUnit other = closest;
	other.id = 13;
	other.x = 500.f;
	other.order.group = 7;
	entities.army = {distant, closest, other};
	ArmyEntities::Enemy radar;
	radar.id = 50;
	radar.type = 99;
	radar.x = 40.f;
	entities.enemies = {radar};
	ArmyEntities::Hurt hurt;
	hurt.id = 60;
	hurt.unitClass = 4;
	hurt.ageFrames = 75;  // 2.5 s: rounds to 2
	hurt.lost = true;
	entities.hurt = {hurt};
	ArmyEntities::Remembered remembered;
	remembered.id = 70;
	remembered.ageFrames = 600;  // 20 s, in units of 4 s
	remembered.moves = false;
	entities.remembered = {remembered};
	ArmyInputs inputs;
	ArmySlots slots;
	FillArmyEntities(inputs, slots, entities.army[1].x - 100.4f, 0.f, entities, 1000);
	EXPECT(inputs.counts[army::GROUP_ARMY] == 3 && slots.ids[army::GROUP_ARMY] == (std::vector<int>{11, 13, 12}));
	EXPECT(inputs.armyDx[0] == 100 && inputs.armyDz[0] == 0 && inputs.armyHealth[0] == 80);
	EXPECT(inputs.armyOrder[0] == 0 && inputs.armyOrderDx[0] == 300 && inputs.armyOrderAge[0] == 2);
	EXPECT(inputs.armyGroup[0] == 0 && inputs.armyGroup[1] == 1 && inputs.armyGroup[2] == -1);
	EXPECT(inputs.armyOrder[2] == -1 && inputs.armyOrderDx[2] == 0 && inputs.armyOrderAge[2] == 255);
	EXPECT(inputs.enemiesFlags[0] == army::MOVES && inputs.enemiesHealth[0] == army::HEALTH_UNKNOWN);
	EXPECT(inputs.hurtAge[0] == 2 && inputs.hurtFlags[0] == army::LOST && inputs.hurtClass[0] == 4);
	EXPECT(inputs.rememberedAge[0] == 5 && inputs.rememberedFlags[0] == 0);
	EXPECT(inputs.counts[army::GROUP_ALLIES] == 0);
	EXPECT(army::Byte(2.5) == 2 && army::Byte(3.5) == 4 && army::Byte(300.0) == 255 && army::Byte(-1.0) == 0);
}

void TestReactions()
{
	ThreatReactions reactions;
	std::string error;
	const std::string text = R"({"reactions": {"front": {
		"30-40": {"low": 30, "high": 40, "quantiles": [1.0, 2.0, 4.0, 8.0]},
		"40 and up": {"low": 40, "high": null, "quantiles": [0.5]}},
		"economy": {"30-40": {"low": 30, "high": 40, "quantiles": []}}}})";
	EXPECT(reactions.Read(text, 35.0, error));
	EXPECT(reactions.Band() == "30-40");
	EXPECT(reactions.Draw(army::FRONT, 0.0) == 30 && reactions.Draw(army::FRONT, 0.99) == 240);
	EXPECT(reactions.Draw(army::FRONT, 0.5) == 120);
	EXPECT(reactions.Draw(army::ECONOMY, 0.5) == 0 && reactions.Draw(army::SIGHTED, 0.5) == 0);
	ThreatReactions strong;
	EXPECT(strong.Read(text, 45.0, error) && strong.Draw(army::FRONT, 0.9) == 15);
	EXPECT(!strong.Read("{not json", 45.0, error) && !error.empty());
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc > 1) {
		TestLossExamples(argv[1]);
	}
	TestThreats();
	TestKinds();
	TestHurt();
	EXPECT(EnemyHit({.attackerNamed = true, .weaponDefId = 5}));
	EXPECT(EnemyHit({.weaponDefId = 5}));  // an enemy the team cannot see: the export names it
	EXPECT(!EnemyHit({.attackerNamed = true, .attackerAlly = true, .weaponDefId = 5}));
	EXPECT(!EnemyHit({.weaponDefId = 7, .explosion = true}));  // no enemy the export names
	EXPECT(!EnemyHit({.weaponDefId = -8}));
	TestOrders();
	TestMemory();
	TestTypeFollowsContact();
	TestForgottenComeByUnit();
	TestEntities();
	TestReactions();
	if (failures > 0) {
		std::fprintf(stderr, "test_army_state: %d checks failed\n", failures);
		return 1;
	}
	std::printf("test_army_state: all passed\n");
	return 0;
}
