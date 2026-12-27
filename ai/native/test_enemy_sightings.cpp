/* Tests of EnemySightings.h: what the general's team keeps of the enemy units
 * it saw, driven with the calls the controller makes for the engine's events
 * and listings, in the order the engine sends them. Every way in and out of
 * the record is one of these calls. ai/native/test.sh builds and runs it.
 *
 * GPL-2.0-or-later. */

#include "EnemySightings.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace reason8;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_enemy_sightings.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

constexpr int COMMANDER = 5;
constexpr int TANK = 9;

/* The controller's look at what the engine shows in sight at `frame`
 * (EndUnshownSight): the units whose sight ends there. */
std::vector<int> LookAt(EnemySightings& sight, const std::set<int>& shownInSight, int frame)
{
	return sight.Unshown([&shownInSight](int unitId) { return shownInSight.contains(unitId); }, frame);
}

bool IsOpen(const EnemySightings::Stretch& stretch)
{
	return stretch.until == std::numeric_limits<int>::max();
}

/* The engine can tell a unit the team saw destroyed leaving sight and coming
 * into it again while its death script runs. The controller ends its stretch
 * of sight at the destruction (EnemyDestroyed: Gone); the second coming into
 * sight opens no stretch and brings no commander back. */
void TestDestroyedStaysOutOfSight()
{
	EnemySightings sight;
	EXPECT(sight.Entered(COMMANDER, 100, 1000.f, 2000.f, 3, true));
	sight.Gone(COMMANDER, 400, Departure::destroyed);
	sight.Left(COMMANDER, 405);  // the engine's leaving sight
	EXPECT(!sight.Entered(COMMANDER, 410, 1100.f, 2100.f, 3, true));
	const auto& stretches = sight.Stretches()[COMMANDER];
	EXPECT(stretches.size() == 1);
	EXPECT(stretches.front().from == 100 && stretches.front().until == 400);
	EXPECT(!sight.Commanders().contains(COMMANDER));
	EXPECT(sight.Admitted({COMMANDER}, 410).empty());

	// a new unit under the dead one's id, after the window
	EXPECT(sight.Entered(COMMANDER, 400 + DYING_FRAMES + 1, 3000.f, 3000.f, 3, true));
	EXPECT(sight.Stretches()[COMMANDER].size() == 2);
	EXPECT(sight.Commanders().contains(COMMANDER));
}

/* The engine looks at who sees a unit once a frame, before most weapons hit, and
 * tells a destruction only to a team that has the unit in sight or on radar then
 * (CEngineOutHandler::UnitDestroyed). A commander that leaves both in the frame
 * it is destroyed in is told as leaving sight and no more, so to the team it
 * lives where it was last seen, as one that got away does. The training's queries
 * read the same from the export (08_knowledge.sql's commander_ends). */
void TestACommanderDestroyedUntoldIsRemembered()
{
	EnemySightings sight;
	EXPECT(sight.Entered(COMMANDER, 40114, 5119.f, 8814.f, 3, true));
	sight.Placed(COMMANDER, {.frame = 40530, .x = 5059.f, .z = 8659.f});
	sight.Left(COMMANDER, 40546);  // EnemySight; no EnemyDestroyed follows
	const EnemySightings::Commander& commander = sight.Commanders().at(COMMANDER);
	EXPECT(!commander.inSight && commander.lastSeen == 40546);
	EXPECT(commander.x == 5059.f && commander.z == 8659.f);
}

/* A destruction the engine told ends a commander the team had in sight up to
 * the frame before at least: also one that came into sight again in that very
 * frame, and one that left sight in it or the frame before and was on radar. One
 * long on radar only is a blip that is gone: where the commander is, the team
 * knows from its last sight of it. */
void TestACommanderDestroyedToldIsForgottenWhenSeenJustBefore()
{
	constexpr int DESTROYED = 54436;
	const auto rememberedAfter = [](std::optional<int> left, std::optional<int> enteredAgain) {
		EnemySightings sight;
		EXPECT(sight.Entered(COMMANDER, 53000, 4671.f, 6529.f, 3, true));
		if (left) {
			sight.Left(COMMANDER, *left);
		}
		if (enteredAgain) {
			EXPECT(sight.Entered(COMMANDER, *enteredAgain, 4711.f, 6446.f, 3, true));
		}
		sight.Gone(COMMANDER, DESTROYED, Departure::destroyed);
		return sight.Commanders().contains(COMMANDER);
	};
	EXPECT(!rememberedAfter(std::nullopt, std::nullopt));
	EXPECT(!rememberedAfter(DESTROYED - 150, DESTROYED));
	EXPECT(!rememberedAfter(DESTROYED, std::nullopt));
	EXPECT(!rememberedAfter(DESTROYED - 1, std::nullopt));
	EXPECT(rememberedAfter(DESTROYED - 2, std::nullopt));
}

/* An army unit self-destructs in sight and keeps positive health during its
 * death script; the engine still lists it, in a cell no sighting has seen.
 * The periodic look for sightings reads the admitted listing and asks
 * CountSighting: neither takes it, nor a place of a line or snapshot. */
void TestADestroyedUnitPostsNoSighting()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	sight.Gone(TANK, 300, Departure::destroyed);
	EXPECT(sight.Admitted({TANK, TANK + 1}, 330) == std::vector<int>{TANK + 1});
	EXPECT(!sight.CountSighting(TANK, 330));
	sight.Placed(TANK, {.frame = 330, .x = 4000.f, .z = 4000.f});
	const EnemyMemory::Remembered remembered{TANK, 7, 500.f, 500.f, 330, true};
	EXPECT(sight.Where(remembered).x == 500.f);
	EXPECT(sight.CountSighting(TANK + 1, 330));
}

/* The team captures an enemy tank in sight, and the engine tells no leaving
 * sight. Its stretch ends at the capture and what was seen before stays: the
 * enemy army of a moment before the capture still has it, after it not. It
 * is refused while the team owns it. Given back and seen again, it has a new
 * stretch and stands where it is seen, not where it stood before. */
void TestACapturedUnitLeavesTheEnemy()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	EXPECT(sight.CountSighting(TANK, 100));
	sight.Placed(TANK, {.frame = 120, .x = 520.f, .z = 510.f});

	sight.Gone(TANK, 500, Departure::friendly);  // UnitChanged RECEIVED
	EXPECT(!sight.InSight(TANK));
	const auto& stretches = sight.Stretches()[TANK];
	EXPECT(stretches.size() == 1 && stretches.front().from == 100 && stretches.front().until == 500);
	EXPECT(sight.Admitted({TANK}, 600).empty());
	EXPECT(!sight.Entered(TANK, 600, 520.f, 510.f, 7, false));
	EXPECT(!sight.CountSighting(TANK, 600));

	sight.Disowned(TANK);  // given away again: UnitChanged GIVEN_AWAY
	// refused while the team's: the look enters it if it is still in sight
	EXPECT(sight.Readmitted(900) == std::vector<int>{TANK});
	EXPECT(sight.Entered(TANK, 900, 2000.f, 2400.f, 7, false));
	EXPECT(sight.Readmitted(901).empty());
	EXPECT(sight.Stretches()[TANK].size() == 2 && sight.Stretches()[TANK].back().from == 900);
	EXPECT(sight.CountSighting(TANK, 900));
	const EnemyMemory::Remembered remembered{TANK, 7, 2000.f, 2400.f, 930, true};
	EXPECT(sight.Where(remembered).x == 2000.f && sight.Where(remembered).frame == 930);
}

/* A captured commander is no enemy commander: one in sight, its age zero,
 * would have the general place the enemy there. */
void TestACapturedCommanderIsForgotten()
{
	EnemySightings sight;
	EXPECT(sight.Entered(COMMANDER, 100, 1000.f, 2000.f, 3, true));
	sight.Gone(COMMANDER, 200, Departure::friendly);
	EXPECT(!sight.Commanders().contains(COMMANDER));
}

/* An ally's gain the engine did not tell reaches the record through the look
 * at the friendly units (KnowFriends): it is Gone at the look, and the look
 * names it for the army's memory. A unit no longer friendly at a later look
 * is the enemy's again. */
void TestTheLookAtFriendsClosesAnAllysGain()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	sight.Placed(TANK, {.frame = 120, .x = 520.f, .z = 510.f});
	EXPECT(sight.Owned(std::vector<int>{40, TANK}, 150) == (std::vector<int>{40, TANK}));
	EXPECT(sight.Stretches()[TANK].back().until == 150);
	EXPECT(sight.Owned(std::vector<int>{40, TANK}, 180).empty());  // known: nothing to close
	const EnemyMemory::Remembered stale{TANK, 7, 2000.f, 2400.f, 930, true};
	EXPECT(sight.Where(stale).x == 2000.f);
	EXPECT(sight.Owned(std::vector<int>{40}, 210).empty());
	EXPECT(sight.Admits(TANK, 210));
}

/* A new unit takes the id of one destroyed in sight within the window and
 * stays in sight: Entered refuses it, and the engine tells its coming into
 * sight only once. When the window ends the look at the enemy in sight finds
 * it Readmitted and enters it then. */
void TestAnEarlyReplacementGetsItsStretch()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	sight.Gone(TANK, 300, Departure::destroyed);
	EXPECT(!sight.Entered(TANK, 320, 600.f, 600.f, 8, false));
	EXPECT(sight.Readmitted(300 + DYING_FRAMES).empty());
	EXPECT(sight.Readmitted(300 + DYING_FRAMES + 1) == std::vector<int>{TANK});
	EXPECT(sight.Entered(TANK, 300 + DYING_FRAMES + 1, 650.f, 650.f, 8, false));
	EXPECT(sight.InSight(TANK));
	EXPECT(sight.Readmitted(300 + DYING_FRAMES + 2).empty());

	// one that left sight while refused waits for the engine's next telling
	EXPECT(sight.Entered(TANK + 1, 100, 500.f, 500.f, 7, false));
	sight.Gone(TANK + 1, 300, Departure::destroyed);
	EXPECT(!sight.Entered(TANK + 1, 320, 600.f, 600.f, 8, false));
	sight.Left(TANK + 1, 330);
	EXPECT(sight.Readmitted(300 + DYING_FRAMES + 1).empty());
}

/* An enemy given from one enemy team to another in sight comes into sight
 * again without leaving it: one stretch is open at a time, so a capture or a
 * destruction afterwards leaves none open, and the army a moment ago has the
 * unit once. */
void TestASecondEntryClosesTheFirst()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	EXPECT(sight.Entered(TANK, 200, 520.f, 510.f, 7, false));  // no leave between
	const auto open = [&sight] {
		const auto& stretches = sight.Stretches()[TANK];
		return std::ranges::count_if(stretches, [](const EnemySightings::Stretch& stretch) {
			return stretch.until == std::numeric_limits<int>::max();
		});
	};
	EXPECT(open() == 1);
	EXPECT(sight.Stretches()[TANK].front().until == 200);
	sight.Gone(TANK, 300, Departure::friendly);
	EXPECT(open() == 0);
	EXPECT(sight.Stretches()[TANK].size() == 2 && sight.Stretches()[TANK].back().until == 300);

	EXPECT(sight.Entered(TANK + 1, 100, 500.f, 500.f, 7, false));
	EXPECT(sight.Entered(TANK + 1, 200, 520.f, 510.f, 7, false));
	sight.Gone(TANK + 1, 300, Departure::destroyed);
	const auto& destroyed = sight.Stretches()[TANK + 1];
	EXPECT(std::ranges::none_of(destroyed, [](const EnemySightings::Stretch& stretch) {
		return stretch.until == std::numeric_limits<int>::max();
	}));
}

/* What the team read of an enemy counts from its latest entry into sight. */
void TestSightBeginsAnewWithEachEntry()
{
	EnemySightings sight;
	EXPECT(!sight.InSightSince(TANK).has_value());
	EXPECT(sight.Entered(TANK, 100, 1.f, 2.f, 3, false));
	EXPECT(sight.InSightSince(TANK) == 100);
	sight.Left(TANK, 160);
	EXPECT(!sight.InSightSince(TANK).has_value());
	EXPECT(sight.Entered(TANK, 200, 1.f, 2.f, 3, false));
	EXPECT(sight.InSightSince(TANK) == 200);
	EXPECT(sight.Entered(TANK, 230, 1.f, 2.f, 3, false));  // given to another enemy while in sight
	EXPECT(sight.InSightSince(TANK) == 230);
	sight.Gone(TANK, 260, Departure::destroyed);
	EXPECT(!sight.InSightSince(TANK).has_value());
}

/* Coming into sight and changing hands between two enemies in sight are the
 * same to the view: the enemy is where it was then until its next position
 * line, and no line from before counts. */
void TestAnEnemyIsWhereItCameIntoSightUntilItsNextLine()
{
	EnemySightings sight;
	control::PositionLog positions;
	const auto isAt = [&](int stateFrame, float x, float z) {
		const auto place = sight.PlaceInSight(TANK, stateFrame, positions);
		return place.has_value() && place->x == x && place->z == z;
	};
	EXPECT(sight.Entered(TANK, 100, 1.f, 2.f, 3, false));
	EXPECT(isAt(105, 1.f, 2.f));
	positions.Add(TANK, 120, 10.f, 20.f);
	EXPECT(isAt(119, 1.f, 2.f) && isAt(120, 10.f, 20.f) && isAt(125, 10.f, 20.f));

	EXPECT(sight.Entered(TANK, 130, 12.f, 22.f, 3, false));  // given to another enemy
	EXPECT(isAt(140, 12.f, 22.f));
	positions.Add(TANK, 150, 30.f, 40.f);
	EXPECT(isAt(149, 12.f, 22.f) && isAt(150, 30.f, 40.f));

	sight.Left(TANK, 160);
	EXPECT(sight.Entered(TANK, 170, 50.f, 60.f, 3, false));  // back in sight, its lines kept
	EXPECT(isAt(175, 50.f, 60.f));

	EXPECT(sight.Entered(TANK, 180, 55.f, 65.f, 3, false));
	positions.Add(TANK, 180, 56.f, 66.f);  // a line of the very frame counts
	EXPECT(isAt(180, 56.f, 66.f));
}

/* The engine tells no coming into sight for a unit built in it. */
void TestAnEnemyBuiltInSightHasThePlacesOfItsLinesOnly()
{
	const EnemySightings sight;
	control::PositionLog positions;
	EXPECT(!sight.PlaceInSight(TANK, 95, positions).has_value());
	positions.Add(TANK, 90, 5.f, 6.f);
	EXPECT(!sight.PlaceInSight(TANK, 89, positions).has_value());
	const auto place = sight.PlaceInSight(TANK, 95, positions);
	EXPECT(place.has_value() && place->frame == 90 && place->x == 5.f && place->z == 6.f);
}

/* The controller lists the enemy at the engine's frame and asks the rest at
 * the state frame, one earlier. A listing at 331 must not drop the record of
 * a unit destroyed at 30 that the look at 330 still needs. */
void TestAListingKeepsTheRecordAnEarlierFrameNeeds()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 10, 500.f, 500.f, 7, false));
	sight.Gone(TANK, 30, Departure::destroyed);
	EXPECT(!sight.Entered(TANK, 40, 600.f, 600.f, 8, false));
	EXPECT(sight.Admitted({TANK}, 30 + DYING_FRAMES + 1) == std::vector<int>{TANK});
	EXPECT(sight.Readmitted(30 + DYING_FRAMES).empty());
	EXPECT(!sight.Admits(TANK, 30 + DYING_FRAMES));
}

/* A unit placed before it was destroyed has no place after: the general's view
 * of it is where the memory has it. */
void TestADestroyedUnitsPlaceGoes()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	sight.Placed(TANK, {.frame = 250, .x = 4000.f, .z = 4100.f});
	sight.Gone(TANK, 300, Departure::destroyed);
	const EnemyMemory::Remembered remembered{TANK, 7, 500.f, 500.f, 290, true};
	EXPECT(sight.Where(remembered).x == 500.f);
}

/* A unit the team saw destroyed whose id the team or an ally then holds keeps
 * its record of destruction: when the id leaves them within the window, it is
 * still refused. */
void TestAGainKeepsTheRecordOfDestruction()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	sight.Gone(TANK, 300, Departure::destroyed);
	EXPECT(sight.Owned(std::vector<int>{TANK}, 310) == std::vector<int>{TANK});
	EXPECT(sight.Owned(std::vector<int>{}, 320).empty());
	EXPECT(!sight.Admits(TANK, 330));
	EXPECT(!sight.Entered(TANK, 330, 600.f, 600.f, 7, false));
}

/* An enemy the export placed at A is taken by the team, given back, and seen
 * briefly at B with no line or snapshot between: the general places it at B,
 * where the memory saw it, not at A from before it changed hands. */
void TestPlaceFromBeforeACaptureIsForgotten()
{
	EnemyMemory memory;
	EnemySightings sight;
	memory.Seen(TANK, 100, 500.f, 500.f, 7, true);
	memory.Present(std::set<int>{TANK}, 100);
	sight.Placed(TANK, {.frame = 120, .x = 520.f, .z = 510.f});

	memory.Forget(TANK);  // received: ArmyForgetEnemy
	sight.Gone(TANK, 500, Departure::friendly);
	sight.Disowned(TANK);

	memory.Seen(TANK, 900, 2000.f, 2400.f, 7, true);  // given back, then in sight
	memory.Present(std::set<int>{TANK}, 900);
	memory.Present(std::set<int>{}, 930);
	const auto remembered = memory.At(960);
	EXPECT(remembered.size() == 1);
	if (remembered.size() != 1) {
		return;
	}
	const control::Sample place = sight.Where(remembered.front());
	EXPECT(place.x == 2000.f && place.z == 2400.f);
	EXPECT(place.frame == 930);
}

/* Radar alone is sampled every 5 s, so a contact can come and go between two
 * samples. The tank was sampled in an earlier contact far from there: it
 * stands where the memory saw it in the latest one. */
void TestAPlaceFromAnEarlierContactIsNotUsed()
{
	EnemyMemory memory;
	EnemySightings sight;
	memory.Seen(TANK, 100, 500.f, 600.f, -1, true);
	memory.Present(std::set<int>{TANK}, 150);
	sight.Placed(TANK, {.frame = 150, .x = 520.f, .z = 610.f});
	memory.Present(std::set<int>{}, 200);
	const auto first = memory.At(210);
	EXPECT(first.size() == 1);
	if (first.size() != 1) {
		return;
	}
	EXPECT(sight.Where(first.front()).x == 520.f);  // the first contact's own sample

	memory.Seen(TANK, 1010, 6800.f, 2400.f, -1, true);
	memory.Present(std::set<int>{}, 1040);
	const auto latest = memory.At(1050);
	EXPECT(latest.size() == 1);
	if (latest.size() != 1) {
		return;
	}
	const control::Sample place = sight.Where(latest.front());
	EXPECT(place.x == 6800.f && place.z == 2400.f);
	EXPECT(place.frame == 1040);
}

/* A place sampled in the latest contact holds, from the frame the contact
 * began on, and a tank on radar that then comes into sight is in the same
 * contact. */
void TestAPlaceFromTheLatestContactIsUsed()
{
	for (const int sampled : {1050, 1080}) {
		EnemyMemory memory;
		EnemySightings sight;
		memory.Seen(TANK, 100, 500.f, 600.f, -1, true);
		sight.Placed(TANK, {.frame = 150, .x = 520.f, .z = 610.f});
		memory.Present(std::set<int>{}, 200);

		memory.Seen(TANK, 1050, 6800.f, 2400.f, -1, true);  // on radar
		const auto sample = [&sight, sampled] { sight.Placed(TANK, {.frame = sampled, .x = 6850.f, .z = 2450.f}); };
		constexpr int IN_SIGHT = 1070;
		if (sampled < IN_SIGHT) {
			sample();
		}
		memory.Seen(TANK, IN_SIGHT, 6900.f, 2500.f, 7, true);
		if (sampled > IN_SIGHT) {
			sample();
		}
		memory.Present(std::set<int>{}, 1100);
		const auto remembered = memory.At(1110);
		EXPECT(remembered.size() == 1);
		if (remembered.size() != 1) {
			continue;
		}
		const control::Sample place = sight.Where(remembered.front());
		EXPECT(place.x == 6850.f && place.z == 2450.f);
		EXPECT(place.frame == sampled);
	}
}

/* A unit that moves stands where the export last placed it, when it placed
 * it before the unit went out of sight; a structure where the memory saw it.
 * A commander in sight is where the line places it. */
void TestWhere()
{
	EnemySightings sight;
	sight.Placed(TANK, {.frame = 900, .x = 2100.f, .z = 2300.f});
	EXPECT(sight.Where({TANK, 7, 2000.5f, 2400.7f, 930, true}).x == 2100.f);
	const control::Sample later = sight.Where({TANK, 7, 2000.5f, 2400.7f, 899, true});
	EXPECT(later.x == 2000.f && later.z == 2400.f);
	EXPECT(sight.Where({TANK, 7, 2000.5f, 2400.7f, 930, false}).x == 2000.f);
	EXPECT(sight.Entered(COMMANDER, 100, 1000.f, 2000.f, 3, true));
	sight.Placed(COMMANDER, {.frame = 120, .x = 1200.f, .z = 2100.f});
	EXPECT(sight.Commanders().at(COMMANDER).x == 1200.f);
}

/* An enemy gives a unit to another enemy in the frame it moved out of the
 * team's sight: the engine sets the unit's sight anew and tells the team
 * neither a leaving nor the change of hands. The unit lives, so all the team
 * saw of it stays: its stretch ends at the look that finds it shown no more,
 * the army of a moment ago still has it, and its place and its sighting are
 * those of that stretch. Seen again later, it has a second stretch. A unit the
 * engine still shows is left alone. */
void TestAUnitGivenAmongTheEnemyOutOfSightKeepsWhatWasSeen()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	EXPECT(sight.CountSighting(TANK, 100));
	sight.Placed(TANK, {.frame = 270, .x = 1500.f, .z = 1600.f});
	EXPECT(sight.Entered(TANK + 1, 150, 800.f, 800.f, 7, false));
	EXPECT(sight.Entered(COMMANDER, 160, 1000.f, 2000.f, 3, true));

	EXPECT(LookAt(sight, {TANK, TANK + 1, COMMANDER}, 299).empty());
	EXPECT(LookAt(sight, {TANK + 1}, 300) == (std::vector<int>{COMMANDER, TANK}));
	EXPECT(LookAt(sight, {TANK + 1}, 301).empty());  // ended once

	const auto& stretches = sight.Stretches()[TANK];
	EXPECT(stretches.size() == 1);
	EXPECT(stretches.front().from == 100 && stretches.front().until == 300);
	EXPECT(stretches.front().x == 500.f && stretches.front().defId == 7);
	const control::Sample place = sight.Where({TANK, 7, 1510.f, 1610.f, 300, true, false, 100});
	EXPECT(place.frame == 270 && place.x == 1500.f);
	EXPECT(sight.InSight(TANK + 1) && IsOpen(sight.Stretches()[TANK + 1].back()));
	const EnemySightings::Commander& commander = sight.Commanders().at(COMMANDER);
	EXPECT(!commander.inSight && commander.lastSeen == 300 && commander.x == 1000.f);

	EXPECT(sight.Entered(TANK, 900, 2500.f, 2600.f, 7, false));
	EXPECT(sight.CountSighting(TANK, 900));  // a new stretch, a new sighting
	EXPECT(stretches.size() == 2 && stretches.front().until == 300 && IsOpen(stretches.back()));
}

/* A unit that destroyed itself out of sight keeps its health, so nothing
 * tells it from a live one when it comes into sight while its death script
 * runs: it is entered. Its stretch ends when the engine deletes it, not at
 * the end of the game. */
void TestAnUntoldDeletionEndsTheStretch()
{
	EnemySightings sight;
	EXPECT(sight.Entered(TANK, 100, 500.f, 500.f, 7, false));
	EXPECT(LookAt(sight, {TANK}, 110).empty());
	EXPECT(LookAt(sight, {}, 130) == std::vector<int>{TANK});
	EXPECT(!sight.InSight(TANK));
	EXPECT(sight.Stretches()[TANK].size() == 1 && sight.Stretches()[TANK].front().until == 130);
}

/* A tank the team saw goes out of sight and radar at 27014 and is shot
 * there, untold. While its death script runs it comes into the team's sight
 * elsewhere, destroyed, and the engine deletes it at 27036. The controller and
 * the army's memory take no such contact (EnemyUnits.h's InSightDestroyed:
 * the event is dropped and the listing leaves the unit out), so the tank is
 * remembered where and when the team last saw it alive, with the place it
 * had then. Told of the contact, the memory would have it leave sight at
 * the deletion, at the place it was destroyed, since the earlier place is
 * from before that contact. */
void TestAContactWithADestroyedUnitMovesNoRememberedPlace()
{
	for (const bool contactTold : {false, true}) {
		EnemyMemory memory;
		EnemySightings sight;
		memory.Seen(TANK, 26000, 500.f, 600.f, 7, true);
		EXPECT(sight.Entered(TANK, 26000, 500.f, 600.f, 7, false));
		sight.Placed(TANK, {.frame = 26990, .x = 1500.f, .z = 1600.f});
		memory.Seen(TANK, 26990, 1500.f, 1600.f, 7, true);
		sight.Left(TANK, 27014);
		memory.Present(std::set<int>{}, 27014);

		if (contactTold) {
			memory.Seen(TANK, 27033, 9000.f, 9100.f, 7, true);
		}
		memory.Present(std::set<int>{}, 27036);  // the listing has it at no time

		const auto remembered = memory.At(27040);
		EXPECT(remembered.size() == 1);
		if (remembered.size() != 1) {
			continue;
		}
		const control::Sample place = sight.Where(remembered.front());
		if (contactTold) {
			EXPECT(remembered.front().until == 27036 && place.x == 9000.f && place.z == 9100.f);
			continue;
		}
		EXPECT(remembered.front().until == 27014 && remembered.front().from == 26000);
		EXPECT(place.frame == 26990 && place.x == 1500.f && place.z == 1600.f);
		EXPECT(sight.Stretches()[TANK].size() == 1 && sight.Stretches()[TANK].front().until == 27014);
	}
}

}  // namespace

int main()
{
	TestDestroyedStaysOutOfSight();
	TestACommanderDestroyedUntoldIsRemembered();
	TestACommanderDestroyedToldIsForgottenWhenSeenJustBefore();
	TestADestroyedUnitPostsNoSighting();
	TestACapturedUnitLeavesTheEnemy();
	TestACapturedCommanderIsForgotten();
	TestTheLookAtFriendsClosesAnAllysGain();
	TestAnEarlyReplacementGetsItsStretch();
	TestASecondEntryClosesTheFirst();
	TestSightBeginsAnewWithEachEntry();
	TestAnEnemyIsWhereItCameIntoSightUntilItsNextLine();
	TestAnEnemyBuiltInSightHasThePlacesOfItsLinesOnly();
	TestAListingKeepsTheRecordAnEarlierFrameNeeds();
	TestADestroyedUnitsPlaceGoes();
	TestAGainKeepsTheRecordOfDestruction();
	TestPlaceFromBeforeACaptureIsForgotten();
	TestAPlaceFromAnEarlierContactIsNotUsed();
	TestAPlaceFromTheLatestContactIsUsed();
	TestWhere();
	TestAUnitGivenAmongTheEnemyOutOfSightKeepsWhatWasSeen();
	TestAnUntoldDeletionEndsTheStretch();
	TestAContactWithADestroyedUnitMovesNoRememberedPlace();
	if (failures > 0) {
		std::fprintf(stderr, "test_enemy_sightings: %d checks failed\n", failures);
		return 1;
	}
	std::printf("test_enemy_sightings: all passed\n");
	return 0;
}
