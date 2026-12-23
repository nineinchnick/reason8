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

}  // namespace

int main()
{
	TestDestroyedStaysOutOfSight();
	TestADestroyedUnitPostsNoSighting();
	TestACapturedUnitLeavesTheEnemy();
	TestACapturedCommanderIsForgotten();
	TestTheLookAtFriendsClosesAnAllysGain();
	TestAnEarlyReplacementGetsItsStretch();
	TestASecondEntryClosesTheFirst();
	TestAListingKeepsTheRecordAnEarlierFrameNeeds();
	TestADestroyedUnitsPlaceGoes();
	TestAGainKeepsTheRecordOfDestruction();
	TestPlaceFromBeforeACaptureIsForgotten();
	TestAPlaceFromAnEarlierContactIsNotUsed();
	TestAPlaceFromTheLatestContactIsUsed();
	TestWhere();
	if (failures > 0) {
		std::fprintf(stderr, "test_enemy_sightings: %d checks failed\n", failures);
		return 1;
	}
	std::printf("test_enemy_sightings: all passed\n");
	return 0;
}
