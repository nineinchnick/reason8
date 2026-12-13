/* Tests of ControlInputs.h: the player army controller's inputs, against
 * values worked out by hand from tools/sql/army_clock, tools/sql/army_selection,
 * tools/army_map_data.py and reason8.army.orders. ai/native/test.sh compiles and
 * runs it before the library is built. `reason8 bot check --state` compares the
 * same inputs with the ones the SQL builds from a game's replay and state.
 *
 * GPL-2.0-or-later. */

#include "ControlInputs.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace reason8::control;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_army_control.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

bool Near(double a, double b)
{
	return std::fabs(a - b) <= 1e-5 * std::max(1.0, std::fabs(b));
}

Packet Move(int frame, int unitId, float x, float z, bool shift = false)
{
	Packet packet;
	packet.frame = frame;
	packet.unitId = unitId;
	packet.command = "MOVE";
	packet.options = shift ? 32 : 0;
	packet.shift = shift;
	packet.hasPoint = true;
	packet.x = x;
	packet.z = z;
	return packet;
}

void TestRoster()
{
	Roster roster;
	roster.Arrived(1, 7, 10, 100.f, 200.f, false);
	roster.Finished(1, 300);
	roster.Left(1, 600);
	// an event on an interval's first frame counts in the next interval
	roster.Arrived(2, 7, 12, 0.f, 0.f, false);
	RosterCounts at6 = roster.Counts(6);
	EXPECT(at6.arrivals == 0 && at6.unfinished == 0 && at6.sinceArrival == NO_FRAME);
	RosterCounts at12 = roster.Counts(12);
	EXPECT(at12.arrivals == 1 && at12.unfinished == 1 && at12.finished == 0 && at12.sinceArrival == 2);
	RosterCounts at18 = roster.Counts(18);
	EXPECT(at18.arrivals == 1 && at18.unfinished == 2 && at18.sinceArrival == 6);
	RosterCounts at306 = roster.Counts(306);
	EXPECT(at306.completions == 1 && at306.finished == 1 && at306.unfinished == 1 && at306.sinceCompletion == 6);
	RosterCounts at606 = roster.Counts(606);
	EXPECT(at606.departures == 1 && at606.finished == 0 && at606.unfinished == 1 && at606.sinceCompletion == 306);
	// a unit given to the team finished arrives ready, with no completion
	roster.Arrived(3, 7, 700, 0.f, 0.f, true);
	RosterCounts at702 = roster.Counts(702);
	EXPECT(at702.finished == 1 && at702.completions == 0 && at702.sinceCompletion == 402);
	// an id used again is a new life
	roster.Arrived(2, 8, 800, 5.f, 5.f, false);
	EXPECT(roster.Lives().size() == 4 && roster.Lives()[1].untilFrame == 800);
	EXPECT(roster.RecipientLife(2, 800) == &roster.Lives()[1]);
	EXPECT(roster.RecipientLife(2, 801) == &roster.Lives()[3]);
	EXPECT(roster.RecipientLife(1, 601) == nullptr);
}

void TestClock()
{
	Roster roster;
	for (int unit : {1, 2, 3}) {
		roster.Arrived(unit, 7, 10, 0.f, 0.f, false);
		roster.Finished(unit, 50);
	}
	History history;
	const RosterCounts counts = roster.Counts(96);
	std::array<float, CLOCK_INPUTS> empty = ClockInputs(96, 96, history, counts);
	EXPECT(Near(empty[0], 96. / 36000) && empty[17] == 1.f && empty[18] == 1.f && Near(empty[19], std::log1p(3.)));
	EXPECT(Near(empty[25], std::log1p(46.)) && empty[1] == 0.f);

	history.Add(Move(100, 2, 300.f, 0.f), roster);
	history.Add(Move(100, 1, 100.f, 0.f), roster);
	history.Add(Move(106, 1, 100.f, 0.f), roster);  // the same units, unqueued, within 6 frames: the same step
	history.Add(Move(106, 2, 300.f, 0.f), roster);
	history.Add(Move(200, 3, 900.f, 512.f), roster);
	history.Add(Move(200, 2, 700.f, 512.f), roster);
	history.CloseBefore(201, roster);
	const std::vector<Gesture>& gestures = history.Gestures();
	EXPECT(gestures.size() == 3);
	EXPECT(gestures[0].formation && gestures[0].units == std::vector<int>({1, 2}) && gestures[0].fresh);
	EXPECT(gestures[1].step == 0 && !gestures[1].fresh && gestures[2].step == 1 && gestures[2].fresh);
	EXPECT(gestures[2].moves == 3 && Near(gestures[2].centerX, 800.) && Near(gestures[2].centerZ, 512.));

	// the interval of frame 106 holds one update and no new order
	std::array<float, CLOCK_INPUTS> at108 = ClockInputs(108, 108, history, roster.Counts(108));
	EXPECT(Near(at108[8], std::log1p(1.)) && at108[9] == 0.f && at108[6] == 1.f && at108[7] == 1.f);
	EXPECT(Near(at108[11], std::log1p(6.)) && Near(at108[13], std::log1p(2.)) && at108[15] == 0.f);
	EXPECT(at108[1] == 1.f && at108[4] == 1.f && at108[17] == 0.f && at108[18] == 0.f);

	std::array<float, CLOCK_INPUTS> at204 = ClockInputs(204, 204, history, roster.Counts(204));
	EXPECT(at204[6] == 0.f && at204[7] == 1.f && Near(at204[9], std::log1p(1.)) && Near(at204[10], std::log1p(2.)));
	EXPECT(Near(at204[11], std::log1p(94.)) && Near(at204[14], std::log1p(4.)));
	// the packets' mean point moved from (200, 0) to (800, 512)
	EXPECT(Near(at204[15], std::asinh(600. / 256)) && Near(at204[16], std::asinh(512. / 256)));
	// clamped game time
	EXPECT(ClockInputs(40002, 36000, history, roster.Counts(40002))[0] == 1.f);
	// a gesture at the interval's own frame is not before it
	history.Add(Move(204, 1, 0.f, 0.f), roster);
	history.CloseBefore(205, roster);
	EXPECT(ClockInputs(204, 204, history, roster.Counts(204)) == at204);

	// a FIGHT is a command, not a MOVE, and has no MOVE point
	Packet fight = Move(300, 1, 50.f, 50.f);
	fight.command = "FIGHT";
	history.Add(fight, roster);
	history.CloseBefore(301, roster);
	std::array<float, CLOCK_INPUTS> at306 = ClockInputs(306, 306, history, roster.Counts(306));
	EXPECT(at306[1] == 0.f && at306[2] == 1.f && at306[4] == 0.f && at306[15] == 0.f);
	EXPECT(Near(at306[14], std::log1p(306. - 204)) && Near(at306[12], std::log1p(1.)));
}

void TestSelection()
{
	std::unordered_map<int, UnitType> types;
	types[7] = {2, true, 50.f, 300.f, 120.f};  // assault
	types[8] = {1, true, 90.f, 200.f, 60.f};   // raider
	Roster roster;
	roster.Arrived(1, 7, 10, 100.f, 100.f, false);
	roster.Finished(1, 40);
	roster.Arrived(2, 7, 10, 200.f, 100.f, false);
	roster.Finished(2, 40);
	roster.Arrived(3, 8, 400, 300.f, 300.f, false);  // still being built at the MOVE
	PositionLog positions;
	positions.Add(1, 420, 110.f, 100.f, 90);
	positions.Add(1, 480, 150.f, 100.f, 80);
	History history;
	history.Add(Move(300, 1, 1000.f, 0.f), roster);
	history.Add(Move(300, 2, 1200.f, 0.f), roster);
	history.CloseBefore(500, roster);
	const std::vector<Candidate> candidates = SelectionCandidates(500, 500, history, roster, positions, types);
	EXPECT(candidates.size() == 3);
	const auto& one = candidates[0].row;
	EXPECT(one[0] == 500.f && one[1] == 200.f && one[2] == 2.f && one[3] == 0.f && one[4] == 1.f && one[5] == 3.f);
	EXPECT(one[6] == 1.f && one[7] == 2.f && one[8] == 200.f && one[9] == 0.f && one[10] == 1.f && one[11] == 1.f);
	EXPECT(Near(one[12], 100.) && Near(one[13], 0.) && one[14] == 460.f && one[15] == 80.f);
	EXPECT(one[16] == 50.f && one[17] == 300.f && one[18] == 120.f && one[19] == 150.f && one[20] == 100.f);
	EXPECT(Near(one[21], std::hypot(150. - 1100, 100.)) && Near(one[22], std::hypot(850., 100.)));
	EXPECT(one[23] == -850.f && one[24] == 100.f && one[25] == 2.f && one[26] == 0.f && one[27] == 1.f);
	// one second earlier: the line at 420, its health 90
	EXPECT(Near(one[28], 40.) && one[29] == 10.f && one[32] == 1.f && one[31] == 0.f);
	const auto& two = candidates[1].row;
	// no line: where it was made, no health
	EXPECT(two[19] == 200.f && two[20] == 100.f && std::isnan(two[15]) && std::isnan(two[29]) && two[28] == 0.f);
	const auto& three = candidates[2].row;
	EXPECT(std::isnan(three[7]) && std::isnan(three[10]) && three[11] == 0.f && three[14] == 0.f);
	EXPECT(three[25] == 1.f && three[26] == 1.f && three[27] == 1.f && three[31] == 1.f && std::isnan(three[22]));

	// before any MOVE: no previous gesture
	History none;
	const std::vector<Candidate> first = SelectionCandidates(500, 500, none, roster, positions, types);
	EXPECT(std::isnan(first[0].row[1]) && std::isnan(first[0].row[6]) && std::isnan(first[0].row[21]));
	// the roster still has the units' own MOVEs
	EXPECT(first[0].row[11] == 0.f && first[0].row[10] == 1.f && first[0].row[27] == 1.f);

	// the destination's inputs for units 1 and 3
	std::vector<const Candidate*> selected = {&candidates[0], &candidates[2]};
	std::vector<FieldUnit> field = {
		{1, 0, true, 100.f, 100.f, 10},    // a line since: its place
		{9, 0, false, 5000.f, 5000.f, 0},  // a structure where it was made
		{20, 2, true, 3000.f, 0.f, NO_FRAME},  // an enemy with no line: not seen
		{21, 1, true, 4100.f, 1000.f, 0}};
	Starts starts;
	starts.hasOwn = true;
	starts.own = {64.f, 64.f, 5};
	starts.allies = {{6000.f, 64.f, 600}};  // not known yet
	starts.publicStarts = {{100.f, 8000.f, 0}};
	const DestinationInputs place = Destination(500, 500, selected, history, positions, field, starts, 8192.f, 8192.f);
	EXPECT(place.units == 2 && place.features.size() == 50 && place.offset.size() == 4 && place.valid.size() == 2);
	const auto cell = [&place](int channel, int row, int column) {
		return place.grid[(channel * GRID + row) * GRID + column];
	};
	EXPECT(cell(0, 0, 0) == 1 && cell(1, 19, 19) == 1 && cell(2, 3, 16) == 1);
	int enemies = 0;
	for (int index = 4 * GRID * GRID; index < 6 * GRID * GRID; ++index) {
		enemies += place.grid[index];
	}
	EXPECT(enemies == 0);
	// the selected: at (150, 100) and (300, 300); their earlier points: unit 1's own, unit 3's the last center
	EXPECT(cell(6, 0, 0) == 1 && cell(6, 1, 1) == 1 && cell(7, 0, 3) == 1 && cell(7, 0, 4) == 1);
	EXPECT(cell(8, 0, 0) == 1 && cell(9, 0, 23) == 0 && cell(10, 31, 0) == 1);
	EXPECT(Near(place.group[0], 256.) && Near(place.group[2], 1050.) && Near(place.group[3], 0.));
	EXPECT(Near(place.group[4], 225.) && Near(place.group[5], 200.) && place.group[6] == 64.f);
	EXPECT(Near(place.group[8], 1100.) && Near(place.group[9], 0.));
	const float* first3 = place.features.data();
	EXPECT(Near(first3[0], 500. / 36000) && Near(first3[1], std::log1p(200.) / 6) && Near(first3[2], std::log1p(2.) / 4));
	EXPECT(Near(first3[13], std::log1p(200.) / 6) && first3[14] == 0.f);
	EXPECT(Near(first3[15], std::asinh((150. - 225.) / 256)) && Near(first3[19], std::asinh(40. / 256)));
	const float* second = place.features.data() + DESTINATION_FEATURES;
	EXPECT(second[13] == 0.f && second[14] == 1.f && second[8] == 0.f && second[19] == 0.f);
	EXPECT(Near(place.offset[0], (1000. - 1050.) / 256) && Near(place.offset[2], (1100. - 1050.) / 256));
}

void TestPositions()
{
	EXPECT(!IsPositionLineFrame(150) && IsPositionLineFrame(180) && !IsPositionLineFrame(0) && !IsPositionLineFrame(181));
	EXPECT(ExportPlace(12.9f) == 12.f && ExportHealth(50.f, 300.f) == 16 && ExportHealth(-5.f, 300.f) == 0);
	PositionLog log;
	for (int frame : {30, 60, 90, 120, 180}) {
		log.Add(4, frame, static_cast<float>(frame), 0.f, 100);
	}
	EXPECT(log.Before(4, 181)->frame == 180 && log.Before(4, 180)->frame == 120 && log.Before(4, 151)->frame == 120);
	EXPECT(log.Before(4, 60) == nullptr);  // the line at 30 is no longer kept
	log.Forget(4);
	EXPECT(log.Before(4, 1000) == nullptr);
}

}  // namespace

int main()
{
	TestRoster();
	TestClock();
	TestSelection();
	TestPositions();
	if (failures > 0) {
		std::fprintf(stderr, "test_army_control: %d failed\n", failures);
		return 1;
	}
	std::printf("test_army_control: all passed\n");
	return 0;
}
