/* Reason8 player army controller's inputs: what the four player army models
 * (docs/reference/army-control-models.md) read, built in the game as their
 * training built them from the replays, the state export and the SQL of
 * tools/sql/army_clock and tools/sql/army_selection. GPL-2.0-or-later.
 *
 * The controller (PlayerController.cpp) tells this file what happens: the
 * army orders it gave (Packet, at the frame it decided them), the lives of
 * its army units (Roster), the position lines of the state export
 * (PositionLog), and at a decision the units on the battlefield and the
 * starts. The functions below give the inputs of one interval or MOVE from
 * what came before it, never from the moment itself. The file needs no
 * engine: test_army_control.cpp tests it, and `reason8 bot check --state`
 * (reason8/bot/control_inputs.py) builds the same inputs from the replay and
 * the state export and compares them with the ones the controller logs. */

#ifndef REASON8_CONTROL_INPUTS_H
#define REASON8_CONTROL_INPUTS_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8::control {

/* Frames per interval of the timing models (the manifest's interval_frames). */
constexpr int INTERVAL_FRAMES = 6;
/* The last frame the models were trained on, minute 20 (the manifest's end_frame). */
constexpr int TRAINED_END_FRAME = 36000;
/* A gesture that repeats the one before within this many frames, unqueued, is
 * an update of the same step (reason8.context.army.REPEAT_FRAMES). */
constexpr int REPEAT_FRAMES = 6;
constexpr int SECOND_FRAMES = 30;
/* The state export writes a position line every POSITION_FRAMES, except on a
 * snapshot frame (reason8_state_export.lua): no position at a multiple of 150. */
constexpr int POSITION_LINE_FRAMES = 30;
constexpr int SNAPSHOT_LINE_FRAMES = 150;
constexpr int GRID = 32;
constexpr float SCALE = 256.f;
constexpr std::size_t CLOCK_INPUTS = 26;
constexpr std::size_t SELECTION_INPUTS = 38;
constexpr std::size_t DESTINATION_FEATURES = 25;
constexpr std::size_t GRID_CHANNELS = 11;
constexpr std::size_t GROUP_VALUES = 10;
constexpr int NO_FRAME = std::numeric_limits<int>::min();

/* The army's classes, in the order of reason8.analysis.unit_classes.ARMY. */
inline const std::array<const char*, 8> ARMY_CLASSES = {
	"scout", "raider", "assault", "artillery", "antiair", "support", "air", "naval"};

/* The inputs in the order the functions below write them, which the
 * manifest's names must match (PlayerController.cpp checks). */
inline const std::array<const char*, 26> CLOCK_INPUT_NAMES = {"start", "moved", "fought", "attacked", "formation", "queued", "same", "shared", "updates", "orders", "size", "spacing", "last_size", "last_frame", "last_move_frame", "dx", "dz", "no_command", "no_move", "finished", "unfinished", "arrivals", "departures", "completions", "since_arrival", "since_completion"};
inline const std::array<const char*, 38> SELECTION_INPUT_NAMES = {"frame", "gap", "previous_size", "shift", "formation", "roster", "moves", "group_size", "age", "moves_since", "orders", "repeat", "radius", "group_distance", "finished_age", "health", "speed", "range", "metal", "x", "z", "distance", "to_point", "offset_x", "offset_z", "same_type", "fresh_type", "unmoved", "motion", "damage", "scout", "raider", "assault", "artillery", "antiair", "support", "air", "naval"};
inline const std::array<const char*, 25> DESTINATION_FEATURE_NAMES = {"frame", "gap", "recipients", "previous_size", "shift", "formation", "orders", "repeat", "health", "finished_age", "speed", "range", "metal", "elapsed", "no_elapsed", "position_from_current_x", "position_from_current_z", "earlier_point_from_anchor_x", "earlier_point_from_anchor_z", "movement_x", "movement_z", "earlier_point_from_position_x", "earlier_point_from_position_z", "previous_from_current_x", "previous_from_current_z"};
inline const std::array<const char*, 11> GRID_CHANNEL_NAMES = {"own_mobile", "own_static", "allied_mobile", "allied_static", "enemy_mobile", "enemy_static", "selected_positions", "selected_earlier_points", "own_start", "allied_starts", "public_starts"};
inline const std::array<const char*, 10> GROUP_NAMES = {"cell_width", "cell_depth", "anchor_x", "anchor_z", "current_x", "current_z", "home_x", "home_z", "previous_x", "previous_z"};

inline bool IsPositionLineFrame(int frame)
{
	return frame > 0 && frame % POSITION_LINE_FRAMES == 0 && frame % SNAPSHOT_LINE_FRAMES != 0;
}

/* What the models read of a unit type: its class among ARMY_CLASSES (-1 for
 * none: not army), whether it moves, and of the unit file its speed, longest
 * weapon and metal cost (reason8.analysis.unit_classes). */
struct UnitType {
	int armyClass = -1;
	bool moves = false;
	float speed = 0.f;
	float range = 0.f;
	float metal = 0.f;
};

/* A position line of the state export: the place as the export writes it
 * (whole map units, truncated) and the health in percent. */
struct Sample {
	int frame = NO_FRAME;
	float x = 0.f;
	float z = 0.f;
	int health = 0;
};

/* The export's place of a unit: whole map units, as its `%d` writes them. */
inline float ExportPlace(float value)
{
	return std::trunc(value);
}

/* The export's health percent: floor(100 * health / max), 0 for less. */
inline int ExportHealth(float health, float maxHealth)
{
	if (!(maxHealth > 0.f)) {
		return 0;
	}
	return std::max(0, static_cast<int>(std::floor(100.f * health / maxHealth)));
}

/* The last few position lines of each unit. */
class PositionLog {
public:
	void Add(int unitId, int frame, float x, float z, int health)
	{
		std::deque<Sample>& samples = units[unitId];
		samples.push_back({frame, x, z, health});
		while (samples.size() > KEPT) {
			samples.pop_front();
		}
	}

	/* The last line before `frame`, null for none. */
	const Sample* Before(int unitId, int frame) const
	{
		const auto found = units.find(unitId);
		if (found == units.end()) {
			return nullptr;
		}
		for (auto sample = found->second.rbegin(); sample != found->second.rend(); ++sample) {
			if (sample->frame < frame) {
				return &*sample;
			}
		}
		return nullptr;
	}

	void Forget(int unitId) { units.erase(unitId); }

private:
	// enough for the line one second before the last, across a snapshot's gap
	static constexpr std::size_t KEPT = 4;
	std::unordered_map<int, std::deque<Sample>> units;
};

/* The last MOVE a unit received in its life (tools/sql/army_selection/
 * history.sql, unit_orders). */
struct UnitOrder {
	int frame = NO_FRAME;
	int gesture = -1;
	int moves = 0;       // the player's MOVEs through that one
	int groupSize = 0;   // the units of its gesture
	double centerX = 0., centerZ = 0.;
	double pointX = 0., pointZ = 0.;
	int orders = 0;      // the MOVEs the unit received in this life through that one
};

/* A life of an army unit of the team: from its creation or arrival to its
 * destruction or departure (reason8.context.entities.UNIT_SCHEMA). */
struct Life {
	int unitId = -1;
	int defId = -1;
	int fromFrame = 0;
	int finishedFrame = NO_FRAME;  // NO_FRAME: not finished
	int untilFrame = NO_FRAME;     // NO_FRAME: still the team's
	float bornX = 0.f;             // where it was created, as the export writes it
	float bornZ = 0.f;
	UnitOrder lastMove;            // frame NO_FRAME: none
	bool Finished() const { return finishedFrame != NO_FRAME; }
	bool Open() const { return untilFrame == NO_FRAME; }
	/* Owned at frame - 1, as a command at `frame` finds its recipients. */
	bool OwnedBefore(int frame) const { return fromFrame < frame && (Open() || frame <= untilFrame); }
};

/* The counts of the roster models' inputs at an interval (tools/sql/army_clock/roster.sql). */
struct RosterCounts {
	int finished = 0;
	int unfinished = 0;
	int arrivals = 0;
	int departures = 0;
	int completions = 0;
	int sinceArrival = NO_FRAME;     // NO_FRAME: none yet
	int sinceCompletion = NO_FRAME;
};

/* The lives of the team's mobile army units. */
class Roster {
public:
	/* A unit came into the team's hands: created, or given by another team
	 * (`finished` then). */
	void Arrived(int unitId, int defId, int frame, float x, float z, bool finished)
	{
		Left(unitId, frame);  // an id used again ends the life before
		Life life;
		life.unitId = unitId;
		life.defId = defId;
		life.fromFrame = frame;
		life.bornX = x;
		life.bornZ = z;
		if (finished) {
			life.finishedFrame = frame - 1;  // before it arrived: ready when it does
		}
		open[unitId] = lives.size();
		lives.push_back(life);
	}

	void Finished(int unitId, int frame)
	{
		Life* life = OpenLife(unitId);
		if (life != nullptr && !life->Finished()) {
			life->finishedFrame = frame;
		}
	}

	/* Destroyed or given away. */
	void Left(int unitId, int frame)
	{
		const auto found = open.find(unitId);
		if (found == open.end()) {
			return;
		}
		lives[found->second].untilFrame = frame;
		open.erase(found);
	}

	Life* OpenLife(int unitId)
	{
		const auto found = open.find(unitId);
		return found == open.end() ? nullptr : &lives[found->second];
	}
	const Life* OpenLife(int unitId) const
	{
		const auto found = open.find(unitId);
		return found == open.end() ? nullptr : &lives[found->second];
	}

	/* The life of `unitId` that a command at `frame` reaches, null for none. */
	Life* RecipientLife(int unitId, int frame)
	{
		for (auto life = lives.rbegin(); life != lives.rend(); ++life) {
			if (life->unitId == unitId && life->fromFrame <= frame - 1) {
				return life->OwnedBefore(frame) ? &*life : nullptr;
			}
		}
		return nullptr;
	}

	const std::vector<Life>& Lives() const { return lives; }

	/* The counts of the interval that starts at `start`: an event exactly on
	 * an interval's first frame counts in the next one. */
	RosterCounts Counts(int start) const
	{
		RosterCounts counts;
		int lastArrival = NO_FRAME, lastCompletion = NO_FRAME;
		for (const Life& life : lives) {
			if (life.fromFrame >= start) {
				continue;
			}
			lastArrival = std::max(lastArrival, life.fromFrame);
			const bool tick = life.fromFrame >= start - INTERVAL_FRAMES;
			counts.arrivals += tick;
			const bool gone = !life.Open() && life.untilFrame < start;
			if (gone && life.untilFrame >= start - INTERVAL_FRAMES) {
				++counts.departures;
			}
			const bool completed = life.Finished() && life.finishedFrame >= life.fromFrame
				&& (life.Open() || life.finishedFrame < life.untilFrame);
			if (completed && life.finishedFrame < start) {
				lastCompletion = std::max(lastCompletion, life.finishedFrame);
				counts.completions += life.finishedFrame >= start - INTERVAL_FRAMES;
			}
			if (gone) {
				continue;
			}
			if (life.Finished() && life.finishedFrame < start) {
				++counts.finished;
			} else {
				++counts.unfinished;
			}
		}
		counts.sinceArrival = lastArrival == NO_FRAME ? NO_FRAME : start - lastArrival;
		counts.sinceCompletion = lastCompletion == NO_FRAME ? NO_FRAME : start - lastCompletion;
		return counts;
	}

private:
	std::vector<Life> lives;
	std::unordered_map<int, std::size_t> open;
};

/* One command packet the controller gave an army unit, at the frame it
 * decided it; the replay records it when the governor sent it. */
struct Packet {
	int frame = 0;
	int unitId = -1;
	std::string command;  // the replay's name: MOVE, FIGHT, ...
	int options = 0;
	bool shift = false;
	bool hasPoint = false;
	float x = 0.f;
	float z = 0.f;
};

/* The packets of one frame, command and options: one gesture, a formation
 * when it reaches more than one army unit, each with its own point, as a
 * player's formation drag (reason8.army.orders.player_orders). */
struct Gesture {
	int seq = 0;
	int step = 0;
	bool fresh = true;  // the first gesture of its step
	int frame = 0;
	std::string command;
	int options = 0;
	bool shift = false;
	bool formation = false;
	std::vector<int> units;  // sorted, distinct
	// MOVE only: each unit's last point, in the order of `units`, and their mean
	std::vector<std::array<double, 2>> points;
	double centerX = 0., centerZ = 0.;
	bool hasPoints = false;
	// the mean of the packets' points (tools/sql/army_clock/windows.sql)
	double packetX = 0., packetZ = 0.;
	int moves = 0;  // MOVE gestures of the team through this one; 0 for another command
	bool IsMove() const { return command == "MOVE"; }
};

/* The army commands the AI sent, as gestures and steps. */
class History {
public:
	/* A packet, in the order sent. Closes the gesture open before it when it
	 * is of another frame, command or options. */
	void Add(const Packet& packet, Roster& roster)
	{
		if (pending && (pending->frame != packet.frame || pending->command != packet.command
							|| pending->options != packet.options)) {
			Close(roster);
		}
		if (!pending) {
			pending = Gesture();
			pending->frame = packet.frame;
			pending->command = packet.command;
			pending->options = packet.options;
			pending->shift = packet.shift;
			pendingPackets.clear();
		}
		pendingPackets.push_back(packet);
	}

	/* Closes the open gesture when it is before `frame`. */
	void CloseBefore(int frame, Roster& roster)
	{
		if (pending && pending->frame < frame) {
			Close(roster);
		}
	}

	const std::vector<Gesture>& Gestures() const { return gestures; }

	/* The last MOVE gesture before `frame`, the last one of its frame; null for none. */
	const Gesture* LastMoveBefore(int frame) const
	{
		for (auto gesture = gestures.rbegin(); gesture != gestures.rend(); ++gesture) {
			if (gesture->frame < frame && gesture->IsMove()) {
				return &*gesture;
			}
		}
		return nullptr;
	}

	/* The last MOVE point of `unitId` before `frame` (map_orders.sql `individual`). */
	const std::array<double, 3>* LastPointBefore(int unitId, int frame) const
	{
		const auto found = lastPoints.find(unitId);
		if (found == lastPoints.end()) {
			return nullptr;
		}
		for (auto point = found->second.rbegin(); point != found->second.rend(); ++point) {
			if ((*point)[0] < frame) {
				return &*point;
			}
		}
		return nullptr;
	}

private:
	void Close(Roster& roster)
	{
		Gesture gesture = *pending;
		pending.reset();
		// the recipients: the team's army units at the frame before
		std::map<int, std::array<double, 2>> points;
		double sumX = 0., sumZ = 0.;
		int counted = 0;
		for (const Packet& packet : pendingPackets) {
			if (roster.RecipientLife(packet.unitId, gesture.frame) == nullptr) {
				continue;
			}
			points[packet.unitId] = {packet.x, packet.z};
			if (packet.hasPoint) {
				sumX += packet.x;
				sumZ += packet.z;
				++counted;
			}
		}
		if (points.empty()) {
			return;  // no army unit: not an army command
		}
		gesture.formation = points.size() > 1;
		for (const auto& [unitId, point] : points) {
			gesture.units.push_back(unitId);
			gesture.points.push_back(point);
		}
		gesture.hasPoints = counted > 0;
		if (counted > 0) {
			gesture.packetX = sumX / counted;
			gesture.packetZ = sumZ / counted;
		}
		gesture.seq = static_cast<int>(gestures.size());
		const Gesture* previous = gestures.empty() ? nullptr : &gestures.back();
		const bool repeat = previous != nullptr && previous->command == gesture.command
			&& previous->options == gesture.options && previous->formation == gesture.formation
			&& previous->units == gesture.units && gesture.frame - previous->frame <= REPEAT_FRAMES && !gesture.shift;
		gesture.step = previous == nullptr ? 0 : previous->step + (repeat ? 0 : 1);
		gesture.fresh = !repeat;
		if (gesture.IsMove() && gesture.frame >= 1) {
			gesture.moves = ++moveCount;
			double centerX = 0., centerZ = 0.;
			for (const auto& point : gesture.points) {
				centerX += point[0];
				centerZ += point[1];
			}
			gesture.centerX = centerX / gesture.points.size();
			gesture.centerZ = centerZ / gesture.points.size();
			for (std::size_t index = 0; index < gesture.units.size(); ++index) {
				Life* life = roster.RecipientLife(gesture.units[index], gesture.frame);
				UnitOrder& order = life->lastMove;
				const int orders = order.orders + 1;
				order = {gesture.frame, gesture.seq, gesture.moves, static_cast<int>(gesture.units.size()),
					gesture.centerX, gesture.centerZ, gesture.points[index][0], gesture.points[index][1], orders};
				std::vector<std::array<double, 3>>& unitPoints = lastPoints[gesture.units[index]];
				unitPoints.push_back({static_cast<double>(gesture.frame), gesture.points[index][0], gesture.points[index][1]});
				if (unitPoints.size() > 2) {
					unitPoints.erase(unitPoints.begin());
				}
			}
		}
		gestures.push_back(std::move(gesture));
	}

	std::optional<Gesture> pending;
	std::vector<Packet> pendingPackets;
	std::vector<Gesture> gestures;
	int moveCount = 0;
	std::unordered_map<int, std::vector<std::array<double, 3>>> lastPoints;  // frame, x, z
};

inline float Log1p(double value)
{
	return static_cast<float>(std::log1p(static_cast<float>(value)));
}

/* The clock's and the first MOVE model's 26 inputs at the interval that
 * starts at `start` (tools/forecast_army_clock.py `features`, roster on).
 * `startInput` is the frame the time input reads: `start`, or 20:00 for a
 * later one when game time is clamped. */
inline std::array<float, CLOCK_INPUTS> ClockInputs(
	int start, int startInput, const History& history, const RosterCounts& roster)
{
	std::array<float, CLOCK_INPUTS> inputs{};
	const std::vector<Gesture>& gestures = history.Gestures();
	// the gestures of the last interval with commands before `start`
	int last = -1;
	for (int index = static_cast<int>(gestures.size()) - 1; index >= 0; --index) {
		if (gestures[index].frame < start && gestures[index].frame > 0) {
			last = index;
			break;
		}
	}
	const Gesture* lastMove = nullptr;
	for (int index = last; index >= 0; --index) {
		if (gestures[index].IsMove() && gestures[index].frame > 0) {
			lastMove = &gestures[index];
			break;
		}
	}
	inputs[0] = static_cast<float>(startInput) / TRAINED_END_FRAME;
	if (last >= 0) {
		const Gesture& recent = gestures[last];
		const int interval = recent.frame - recent.frame % INTERVAL_FRAMES;
		int updates = 0, orders = 0;
		for (int index = last; index >= 0 && gestures[index].frame >= interval; --index) {
			++updates;
			orders += gestures[index].fresh;
		}
		inputs[1] = recent.command == "MOVE";
		inputs[2] = recent.command == "FIGHT";
		inputs[3] = recent.command == "ATTACK";
		inputs[4] = recent.formation;
		inputs[5] = recent.shift;
		const Gesture* before = last > 0 ? &gestures[last - 1] : nullptr;
		if (before != nullptr && before->frame > 0) {
			inputs[6] = recent.units == before->units;
			inputs[7] = std::any_of(recent.units.begin(), recent.units.end(), [before](int unit) {
				return std::binary_search(before->units.begin(), before->units.end(), unit);
			});
			inputs[11] = Log1p(recent.frame - before->frame);
			if (recent.IsMove() && before->IsMove() && recent.hasPoints && before->hasPoints) {
				inputs[15] = static_cast<float>(std::asinh((recent.packetX - before->packetX) / 256.));
				inputs[16] = static_cast<float>(std::asinh((recent.packetZ - before->packetZ) / 256.));
			}
		}
		inputs[8] = Log1p(updates);
		inputs[9] = Log1p(orders);
		inputs[10] = Log1p(recent.units.size());
		inputs[13] = Log1p(start - recent.frame);
	} else {
		inputs[17] = 1.f;
	}
	if (lastMove != nullptr) {
		inputs[12] = Log1p(lastMove->units.size());
		inputs[14] = Log1p(start - lastMove->frame);
	} else {
		inputs[18] = 1.f;
	}
	inputs[19] = Log1p(roster.finished);
	inputs[20] = Log1p(roster.unfinished);
	inputs[21] = Log1p(roster.arrivals);
	inputs[22] = Log1p(roster.departures);
	inputs[23] = Log1p(roster.completions);
	inputs[24] = roster.sinceArrival == NO_FRAME ? 0.f : Log1p(roster.sinceArrival);
	inputs[25] = roster.sinceCompletion == NO_FRAME ? 0.f : Log1p(roster.sinceCompletion);
	return inputs;
}

/* A unit the player could select at a MOVE: one row of the selection trees'
 * inputs (tools/sql/army_selection/candidates.sql), and what the destination
 * reads of it. */
struct Candidate {
	int unitId = -1;
	const Life* life = nullptr;
	std::array<float, SELECTION_INPUTS> row{};
	float x = 0.f, z = 0.f;  // its place, as the inputs have it
	const Sample* older = nullptr;
};

inline float Distance(double dx, double dz)
{
	return static_cast<float>(std::sqrt(dx * dx + dz * dz));
}

inline float FloatOrMissing(bool known, double value)
{
	return known ? static_cast<float>(value) : std::numeric_limits<float>::quiet_NaN();
}

/* The candidates of a MOVE at `frame`, by unit id: every mobile army unit of
 * the team owned at the frame before, finished or not. `frameInput` is the
 * frame the time input reads. */
inline std::vector<Candidate> SelectionCandidates(int frame, int frameInput, const History& history,
	const Roster& roster, const PositionLog& positions, const std::unordered_map<int, UnitType>& types)
{
	constexpr float NaN = std::numeric_limits<float>::quiet_NaN();
	const Gesture* prior = history.LastMoveBefore(frame);
	std::vector<Candidate> candidates;
	for (const Life& life : roster.Lives()) {
		if (!life.OwnedBefore(frame)) {
			continue;
		}
		const auto type = types.find(life.defId);
		if (type == types.end() || type->second.armyClass < 0) {
			continue;
		}
		Candidate candidate;
		candidate.unitId = life.unitId;
		candidate.life = &life;
		const Sample* sample = positions.Before(life.unitId, frame);
		const Sample* older = positions.Before(life.unitId, frame - SECOND_FRAMES);
		if (sample != nullptr && sample->frame < life.fromFrame) {
			sample = nullptr;
		}
		if (older != nullptr && older->frame < life.fromFrame) {
			older = nullptr;
		}
		candidate.older = older;
		candidate.x = sample != nullptr ? sample->x : life.bornX;
		candidate.z = sample != nullptr ? sample->z : life.bornZ;
		const float oldX = older != nullptr ? older->x : life.bornX;
		const float oldZ = older != nullptr ? older->z : life.bornZ;
		const UnitOrder& past = life.lastMove;
		const bool moved = past.frame != NO_FRAME && past.frame < frame;
		std::array<float, SELECTION_INPUTS>& row = candidate.row;
		row[0] = static_cast<float>(frameInput);
		row[1] = prior != nullptr ? static_cast<float>(frame - prior->frame) : NaN;
		row[2] = prior != nullptr ? static_cast<float>(prior->units.size()) : NaN;
		row[3] = prior != nullptr ? static_cast<float>(prior->shift) : NaN;
		row[4] = prior != nullptr ? static_cast<float>(prior->formation) : NaN;
		// 5, the roster, below
		row[6] = prior != nullptr ? static_cast<float>(prior->moves) : NaN;
		row[7] = moved ? static_cast<float>(past.groupSize) : NaN;
		row[8] = moved ? static_cast<float>(frame - past.frame) : NaN;
		row[9] = moved && prior != nullptr ? static_cast<float>(prior->moves - past.moves) : NaN;
		row[10] = moved ? static_cast<float>(past.orders) : NaN;
		row[11] = moved && prior != nullptr && past.gesture == prior->seq;
		row[12] = moved ? Distance(past.pointX - past.centerX, past.pointZ - past.centerZ) : NaN;
		row[13] = moved && prior != nullptr ? Distance(prior->centerX - past.centerX, prior->centerZ - past.centerZ) : NaN;
		row[14] = life.Finished() && life.finishedFrame < frame ? static_cast<float>(frame - life.finishedFrame) : 0.f;
		row[15] = sample != nullptr ? static_cast<float>(sample->health) : NaN;
		row[16] = type->second.speed;
		row[17] = type->second.range;
		row[18] = type->second.metal;
		row[19] = candidate.x;
		row[20] = candidate.z;
		row[21] = prior != nullptr ? Distance(candidate.x - prior->centerX, candidate.z - prior->centerZ) : NaN;
		row[22] = moved ? Distance(candidate.x - past.pointX, candidate.z - past.pointZ) : NaN;
		row[23] = moved ? static_cast<float>(candidate.x - past.pointX) : NaN;
		row[24] = moved ? static_cast<float>(candidate.z - past.pointZ) : NaN;
		// 25-27, the counts by type, below
		row[28] = Distance(candidate.x - oldX, candidate.z - oldZ);
		row[29] = sample != nullptr && older != nullptr ? static_cast<float>(older->health - sample->health) : NaN;
		for (int kind = 0; kind < static_cast<int>(ARMY_CLASSES.size()); ++kind) {
			row[30 + kind] = type->second.armyClass == kind;
		}
		candidates.push_back(candidate);
	}
	std::sort(candidates.begin(), candidates.end(),
		[](const Candidate& a, const Candidate& b) { return a.unitId < b.unitId; });
	std::unordered_map<int, std::pair<int, int>> byType;  // all, never moved
	int unmoved = 0;
	for (const Candidate& candidate : candidates) {
		const bool fresh = std::isnan(candidate.row[10]);
		std::pair<int, int>& counts = byType[candidate.life->defId];
		++counts.first;
		counts.second += fresh;
		unmoved += fresh;
	}
	for (Candidate& candidate : candidates) {
		const std::pair<int, int>& counts = byType[candidate.life->defId];
		candidate.row[5] = static_cast<float>(candidates.size());
		candidate.row[25] = static_cast<float>(counts.first);
		candidate.row[26] = static_cast<float>(counts.second);
		candidate.row[27] = static_cast<float>(unmoved);
	}
	return candidates;
}

/* A unit on the battlefield a view counts (tools/sql/army_visibility/cells.sql). */
struct FieldUnit {
	int unitId = -1;
	int side = 0;  // 0 the team's, 1 an ally's, 2 an enemy's
	bool moves = false;
	float createdX = 0.f, createdZ = 0.f;  // a mobile unit's place before its first line, a structure's place
	int knownFrom = 0;  // the life's start (the team's and allies'), the sighting's (an enemy's)
};

/* A start the destination sees, from `frame` on (after it). */
struct Start {
	float x = 0.f, z = 0.f;
	int frame = 0;
};

struct Starts {
	bool hasOwn = false;
	Start own;
	std::vector<Start> allies;
	std::vector<Start> publicStarts;  // the map's recommended starts for the game's shape
};

/* The destination network's inputs for one MOVE (tools/army_map_data.py `pack`). */
struct DestinationInputs {
	std::vector<std::uint8_t> grid;  // [1, 11, 32, 32]
	std::vector<float> group;        // [1, 10]
	std::vector<float> features;     // [1, units, 25]
	std::vector<float> offset;       // [1, units, 2]
	std::vector<std::uint8_t> valid; // [1, units]
	std::size_t units = 0;
};

inline int CellOf(float value, float scale)
{
	return std::clamp(static_cast<int>(std::floor(value / scale)), 0, GRID - 1);
}

/* The inputs of the destination for the `selected` candidates (in unit id
 * order) of a MOVE at `frame`, on a map `width` by `depth` map units.
 * `frameInput` is the frame the time input reads. */
inline DestinationInputs Destination(int frame, int frameInput, const std::vector<const Candidate*>& selected,
	const History& history, const PositionLog& positions, const std::vector<FieldUnit>& field, const Starts& starts,
	float width, float depth)
{
	DestinationInputs inputs;
	const std::size_t count = selected.size();
	inputs.units = count;
	inputs.grid.assign(GRID_CHANNELS * GRID * GRID, 0);
	const auto add = [&inputs](std::size_t channel, int row, int column) {
		std::uint8_t& cell = inputs.grid[(channel * GRID + row) * GRID + column];
		cell = static_cast<std::uint8_t>(std::min(255, cell + 1));
	};
	// the battlefield one frame before, as cells.sql counts it
	const int stateFrame = frame - 1;
	for (const FieldUnit& unit : field) {
		float x = unit.createdX, z = unit.createdZ;
		if (unit.moves) {
			const Sample* sample = positions.Before(unit.unitId, frame);
			const bool known = sample != nullptr && sample->frame >= unit.knownFrom;
			if (known) {
				x = sample->x;
				z = sample->z;
			} else if (unit.side == 2) {
				continue;  // an enemy's mobile unit with no line since it came into sight
			}
		}
		const int column = std::clamp(static_cast<int>(std::floor(GRID * static_cast<double>(x) / width)), 0, GRID - 1);
		const int row = std::clamp(static_cast<int>(std::floor(GRID * static_cast<double>(z) / depth)), 0, GRID - 1);
		add(static_cast<std::size_t>(2 * unit.side + (unit.moves ? 0 : 1)), row, column);
	}
	(void)stateFrame;
	const float scaleX = width / GRID;
	const float scaleZ = depth / GRID;
	const Gesture* previous = history.LastMoveBefore(frame);
	// each unit's earlier point: its own last MOVE point in this life, else the last MOVE's center, else its place
	std::vector<std::array<float, 2>> places(count), earlier(count), movement(count);
	std::vector<double> elapsed(count, -1.);
	double meanX = 0., meanZ = 0., anchorX = 0., anchorZ = 0.;
	for (std::size_t index = 0; index < count; ++index) {
		const Candidate& candidate = *selected[index];
		places[index] = {candidate.x, candidate.z};
		const std::array<double, 3>* prior = history.LastPointBefore(candidate.unitId, frame);
		const bool own = prior != nullptr && (*prior)[0] > candidate.life->fromFrame;
		double historyX = candidate.x, historyZ = candidate.z;
		if (own) {
			historyX = (*prior)[1];
			historyZ = (*prior)[2];
			elapsed[index] = frame - (*prior)[0];
		} else if (previous != nullptr) {
			historyX = previous->centerX;
			historyZ = previous->centerZ;
		}
		earlier[index] = {static_cast<float>(historyX), static_cast<float>(historyZ)};
		if (candidate.older != nullptr) {
			movement[index] = {static_cast<float>(candidate.x - candidate.older->x),
				static_cast<float>(candidate.z - candidate.older->z)};
		}
		meanX += candidate.x;
		meanZ += candidate.z;
		anchorX += historyX;
		anchorZ += historyZ;
	}
	const float currentX = static_cast<float>(meanX / count), currentZ = static_cast<float>(meanZ / count);
	const float anchorMeanX = static_cast<float>(anchorX / count), anchorMeanZ = static_cast<float>(anchorZ / count);
	const float previousX = previous != nullptr ? static_cast<float>(previous->centerX) : currentX;
	const float previousZ = previous != nullptr ? static_cast<float>(previous->centerZ) : currentZ;
	for (std::size_t index = 0; index < count; ++index) {
		add(6, CellOf(places[index][1], scaleZ), CellOf(places[index][0], scaleX));
		add(7, CellOf(earlier[index][1], scaleZ), CellOf(earlier[index][0], scaleX));
	}
	float homeX = 0.f, homeZ = 0.f;
	if (starts.hasOwn && frame > starts.own.frame) {
		inputs.grid[(8 * GRID + CellOf(starts.own.z, scaleZ)) * GRID + CellOf(starts.own.x, scaleX)] = 1;
		homeX = starts.own.x;
		homeZ = starts.own.z;
	}
	for (const Start& ally : starts.allies) {
		if (frame > ally.frame) {
			inputs.grid[(9 * GRID + CellOf(ally.z, scaleZ)) * GRID + CellOf(ally.x, scaleX)] = 1;
		}
	}
	for (const Start& start : starts.publicStarts) {
		if (frame > start.frame) {
			inputs.grid[(10 * GRID + CellOf(start.z, scaleZ)) * GRID + CellOf(start.x, scaleX)] = 1;
		}
	}
	inputs.group = {scaleX, scaleZ, anchorMeanX, anchorMeanZ, currentX, currentZ, homeX, homeZ, previousX, previousZ};
	const auto zeroIfMissing = [](float value) { return std::isnan(value) ? 0.f : value; };
	const auto relative = [](float value) { return static_cast<float>(std::asinh(value / SCALE)); };
	for (std::size_t index = 0; index < count; ++index) {
		const std::array<float, SELECTION_INPUTS>& row = selected[index]->row;
		const float gap = zeroIfMissing(row[1]);
		const float previousSize = zeroIfMissing(row[2]);
		const float orders = zeroIfMissing(row[10]);
		const bool hasElapsed = elapsed[index] >= 0.;
		const std::array<float, DESTINATION_FEATURES> values = {
			static_cast<float>(frameInput) / 36000.f,
			std::log1p(gap) / 6.f,
			std::log1p(static_cast<float>(count)) / 4.f,
			std::log1p(previousSize) / 4.f,
			zeroIfMissing(row[3]),
			zeroIfMissing(row[4]),
			std::log1p(orders) / 5.f,
			row[11],
			zeroIfMissing(row[15]) / 100.f,
			std::log1p(row[14]) / 9.f,
			row[16] / 100.f,
			row[17] / 500.f,
			std::log1p(row[18]) / 7.f,
			std::log1p(hasElapsed ? static_cast<float>(elapsed[index]) : 0.f) / 6.f,
			hasElapsed ? 0.f : 1.f,
			relative(places[index][0] - currentX),
			relative(places[index][1] - currentZ),
			relative(earlier[index][0] - anchorMeanX),
			relative(earlier[index][1] - anchorMeanZ),
			relative(movement[index][0]),
			relative(movement[index][1]),
			relative(earlier[index][0] - places[index][0]),
			relative(earlier[index][1] - places[index][1]),
			relative(previousX - currentX),
			relative(previousZ - currentZ)};
		inputs.features.insert(inputs.features.end(), values.begin(), values.end());
		inputs.offset.push_back((earlier[index][0] - anchorMeanX) / SCALE);
		inputs.offset.push_back((earlier[index][1] - anchorMeanZ) / SCALE);
		inputs.valid.push_back(1);
	}
	return inputs;
}

}  // namespace reason8::control

#endif  // REASON8_CONTROL_INPUTS_H
