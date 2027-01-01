/* Reason8 events: what the library did in a game, one JSON object per line in
 * a file of its own, for `reason8 bot check` and the evaluation to read
 * (reason8/bot/events.py). The schema is docs/reference/event-file.md.
 *
 * Every line has the same header: "v" (the schema version), "frame", "team",
 * "ai" (the skirmish AI id) and "kind", then the fields of its kind. Numbers are
 * numbers at full precision (the shortest text that reads back as the same
 * float or double), ids integers, enums short strings. A reader ignores kinds
 * and fields it does not know, so either side can add some.
 *
 * One file per game for all the AIs of this library in the process, opened by
 * the first AI to start (Open) and closed after the last one ends (Close). It
 * is written from a buffer on a slow step (Update) and at release, whole lines
 * only, up to a size cap; the AI option event_file=off turns it off. GPL-2.0-or-later. */

#ifndef REASON8_EVENTS_H
#define REASON8_EVENTS_H

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace reason8::events {

/* The schema version of every line. It changes only when the meaning or type
 * of a field that is there changes; a new kind or a new field does not change
 * it. */
constexpr int SCHEMA_VERSION = 1;

/* Every kind of line and its fields, in the order written: the one list the
 * reader's table (reason8/bot/events.py, KINDS) is checked against. */
#define REASON8_EVENT_KINDS(KIND) \
	KIND(file, "schema short_name engine built_for started pid cap_bytes") \
	KIND(start, "short_name engine built_for options") \
	KIND(notice, "code text") \
	KIND(model, "role name file sha256 bytes read_seconds megabytes weights answers inputs " \
		"skill skill_source batch_cap metal_spots first_spot_metal reaction_band state_format map_awareness") \
	KIND(factory_counts, "file unit_types") \
	KIND(start_position, "map x z position role usual_spots distance reach") \
	KIND(governor_mode, "mode band revision control") \
	KIND(governor_minute, "minute part seen sent_at_once sent_later deferred collapsed withdrawn expired dropped failed " \
		"actions worst_delay held action_frames by_recipient") \
	KIND(governor_total, "seen sent_at_once sent_later deferred collapsed withdrawn expired dropped failed actions " \
		"worst_delay held by_topic not_governed") \
	KIND(state, "wind metal metal_storage metal_income metal_expense energy energy_storage energy_income " \
		"energy_expense standing") \
	KIND(reaction_wait, "unit frames") \
	KIND(contact, "contact_frame what") \
	KIND(decision, "unit unit_def builder_kind x z again outcome answer p candidates possible answers top held_back") \
	KIND(batch_choice, "unit unit_def builder_kind position outcome answer p") \
	KIND(batch_follows, "unit position follows dx dz placed stop ends") \
	KIND(batch_ended, "unit position answer why reason") \
	KIND(not_carried_out, "unit unit_def builder_kind answer reason code then") \
	KIND(not_tried, "unit answer draws") \
	KIND(fell_back, "unit unit_def builder_kind answer p tried possible") \
	KIND(order, "unit unit_def builder_kind answer position command built units x z target spot place") \
	KIND(order_wait, "unit unit_def builder_kind frames") \
	KIND(tower_on_fight, "unit unit_def builder_kind") \
	KIND(rezbot_woken, "unit unit_def builder_kind") \
	KIND(queued_left_out, "unit answer position") \
	KIND(batch_not_sent, "unit answer") \
	KIND(carried_out, "unit unit_def builder_kind answer chosen_frame queued") \
	KIND(order_ended, "unit unit_def builder_kind answer end lasted") \
	KIND(placed_again, "unit unit_def builder_kind answer attempt attempts refused_x refused_z x z place") \
	KIND(not_placed_again, "unit answer reason code") \
	KIND(given_again, "unit unit_def builder_kind") \
	KIND(barb_ordered, "unit unit_def builder_kind answer") \
	KIND(stands_nowhere, "unit_def") \
	KIND(inputs, "unit unit_def builder_kind inputs") \
	KIND(entities, "unit unit_def builder_kind centre units features spots") \
	KIND(decision_times, "final decisions median_ms p99_ms max_ms frames frame_median_ms frame_p99_ms frame_max_ms " \
		"search_places search_ms empty_ring_places empty_ring_ms search_refused searches_skipped") \
	KIND(policy_times, "gather_ms network_ms decisions") \
	KIND(slow_decision, "unit unit_def builder_kind ms ended_ms decided_ms prepared_ms fell_back_ms batched_ms given_ms " \
		"search_ms search_places write_ms draws answer") \
	KIND(army_base, "x z") \
	KIND(threat_begins, "threat threat_kind first_frame x z reaction_s") \
	KIND(threat_over, "threat threat_kind decisions answers") \
	KIND(structure_forgotten, "moment unit unit_def x z until half under_water ground sonar cell cells") \
	KIND(gesture, "open threats position answer drawn probabilities threat ms") \
	KIND(army_inputs, "centre moment threats base has_vector vector_age numeric categorical army enemies hurt remembered " \
		"allies") \
	KIND(answer_waits, "threat answer until") \
	KIND(answer_given, "threat threat_kind members answer units x z command decided_frame after_frames unreachable " \
		"skipped moved") \
	KIND(answer_not_given, "threat answer skipped") \
	KIND(hand_back, "threat threat_kind units why gone with_barb") \
	KIND(hand_over, "threat threat_kind units to") \
	KIND(army_times, "mean_ms max_ms decisions") \
	KIND(army_totals, "threats moments moments_by_event group_events gestures passed handed_over taken handed_back " \
		"gone taken_by_barb held_at_end mean_ms max_ms steps") \
	KIND(army_control, "mode") \
	KIND(control_taken_late, "unit unit_def task_type withdrawn") \
	KIND(control_left, "unit unit_def task_type") \
	KIND(control_foreign, "unit topic order") \
	KIND(control_gesture, "command queued orders given unreachable") \
	KIND(control_minute, "minute part units taken left gone withdrawn foreign_orders foreign_settings move_failed") \
	KIND(control_totals, "taken left gone held_at_end withdrawn foreign_orders foreign_settings move_failed gestures " \
		"orders_given") \
	KIND(general_models, "folder manifest_sha256 general_sha256 starts across_team across_spot " \
		"retreat_cut retreat_cut_source log_inputs push_cut") \
	KIND(general_explore, "mode seed strengths block_frames first_frame end_frame") \
	KIND(general_decision, "moment tick kinds army_metal army_units explore_block explore_control explore_draw " \
		"push_chance push_last push_target push_x push_z classes orders " \
		"kept on_the_way reassigned first_orders sent_elsewhere sent_again sent held ms") \
	KIND(general_inputs, "moment grid enemies remembered") \
	KIND(general_threat, "moment threat_frame own x z metal enemies") \
	KIND(general_gesture_resolved, "decision gesture held sent_later replaced gone") \
	KIND(general_minute, "minute units metal_own_half metal_middle metal_enemy_half class_units class_metal_own_half " \
		"class_metal_middle class_metal_enemy_half never_ordered never_placed idle_60s decisions ticks events gestures " \
		"orders sent_at_once held sent_later replaced reassigned first_orders sent_elsewhere sent_again mean_ms " \
		"max_ms slow") \
	KIND(general_times, "decisions mean_ms median_ms p99_ms max_ms slow gestures orders sent_at_once held sent_later " \
		"replaced reassigned first_orders sent_elsewhere sent_again") \
	KIND(general_retreats, "started returned lost failed at_end unit_seconds trigger cut checks rated mean_ms max_ms") \
	KIND(general_retreat_inputs, "moment unit risk inputs") \
	KIND(slow_retreat, "ms units_ms neighbours_ms rate_ms log_ms orders_ms units rated neighbours sent") \
	KIND(pings_state, "on text") \
	KIND(ping, "ping label x z") \
	KIND(ping_held_back, "ping limit x z") \
	KIND(general_ping_eval, "moment probs cells ping cell p limit label x z") \
	KIND(tech_role, "position x z distance was") \
	KIND(unit_given, "unit_kind unit unit_def to to_role paid made given") \
	KIND(unit_not_given, "unit_kind unit unit_def to gives_up") \
	KIND(payment_sent, "unit_kind unit_def to to_role metal stored") \
	KIND(payment_not_sent, "unit_kind unit_def to metal") \
	KIND(payment_seen, "unit_kind payer by sent received price") \
	KIND(unified_model, "tag sha256 difficulty skill temperature cap_1s cap_10s cap_60s_opening cap_60s cap_5m") \
	KIND(unified_decision, "action shift keeps_selection units camera_x camera_z camera_distance camera_jumped x z " \
		"radius built target orders given nothing decision_ms") \
	KIND(unified_times, "decisions empty orders refused pauses failed_runs median_ms p99_ms max_ms") \
	KIND(release, "lines bytes flushes write_ms emit_ms dropped") \
	KIND(capped, "bytes")

enum class Kind {
#define REASON8_EVENT_ENUM(name, fields) name,
	REASON8_EVENT_KINDS(REASON8_EVENT_ENUM)
#undef REASON8_EVENT_ENUM
};

/* The name of a kind, as written. */
const char* KindName(Kind kind);

/* `text` as a JSON string, quotes included. */
std::string Quoted(std::string_view text);

/* `value` as the shortest JSON number that reads back as the same value; null
 * when it is not finite. */
std::string Number(double value);
std::string Number(float value);

/* A name with its spaces as underscores: an enum's text in the engine's log
 * ("help build") as the short string of the events ("help_build"). */
inline std::string Code(std::string_view text)
{
	std::string code(text);
	for (char& c : code) {
		c = c == ' ' ? '_' : c;
	}
	return code;
}

/* One line, built field by field and written when it goes out of scope:
 *
 *   events::Event(Id(), teamId, frame, events::Kind::order_wait).Int("unit", id).Int("frames", 300);
 *
 * A field is a key and a value; within Array or Object, Item adds a value
 * without a key, and End closes the innermost. Nothing is built when the file
 * is off. */
class Event {
public:
	Event(int skirmishAIId, int teamId, int frame, Kind kind);
	~Event();
	Event(const Event&) = delete;
	Event& operator=(const Event&) = delete;

	bool On() const { return on; }

	/* A field: an integer (any integer type), a number (float or double), a
	 * name or text, or a flag. */
	template <typename Integer>
	Event& Int(const char* key, Integer value)
	{
		static_assert(std::is_integral_v<Integer>, "Int takes an integer");
		if (on) {
			Key(key);
			PutInteger(static_cast<long long>(value));
		}
		return *this;
	}
	Event& Num(const char* key, double value);
	Event& Num(const char* key, float value);
	Event& Str(const char* key, std::string_view value);
	Event& Bool(const char* key, bool value);
	Event& Null(const char* key);
	Event& Array(const char* key);
	Event& Object(const char* key);
	Event& End();

	/* A value without a key, within Array. */
	template <typename Value>
	Event& Item(const Value& value)
	{
		if (!on) {
			return *this;
		}
		Separate();
		if constexpr (std::is_same_v<Value, bool>) {
			line += value ? "true" : "false";
		} else if constexpr (std::is_integral_v<Value>) {
			PutInteger(static_cast<long long>(value));
		} else if constexpr (std::is_floating_point_v<Value>) {
			line += Number(value);
		} else {
			line += Quoted(std::string_view(value));
		}
		return *this;
	}

	/* A list of numbers or names under `key`. */
	template <typename Values>
	Event& Items(const char* key, const Values& values)
	{
		if (!on) {
			return *this;
		}
		Array(key);
		for (const auto& value : values) {
			Item(value);
		}
		return End();
	}

private:
	void Key(const char* key);
	void Separate();
	void Emit();
	void PutInteger(long long value);

	bool on = false;
	std::string line;
	std::vector<bool> first;     // per open array or object: nothing in it yet
	std::vector<char> closing;   // what closes each open array or object
	long long started = 0;    // steady clock, nanoseconds
};

/* Where the file goes, under the engine's writable data directory, next to its
 * log and its demos. */
constexpr const char* DIRECTORY = "reason8/events";

/* What an AI that starts tells the events. */
struct Start {
	int skirmishAIId = -1;
	int teamId = -1;
	int frame = 0;
	std::string shortName;
	std::string engine;     // the engine it runs in
	std::string builtFor;   // the engine the library was built for
	std::string directory;  // DIRECTORY, located in the writable data directory; empty: none
	bool wanted = true;     // the AI option event_file is not off
	std::vector<std::pair<std::string, std::string>> options;  // the AI options to record
};

/* An AI starts: the first one opens the file in `start.directory` (unless it
 * is not wanted) and writes its "file" line; every one writes its "start"
 * line. Returns what the first one says in the engine's log: where the events
 * go, or why there are none; empty for the others. */
std::string Open(const Start& start);

/* Called on every frame: writes the buffer out when it holds enough or has
 * waited long enough. */
void Update(int frame);

/* The AI ends: writes its "release" line and the buffer; the last one closes
 * the file. */
void Close(int skirmishAIId, int teamId, int frame);

/* Whether lines are written. */
bool On();

/* The time spent writing the file so far. */
double WriteMilliseconds();

/* The file, empty when there is none. */
std::string Path();

/* A threat the general read (`general_threat`): its state frame, the
 * threat's first event, whether it is the team's own, its place as the size
 * was measured from it, the metal of the enemy army in sight within reach and
 * those units. */
struct GeneralThreat {
	int moment = 0;
	int threatFrame = 0;
	bool own = false;
	float x = 0.f, z = 0.f;
	double metal = 0.0;
	std::vector<int> enemies;
};

void WriteGeneralThreat(Event& line, const GeneralThreat& threat);

/* A structure the army's memory forgot as gone (`structure_forgotten`): the
 * coverage sample it was forgotten at, the place and type the team knew, the
 * frame it left sight and radar, the half side of the ground looked at, whether
 * the team saw it under water, the ground's height at its place, whether sonar
 * covered that ground, and the sight map's cells read: their size and first
 * column, first row, last column, last row. */
struct ForgottenStructure {
	int moment = 0;
	int unit = -1;
	std::string unitDef;
	float x = 0.f, z = 0.f;
	int until = 0;
	float half = 0.f;
	bool underWater = false;
	float ground = 0.f;
	bool sonar = false;
	float cell = 0.f;
	std::array<int, 4> cells{};
};

void WriteStructureForgotten(Event& line, const ForgottenStructure& forgotten);

/* For the tests: write into `path` without an engine, as Open would. */
bool OpenForTest(const std::string& path, std::size_t capBytes);
void CloseForTest();

}  // namespace reason8::events

#endif  // REASON8_EVENTS_H
