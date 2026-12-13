/* Reason8 player army controller; see PlayerController.h. GPL-2.0-or-later. */

#include "PlayerController.h"

#include "ArmyControl.h"
#include "ArmyTrees.h"
#include "ControlInputs.h"
#include "Events.h"
#include "Governor.h"
#include "Model.h"
#include "OnnxModel.h"
#include "Sha256.h"
#include "UnitClasses.h"

#include "CircuitAI.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using namespace control;

/* The models in the AI's folder, copied there by `reason8 bot build --army-control`. */
const char* const MODELS_DIR = "reason8/army_control";
const char* const MANIFEST_FILE = "manifest.json";
const char* const MANIFEST_FORMAT = "reason8.army-control/1";
/* The recommended starts of the maps, written there by the same build. */
const char* const STARTS_FILE = "starts.json";
const char* const STARTS_FORMAT = "reason8.army-starts/1";
constexpr int CLOCK_MEMORY = 32;
constexpr int CLOCK_CLASSES = 4;
const std::array<const char*, CLOCK_CLASSES> CLOCK_CLASS_NAMES = {
	"nothing", "other_command", "move_same_group", "move_new_group"};
constexpr int OTHER_COMMAND = 1;
constexpr int MOVE_NEW_GROUP = 3;
constexpr int FRAMES_PER_MINUTE = 60 * SECOND_FRAMES;
/* A unit with no order for this long counts as idle in the minute's line. */
constexpr int IDLE_FRAMES = 60 * SECOND_FRAMES;
/* A decision slower than this is a slow one (the bot check's limit). */
constexpr double SLOW_MS = 50.;
/* The candidates whose full inputs a log_inputs line has: the selected ones
 * first, then the lowest ids. */
constexpr std::size_t LOGGED_ROWS = 8;
/* Where a unit counts as in the middle: its distance to the nearest own start
 * over that to the own and the nearest enemy start, between these. */
constexpr double MIDDLE_FROM = 0.4;
constexpr double MIDDLE_TO = 0.6;
constexpr int MAX_UNITS = 32000;
constexpr float ARTILLERY_RANGE = 700.f;  // reason8.analysis.unit_classes.ARTILLERY_RANGE
constexpr float RAIDER_SPEED = 80.f;      // reason8.analysis.unit_classes.RAIDER_SPEED

bool OptionOn(const SSkirmishAICallback* engine, int id, const char* key)
{
	const char* value = engine->SkirmishAI_OptionValues_getValueByKey(id, key);
	return value == nullptr || *value == '\0' || std::strcmp(value, "off") != 0;
}

bool ReadJson(const std::string& path, Json::Value& document, std::string& error)
{
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		error = "cannot open " + path;
		return false;
	}
	std::stringstream text;
	text << file.rdbuf();
	Json::CharReaderBuilder builder;
	std::string errors;
	if (!Json::parseFromStream(builder, text, &document, &errors)) {
		error = path + ": " + errors;
		return false;
	}
	return true;
}

template <std::size_t N>
bool SameNames(const Json::Value& given, const std::array<const char*, N>& expected)
{
	if (!given.isArray() || given.size() != N) {
		return false;
	}
	for (std::size_t index = 0; index < N; ++index) {
		if (given[static_cast<Json::ArrayIndex>(index)].asString() != expected[index]) {
			return false;
		}
	}
	return true;
}

/* The seed of the game's random numbers in the start script (FixedRNGSeed),
 * else a hash of the whole script: the same start gives the same draws. */
std::uint64_t GameSeed(const char* script)
{
	const std::string text = script == nullptr ? "" : script;
	const std::string key = "FixedRNGSeed=";
	const std::size_t at = text.find(key);
	if (at != std::string::npos) {
		return std::strtoull(text.c_str() + at + key.size(), nullptr, 10);
	}
	return std::hash<std::string>()(text);
}

/* The number of ally teams and the size of the largest one, as the start
 * script lists its teams (reason8.game.positions.game_shape). */
std::pair<int, int> GameShape(const char* script)
{
	std::unordered_map<int, int> sizes;
	std::istringstream lines(script == nullptr ? "" : script);
	std::string line;
	bool inTeam = false;
	while (std::getline(lines, line)) {
		std::string lowered = line;
		std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
		const std::size_t open = lowered.find('[');
		if (open != std::string::npos) {
			inTeam = lowered.compare(open, 5, "[team") == 0;
		}
		const std::size_t ally = lowered.find("allyteam=");
		if (inTeam && ally != std::string::npos) {
			++sizes[std::atoi(lowered.c_str() + ally + 9)];
		}
	}
	int largest = 0;
	for (const auto& [allyTeam, size] : sizes) {
		largest = std::max(largest, size);
	}
	return {static_cast<int>(sizes.size()), largest};
}

/* What the controller learned of a friendly unit: where its life began. */
struct Known {
	int team = -1;
	float x = 0.f, z = 0.f;
	int fromFrame = 0;
	bool moves = false;
};

class PlayerController final : public ArmyController {
public:
	explicit PlayerController(CCircuitAI* circuit) : circuit(circuit)
	{
		const SSkirmishAICallback* engine = Engine();
		otherAsFight = OptionOn(engine, Id(), OTHER_AS_FIGHT_OPTION);
		clampGameTime = OptionOn(engine, Id(), CLAMP_GAME_TIME_OPTION);
		const char* inputs = engine->SkirmishAI_OptionValues_getValueByKey(Id(), LOG_INPUTS_OPTION);
		logInputs = inputs != nullptr && std::strcmp(inputs, "on") == 0;
		const char* script = engine->Game_getSetupScript(Id());
		random.seed(GameSeed(script) * 1000003ull + static_cast<std::uint64_t>(circuit->GetTeamId()));
		shape = GameShape(script);
		metalId = engine->getResourceByName(Id(), "Metal");
		width = static_cast<float>(engine->Map_getWidth(Id()) * 8);
		depth = static_cast<float>(engine->Map_getHeight(Id()) * 8);
		ready = LoadModels();
		LoadStarts();
		clockState.assign(CLOCK_MEMORY, 0.f);
	}

	void Update(int frame, ArmyControl& control) override
	{
		if (!ready) {
			return;
		}
		if (!swept) {
			swept = true;
			SweepTeam(frame);
		}
		if (IsPositionLineFrame(frame - 1)) {
			SamplePositions(frame - 1);
		}
		if (frame % SECOND_FRAMES == 0) {
			FollowIdle(frame, control);
		}
		CloseMinutes(frame, control);
		if (frame % INTERVAL_FRAMES == 0) {
			Decide(frame, control);
		}
	}

	void UnitChanged(int unitId, UnitChange change, int frame) override
	{
		if (!ready) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		switch (change) {
			case UnitChange::CREATED:
			case UnitChange::RECEIVED: {
				const int defId = engine->Unit_getDef(Id(), unitId);
				float position[3] = {0.f, 0.f, 0.f};
				engine->Unit_getPos(Id(), unitId, position);
				const float x = ExportPlace(position[0]), z = ExportPlace(position[2]);
				known[unitId] = {circuit->GetTeamId(), x, z, frame, TypeOf(defId).moves};
				if (change == UnitChange::CREATED && !starts.hasOwn && IsCommander(defId)) {
					starts.hasOwn = true;
					starts.own = {x, z, frame};
				}
				if (IsArmy(defId)) {
					roster.Arrived(unitId, defId, frame, x, z,
						change == UnitChange::RECEIVED && !engine->Unit_isBeingBuilt(Id(), unitId));
				}
				break;
			}
			case UnitChange::FINISHED:
				roster.Finished(unitId, frame);
				break;
			case UnitChange::DESTROYED:
			case UnitChange::GIVEN_AWAY:
				roster.Left(unitId, frame);
				positions.Forget(unitId);
				known.erase(unitId);
				idleSince.erase(unitId);
				break;
		}
	}

	void EnemySight(int enemyId, bool inSight, int) override
	{
		if (!inSight) {
			positions.Forget(enemyId);  // a line is the enemy's only while it stays in sight
		}
	}

	void Release(int frame) override
	{
		if (decisionMs.empty()) {
			return;
		}
		std::vector<double> sorted = decisionMs;
		std::sort(sorted.begin(), sorted.end());
		const auto quantile = [&sorted](double q) {
			return sorted.empty() ? 0. : sorted[std::min(sorted.size() - 1, static_cast<std::size_t>(q * sorted.size()))];
		};
		double sum = 0.;
		for (double ms : sorted) {
			sum += ms;
		}
		Event(events::Kind::control_times, frame)
			.Int("decisions", static_cast<long>(sorted.size()))
			.Num("mean_ms", sorted.empty() ? 0. : sum / sorted.size())
			.Num("median_ms", quantile(0.5))
			.Num("p99_ms", quantile(0.99))
			.Num("max_ms", sorted.empty() ? 0. : sorted.back())
			.Int("slow", totals.slow)
			.Int("gestures", totals.gestures)
			.Int("fights", totals.fights)
			.Int("clamped", totals.clamped);
		Log("totals: " + std::to_string(sorted.size()) + " decisions, " + std::to_string(totals.gestures)
			+ " gestures (" + std::to_string(totals.fights) + " attack-moves for the clock's other command), "
			+ std::to_string(totals.clamped) + " intervals with game time clamped at 20:00; slowest decision "
			+ std::to_string(sorted.empty() ? 0. : sorted.back()) + " ms");
	}

private:
	struct Minute {
		long intervals = 0;
		std::array<long, CLOCK_CLASSES> drawn{};
		long firstMoveDraws = 0;
		long gestures = 0;
		long fights = 0;
		long clamped = 0;
		long slow = 0;
		double sumMs = 0.;
		double maxMs = 0.;
	};

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }
	int Id() const { return circuit->GetSkirmishAIId(); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 army control: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	events::Event Event(events::Kind kind, int frame = -1) const
	{
		return events::Event(Id(), circuit->GetTeamId(), frame < 0 ? Engine()->Game_getCurrentFrame(Id()) : frame, kind);
	}

	std::string Folder() const
	{
		const char* folder = Engine()->SkirmishAI_Info_getValueByKey(Id(), SKIRMISH_AI_PROPERTY_DATA_DIR);
		return std::string(folder == nullptr ? "." : folder) + "/" + MODELS_DIR;
	}

	void Notice(const std::string& code, const std::string& text) const
	{
		Log(text);
		Event(events::Kind::notice).Str("code", code).Str("text", text);
	}

	/* The models and their manifest; false, with a notice, when one is missing
	 * or does not read as the controller writes its inputs: the army then
	 * keeps the orders its factories gave it. */
	bool LoadModels()
	{
		const std::string folder = Folder();
		std::string error;
		if (!ReadJson(folder + "/" + MANIFEST_FILE, manifest, error)) {
			Notice("control_models_missing", "no player army models (" + error + "): the army stands where its factories send it");
			return false;
		}
		const bool layout = manifest["format"].asString() == MANIFEST_FORMAT
			&& manifest["interval_frames"].asInt() == INTERVAL_FRAMES
			&& manifest["end_frame"].asInt() == TRAINED_END_FRAME
			&& SameNames(manifest["clock"]["inputs"]["history"], CLOCK_INPUT_NAMES)
			&& SameNames(manifest["first_move"]["inputs"]["history"], CLOCK_INPUT_NAMES)
			&& manifest["clock"]["inputs"]["state"].asInt() == CLOCK_MEMORY
			&& SameNames(manifest["selection"]["inputs"], SELECTION_INPUT_NAMES)
			&& SameNames(manifest["destination"]["inputs"]["features"], DESTINATION_FEATURE_NAMES)
			&& SameNames(manifest["destination"]["inputs"]["grid"], GRID_CHANNEL_NAMES)
			&& SameNames(manifest["destination"]["inputs"]["group"], GROUP_NAMES)
			&& manifest["destination"]["grid"].asInt() == GRID;
		if (!layout) {
			Notice("control_models_unknown", "the player army models' manifest does not match the inputs this library builds");
			return false;
		}
		cutoff = static_cast<float>(manifest["selection"]["cutoff"].asDouble());
		const auto load = [&](OnnxModel& model, const Json::Value& entry) {
			return model.Load(folder + "/" + entry["file"].asString(), error);
		};
		// the build recorded each file's hash; a model that is not the one built is not run
		for (const Json::Value* entry : {&manifest["clock"], &manifest["first_move"], &manifest["selection"]["state"],
				 &manifest["selection"]["replacement"], &manifest["destination"]}) {
			const std::string file = (*entry)["file"].asString();
			if (HashOf(folder + "/" + file).sha256 != (*entry)["sha256"].asString()) {
				Notice("control_models_unreadable", "the player army model " + file + " is not the one its manifest names");
				return false;
			}
		}
		const bool loaded = load(clock, manifest["clock"]) && load(firstMove, manifest["first_move"])
			&& stateTrees.Load(folder + "/" + manifest["selection"]["state"]["file"].asString(), error)
			&& replacementTrees.Load(folder + "/" + manifest["selection"]["replacement"]["file"].asString(), error)
			&& load(destination, manifest["destination"]);
		if (!loaded) {
			Notice("control_models_unreadable", "cannot read the player army models: " + error);
			return false;
		}
		Event(events::Kind::control_models)
			.Str("folder", MODELS_DIR)
			.Str("manifest_sha256", HashOf(folder + "/" + MANIFEST_FILE).sha256)
			.Str("clock_sha256", manifest["clock"]["sha256"].asString())
			.Str("first_move_sha256", manifest["first_move"]["sha256"].asString())
			.Str("selection_state_sha256", manifest["selection"]["state"]["sha256"].asString())
			.Str("selection_replacement_sha256", manifest["selection"]["replacement"]["sha256"].asString())
			.Str("destination_sha256", manifest["destination"]["sha256"].asString())
			.Bool("other_as_fight", otherAsFight)
			.Bool("clamp_game_time", clampGameTime)
			.Bool("log_inputs", logInputs);
		Log(std::string("the player army models command the army; stopgaps: other_as_fight ") + (otherAsFight ? "on" : "off")
			+ ", clamp_game_time " + (clampGameTime ? "on" : "off"));
		return true;
	}

	/* The map's recommended starts for the game's shape, which the destination
	 * sees; without them it sees none, as on a map the players had none for. */
	void LoadStarts()
	{
		if (!ready) {
			return;
		}
		const char* map = Engine()->Map_getName(Id());
		const std::string mapName = map == nullptr ? "" : map;
		Json::Value document;
		std::string error;
		if (!ReadJson(Folder() + "/" + STARTS_FILE, document, error) || document["format"].asString() != STARTS_FORMAT) {
			Notice("control_starts_missing", "no recommended starts (" + error + "): the destination sees none");
			return;
		}
		for (const Json::Value& layout : document["maps"][mapName]) {
			if (layout["teams"].asInt() != shape.first || layout["team_size"].asInt() != shape.second) {
				continue;
			}
			for (const Json::Value& side : layout["sides"]) {
				std::vector<std::array<float, 2>> points;
				for (const Json::Value& point : side) {
					const float x = point[0].asFloat(), z = point[1].asFloat();
					starts.publicStarts.push_back({x, z, 0});
					points.push_back({x, z});
				}
				sides.push_back(points);
			}
		}
		if (starts.publicStarts.empty()) {
			Notice("control_starts_missing", "no recommended starts of " + mapName + " for " + std::to_string(shape.first)
				+ " teams of " + std::to_string(shape.second) + ": the destination sees none");
		}
	}

	/* What the models read of a unit type, by the rules of
	 * reason8.analysis.unit_classes. */
	const UnitType& TypeOf(int defId)
	{
		const auto found = types.find(defId);
		if (found != types.end()) {
			return found->second;
		}
		const SSkirmishAICallback* engine = Engine();
		UnitType type;
		if (defId >= 0) {
			type.speed = engine->UnitDef_getSpeed(Id(), defId);
			type.moves = type.speed > 0.f;
			type.metal = engine->UnitDef_getCost(Id(), defId, metalId);
			for (int weapon : FightingWeapons(engine, Id(), defId)) {
				type.range = std::max(type.range, engine->WeaponDef_getRange(Id(), weapon));
			}
			std::string name = ENGINE_CLASS_NAMES.at(EngineUnitClass(engine, Id(), defId));
			commanders[defId] = name == "commander";
			if (name == "assault") {
				// the engine's classes do not tell these apart
				name = type.range >= ARTILLERY_RANGE ? "artillery" : type.speed >= RAIDER_SPEED ? "raider" : "assault";
			}
			for (std::size_t kind = 0; kind < ARMY_CLASSES.size(); ++kind) {
				if (name == ARMY_CLASSES[kind]) {
					type.armyClass = static_cast<int>(kind);
				}
			}
		}
		return types.emplace(defId, type).first->second;
	}

	bool IsArmy(int defId)
	{
		const UnitType& type = TypeOf(defId);
		return type.armyClass >= 0 && type.moves;
	}

	bool IsCommander(int defId)
	{
		TypeOf(defId);
		return commanders[defId];
	}

	/* The units the team had before the controller started. */
	void SweepTeam(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_UNITS);
		const int count = std::min(engine->getTeamUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < count; ++index) {
			const int unitId = ids[index];
			if (known.count(unitId) == 0 && engine->Unit_getHealth(Id(), unitId) > 0.f) {
				UnitChanged(unitId, UnitChange::CREATED, frame);
				if (!engine->Unit_isBeingBuilt(Id(), unitId)) {
					roster.Finished(unitId, frame);
				}
			}
		}
	}

	/* The export's position line at `lineFrame`: every finished unit that
	 * moves, of the team, its allies and the enemy in sight. */
	void SamplePositions(int lineFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> enemies(MAX_UNITS);
		enemies.resize(std::min(engine->getEnemyUnitsInRadarAndLos(Id(), enemies.data(), MAX_UNITS), MAX_UNITS));
		for (const std::vector<int>& units : {FriendlyUnits(), enemies}) {
			for (const int unitId : units) {
				const float health = engine->Unit_getHealth(Id(), unitId);
				const int defId = engine->Unit_getDef(Id(), unitId);
				if (health <= 0.f || defId < 0 || !TypeOf(defId).moves || engine->Unit_isBeingBuilt(Id(), unitId)) {
					continue;
				}
				float position[3];
				engine->Unit_getPos(Id(), unitId, position);
				positions.Add(unitId, lineFrame, ExportPlace(position[0]), ExportPlace(position[2]),
					ExportHealth(health, engine->Unit_getMaxHealth(Id(), unitId)));
			}
		}
	}

	/* The team's and its allies' units: the engine's friendly ones and the
	 * neutral ones of the ally team, as the game makes a unit neutral while
	 * it is being built. */
	std::vector<int> FriendlyUnits() const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_UNITS);
		const int friendly = std::min(engine->getFriendlyUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		std::vector<int> found(ids.begin(), ids.begin() + friendly);
		const int allyTeam = engine->Game_getMyAllyTeam(Id());
		const int neutral = std::min(engine->getNeutralUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < neutral; ++index) {
			if (engine->Unit_getAllyTeam(Id(), ids[index]) == allyTeam) {
				found.push_back(ids[index]);
			}
		}
		return found;
	}

	/* The team's and its allies' units alive at `frame`, each with the place
	 * and frame it was first seen at: its creation, within an interval, as the
	 * state export records it (the AI hears of its allies' units only by
	 * looking). An allied commander's first place is that team's start. */
	void KnowFriends(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		const int ownTeam = circuit->GetTeamId();
		const std::unordered_set<int> before(friends.begin(), friends.end());
		friends = FriendlyUnits();
		for (const int unitId : friends) {
			const int team = engine->Unit_getTeam(Id(), unitId);
			const auto found = known.find(unitId);
			// the AI is not told of its allies' losses: an id it did not see
			// on the last look is a new unit's, which may reuse a lost one's
			const bool seen = before.count(unitId) > 0 || (team == ownTeam && found != known.end());
			if (found != known.end() && found->second.team == team && seen) {
				continue;
			}
			if (found != known.end()) {
				positions.Forget(unitId);
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			const int defId = engine->Unit_getDef(Id(), unitId);
			const Known life{team, ExportPlace(position[0]), ExportPlace(position[2]), frame - 1, TypeOf(defId).moves};
			known.insert_or_assign(unitId, life);
			if (team != ownTeam && IsCommander(defId) && allyStarts.insert(team).second) {
				starts.allies.push_back({life.x, life.z, frame - 1});
			}
		}
	}

	/* The units on the battlefield one frame before `frame`: the team's and its
	 * allies' (KnowFriends at `frame`), and the enemy in sight. */
	std::vector<FieldUnit> Field(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<FieldUnit> field;
		const int ownTeam = circuit->GetTeamId();
		for (int unitId : friends) {
			const Known& life = known.at(unitId);
			field.push_back({unitId, life.team == ownTeam ? 0 : 1, life.moves, life.x, life.z, life.fromFrame});
		}
		std::vector<int> ids(MAX_UNITS);
		const int enemies = std::min(engine->getEnemyUnitsInRadarAndLos(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < enemies; ++index) {
			const int unitId = ids[index];
			if (engine->Unit_getHealth(Id(), unitId) <= 0.f) {
				positions.Forget(unitId);  // on radar only (or dying): not in sight
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), unitId);
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			field.push_back({unitId, 2, defId >= 0 && TypeOf(defId).moves, ExportPlace(position[0]),
				ExportPlace(position[2]), NO_FRAME});
		}
		return field;
	}

	/* The interval that starts at `frame`: the clock reads it, and the drawn
	 * class decides. */
	void Decide(int frame, ArmyControl& control)
	{
		const auto started = std::chrono::steady_clock::now();
		KnowFriends(frame);
		history.CloseBefore(frame, roster);
		std::array<float, CLOCK_INPUTS> inputs{};
		std::array<float, CLOCK_CLASSES> probabilities{};
		// the clock is called on every interval from frame 0, acting or not
		for (int start = lastInterval + INTERVAL_FRAMES; start <= frame; start += INTERVAL_FRAMES) {
			inputs = ClockInputs(start, TimeInput(start), history, roster.Counts(start));
			if (!RunClock(inputs, probabilities)) {
				return;
			}
			lastInterval = start;
		}
		const bool clamped = clampGameTime && frame > TRAINED_END_FRAME;
		++minute.intervals;
		minute.clamped += clamped;
		totals.clamped += clamped;
		int drawn = 0;
		float firstMoveChance = -1.f;
		if (!moved) {
			firstMoveChance = FirstMoveChance(inputs);
			++minute.firstMoveDraws;
			drawn = uniform(random) < firstMoveChance ? 2 : 0;
		} else {
			double draw = uniform(random), sum = 0.;
			drawn = CLOCK_CLASSES - 1;
			for (int kind = 0; kind < CLOCK_CLASSES; ++kind) {
				sum += probabilities[kind];
				if (draw < sum) {
					drawn = kind;
					break;
				}
			}
		}
		++minute.drawn[drawn];
		if (logInputs) {
			Event(events::Kind::control_clock_inputs, frame)
				.Items("inputs", inputs)
				.Items("p", probabilities)
				.Num("first_move_p", firstMoveChance);
		}
		const bool fight = drawn == OTHER_COMMAND && otherAsFight;
		if (drawn == 0 || (drawn == OTHER_COMMAND && !fight)) {
			Timed(started);
			return;
		}
		Act(frame, drawn, fight, clamped, firstMoveChance, probabilities, control, started);
	}

	int TimeInput(int frame) const { return clampGameTime ? std::min(frame, TRAINED_END_FRAME) : frame; }

	bool RunClock(const std::array<float, CLOCK_INPUTS>& inputs, std::array<float, CLOCK_CLASSES>& probabilities)
	{
		const std::vector<float> history(inputs.begin(), inputs.end());
		std::vector<std::vector<float>> outputs;
		std::string error;
		if (!clock.Run({OnnxModel::Tensor("history", history, {1, static_cast<std::int64_t>(CLOCK_INPUTS)}),
					OnnxModel::Tensor("state", clockState, {1, CLOCK_MEMORY})},
				{"probabilities", "next_state"}, outputs, error)
			|| outputs[0].size() != CLOCK_CLASSES || outputs[1].size() != CLOCK_MEMORY) {
			Fail("the clock failed: " + error);
			return false;
		}
		std::copy(outputs[0].begin(), outputs[0].end(), probabilities.begin());
		clockState = outputs[1];
		return true;
	}

	float FirstMoveChance(const std::array<float, CLOCK_INPUTS>& inputs)
	{
		const std::vector<float> history(inputs.begin(), inputs.end());
		std::vector<std::vector<float>> outputs;
		std::string error;
		if (!firstMove.Run({OnnxModel::Tensor("history", history, {1, static_cast<std::int64_t>(CLOCK_INPUTS)})},
				{"probability"}, outputs, error)
			|| outputs[0].size() != 1) {
			Fail("the first MOVE model failed: " + error);
			return 0.f;
		}
		return outputs[0][0];
	}

	/* A model that fails stops the controller for the rest of the game. */
	void Fail(const std::string& text)
	{
		ready = false;
		Notice("control_failed", text + "; the controller gives no more orders");
	}

	/* Which units, where, and the gesture. */
	void Act(int frame, int drawn, bool fight, bool clamped, float firstMoveChance,
		const std::array<float, CLOCK_CLASSES>& probabilities, ArmyControl& control,
		std::chrono::steady_clock::time_point started)
	{
		const int frameInput = TimeInput(frame);
		const std::vector<Candidate> candidates
			= SelectionCandidates(frame, frameInput, history, roster, positions, types);
		const bool replacement = drawn == MOVE_NEW_GROUP;
		const ArmyTrees& trees = replacement ? replacementTrees : stateTrees;
		// a player's MOVE reaches only units that can take an order: the
		// candidates include units still being built, which the training's
		// destinations never had
		std::vector<float> chances;
		std::vector<const Candidate*> selected;
		int best = -1;
		for (std::size_t index = 0; index < candidates.size(); ++index) {
			const float chance = trees.Probability(candidates[index].row.data());
			chances.push_back(chance);
			if (control.Units().count(candidates[index].unitId) == 0) {
				continue;
			}
			if (chance >= cutoff) {
				selected.push_back(&candidates[index]);
			}
			if (best < 0 || chance > chances[best]) {
				best = static_cast<int>(index);
			}
		}
		if (selected.empty() && best >= 0) {
			selected.push_back(&candidates[best]);  // the most likely, the lowest id among ties
		}
		events::Event decision = Event(events::Kind::control_decision, frame);
		decision.Str("model", moved ? "clock" : "first_move")
			.Items("p", probabilities)
			.Num("first_move_p", firstMoveChance)
			.Str("drawn", CLOCK_CLASS_NAMES[drawn])
			.Str("command", fight ? "fight" : "move")
			.Str("trees", replacement ? "replacement" : "state")
			.Int("candidates", static_cast<long>(candidates.size()))
			.Int("selected", static_cast<long>(selected.size()))
			.Bool("other_as_fight", fight)
			.Bool("clamped", clamped);
		if (selected.empty()) {
			decision.Int("given", 0).Num("ms", Timed(started));
			return;
		}
		const std::vector<FieldUnit> field = Field(frame);
		const DestinationInputs place
			= Destination(frame, frameInput, selected, history, positions, field, starts, width, depth);
		std::vector<float> points;
		if (!RunDestination(place, points)) {
			return;
		}
		reason8::Gesture gesture;
		gesture.command = fight ? reason8::Gesture::Command::ATTACK_MOVE : reason8::Gesture::Command::MOVE;
		for (std::size_t index = 0; index < selected.size(); ++index) {
			const float x = std::clamp(points[2 * index], 0.f, width), z = std::clamp(points[2 * index + 1], 0.f, depth);
			gesture.orders.push_back({selected[index]->unitId, x, z});
		}
		const std::vector<reason8::Gesture::Order> orders
			= gesture.orders.empty() ? std::vector<reason8::Gesture::Order>() : control.Give(gesture);
		std::vector<long> trips;
		std::vector<int> units;
		std::vector<float> places;
		const SSkirmishAICallback* engine = Engine();
		for (const reason8::Gesture::Order& order : orders) {
			float position[3];
			engine->Unit_getPos(Id(), order.unitId, position);
			trips.push_back(std::lround(std::hypot(order.x - position[0], order.z - position[2])));
			units.push_back(order.unitId);
			places.push_back(order.x);
			places.push_back(order.z);
			lastOrder[order.unitId] = frame;
			Remember(frame, fight, order);
		}
		const int given = static_cast<int>(orders.size());
		if (given > 0) {
			++minute.gestures;
			++totals.gestures;
			minute.fights += fight;
			totals.fights += fight;
			moved = moved || !fight;
		}
		if (logInputs) {
			LogMoveInputs(frame, replacement, candidates, chances, selected, place);
		}
		decision.Int("given", given).Items("units", units).Items("points", places).Items("trips", trips).Num("ms", Timed(started));
	}

	/* The order in the history at the frame the controller decided it, as a
	 * player's click is there at its frame: the governor may send it later,
	 * and the models would otherwise decide again what they decided already. */
	void Remember(int frame, bool fight, const reason8::Gesture::Order& order)
	{
		Packet packet;
		packet.frame = frame;
		packet.unitId = order.unitId;
		packet.command = fight ? "FIGHT" : "MOVE";
		packet.hasPoint = true;
		packet.x = order.x;
		packet.z = order.z;
		history.Add(packet, roster);
	}

	bool RunDestination(const DestinationInputs& place, std::vector<float>& points)
	{
		const auto units = static_cast<std::int64_t>(place.units);
		std::vector<std::vector<float>> outputs;
		std::string error;
		if (!destination.Run({OnnxModel::Tensor("grid", place.grid, {1, static_cast<std::int64_t>(GRID_CHANNELS), GRID, GRID}),
					OnnxModel::Tensor("group", place.group, {1, static_cast<std::int64_t>(GROUP_VALUES)}),
					OnnxModel::Tensor("features", place.features, {1, units, static_cast<std::int64_t>(DESTINATION_FEATURES)}),
					OnnxModel::Tensor("offset", place.offset, {1, units, 2}),
					OnnxModel::Bools("valid", place.valid, {1, units})},
				{"points"}, outputs, error)
			|| outputs[0].size() != 2 * place.units) {
			Fail("the destination network failed: " + error);
			return false;
		}
		points = outputs[0];
		return true;
	}

	/* The inputs of a gesture for `reason8 bot check --state`: every
	 * candidate's id, the full rows of a few, the sums and missing values of
	 * each input over all of them, and the destination's inputs. */
	void LogMoveInputs(int frame, bool replacement, const std::vector<Candidate>& candidates,
		const std::vector<float>& chances, const std::vector<const Candidate*>& selected,
		const DestinationInputs& place) const
	{
		std::vector<int> ids, chosen;
		std::array<double, SELECTION_INPUTS> sums{};
		std::array<long, SELECTION_INPUTS> missing{};
		for (const Candidate& candidate : candidates) {
			ids.push_back(candidate.unitId);
			for (std::size_t input = 0; input < SELECTION_INPUTS; ++input) {
				if (std::isnan(candidate.row[input])) {
					++missing[input];
				} else {
					sums[input] += candidate.row[input];
				}
			}
		}
		std::vector<const Candidate*> logged(selected.begin(), selected.begin() + std::min(selected.size(), LOGGED_ROWS));
		for (const Candidate* candidate : selected) {
			chosen.push_back(candidate->unitId);
		}
		for (std::size_t index = 0; index < candidates.size() && logged.size() < LOGGED_ROWS; ++index) {
			if (std::find(logged.begin(), logged.end(), &candidates[index]) == logged.end()) {
				logged.push_back(&candidates[index]);
			}
		}
		events::Event line = Event(events::Kind::control_move_inputs, frame);
		line.Str("trees", replacement ? "replacement" : "state")
			.Items("candidates", ids)
			.Items("chances", chances)
			.Items("selected", chosen)
			.Items("sums", sums)
			.Items("missing", missing)
			.Array("rows");
		for (const Candidate* candidate : logged) {
			line.Object(nullptr).Int("unit", candidate->unitId).Items("row", candidate->row).End();
		}
		line.End().Items("group", place.group).Items("features", place.features).Array("grid");
		for (std::size_t cell = 0; cell < place.grid.size(); ++cell) {
			if (place.grid[cell] != 0) {
				line.Array(nullptr)
					.Item(static_cast<int>(cell / (GRID * GRID)))
					.Item(static_cast<int>(cell / GRID % GRID))
					.Item(static_cast<int>(cell % GRID))
					.Item(static_cast<int>(place.grid[cell]))
					.End();
			}
		}
		line.End();
	}

	double Timed(std::chrono::steady_clock::time_point started)
	{
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
		decisionMs.push_back(ms);
		minute.sumMs += ms;
		minute.maxMs = std::max(minute.maxMs, ms);
		if (ms > SLOW_MS) {
			++minute.slow;
			++totals.slow;
		}
		return ms;
	}

	/* Which of the task's units have stood without a command since when. */
	void FollowIdle(int frame, ArmyControl& control)
	{
		const SSkirmishAICallback* engine = Engine();
		for (int unitId : control.Units()) {
			if (engine->Unit_getCurrentCommands(Id(), unitId) == 0) {
				idleSince.try_emplace(unitId, frame);
			} else {
				idleSince.erase(unitId);
			}
		}
	}

	void CloseMinutes(int frame, ArmyControl& control)
	{
		while (minuteIndex < frame / FRAMES_PER_MINUTE) {
			LogMinute(frame, control);
		}
	}

	/* Where the army's metal is, by how near a unit is to the own side's
	 * starts against the enemy's (the map's recommended starts, else the own
	 * start and its mirror through the map's middle), and the minute's
	 * decisions. */
	void LogMinute(int frame, ArmyControl& control)
	{
		++minuteIndex;
		const SSkirmishAICallback* engine = Engine();
		std::vector<std::array<float, 2>> ownSide, enemySide;
		const float ownX = starts.hasOwn ? starts.own.x : width / 2.f, ownZ = starts.hasOwn ? starts.own.z : depth / 2.f;
		std::size_t nearestSide = sides.size();
		double nearest = std::numeric_limits<double>::infinity();
		for (std::size_t side = 0; side < sides.size(); ++side) {
			for (const auto& point : sides[side]) {
				const double distance = std::hypot(point[0] - ownX, point[1] - ownZ);
				if (distance < nearest) {
					nearest = distance;
					nearestSide = side;
				}
			}
		}
		for (std::size_t side = 0; side < sides.size(); ++side) {
			auto& into = side == nearestSide ? ownSide : enemySide;
			into.insert(into.end(), sides[side].begin(), sides[side].end());
		}
		if (ownSide.empty() || enemySide.empty()) {
			ownSide = {{ownX, ownZ}};
			enemySide = {{width - ownX, depth - ownZ}};
		}
		const auto nearestOf = [](const std::vector<std::array<float, 2>>& points, float x, float z) {
			double best = std::numeric_limits<double>::infinity();
			for (const auto& point : points) {
				best = std::min(best, static_cast<double>(std::hypot(point[0] - x, point[1] - z)));
			}
			return best;
		};
		double ownMetal = 0., middleMetal = 0., enemyMetal = 0.;
		long neverOrdered = 0, idle = 0;
		for (int unitId : control.Units()) {
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			const double toOwn = nearestOf(ownSide, position[0], position[2]);
			const double toEnemy = nearestOf(enemySide, position[0], position[2]);
			const double share = toOwn + toEnemy > 0. ? toOwn / (toOwn + toEnemy) : 0.;
			const double metal = TypeOf(engine->Unit_getDef(Id(), unitId)).metal;
			(share < MIDDLE_FROM ? ownMetal : share > MIDDLE_TO ? enemyMetal : middleMetal) += metal;
			neverOrdered += lastOrder.count(unitId) == 0;
			const auto since = idleSince.find(unitId);
			idle += since != idleSince.end() && frame - since->second >= IDLE_FRAMES;
		}
		Event(events::Kind::control_army_minute, frame)
			.Int("minute", minuteIndex)
			.Int("units", static_cast<long>(control.Units().size()))
			.Num("metal_own_half", ownMetal)
			.Num("metal_middle", middleMetal)
			.Num("metal_enemy_half", enemyMetal)
			.Int("never_ordered", neverOrdered)
			.Int("idle_60s", idle)
			.Int("intervals", minute.intervals)
			.Items("drawn", minute.drawn)
			.Int("first_move_draws", minute.firstMoveDraws)
			.Int("gestures", minute.gestures)
			.Int("fights", minute.fights)
			.Int("clamped", minute.clamped)
			.Num("mean_ms", minute.intervals > 0 ? minute.sumMs / minute.intervals : 0.)
			.Num("max_ms", minute.maxMs)
			.Int("slow", minute.slow);
		minute = Minute();
	}

	CCircuitAI* circuit;
	bool ready = false;
	bool swept = false;
	bool otherAsFight = true;
	bool clampGameTime = true;
	bool logInputs = false;
	bool moved = false;  // the controller gave its first MOVE
	int metalId = -1;
	float width = 0.f, depth = 0.f;
	std::pair<int, int> shape;
	Json::Value manifest;
	float cutoff = 0.5f;
	OnnxModel clock, firstMove, destination;
	ArmyTrees stateTrees, replacementTrees;
	std::vector<float> clockState;
	int lastInterval = -INTERVAL_FRAMES;
	std::mt19937_64 random;
	std::uniform_real_distribution<double> uniform{0., 1.};
	History history;
	Roster roster;
	PositionLog positions;
	Starts starts;
	std::vector<std::vector<std::array<float, 2>>> sides;  // the recommended starts by side
	std::unordered_set<int> allyStarts;                     // allied teams whose start is known
	std::vector<int> friends;                               // KnowFriends' units, alive
	std::unordered_map<int, UnitType> types;
	std::unordered_map<int, bool> commanders;
	std::unordered_map<int, Known> known;
	std::unordered_map<int, int> lastOrder;  // frame of the controller's last order to a unit
	std::unordered_map<int, int> idleSince;
	std::vector<double> decisionMs;
	int minuteIndex = 0;
	Minute minute;
	struct {
		long gestures = 0;
		long fights = 0;
		long clamped = 0;
		long slow = 0;
	} totals;
};

}  // namespace

void StartPlayerController(CCircuitAI* circuit)
{
	const int id = circuit->GetSkirmishAIId();
	ArmyControlMode mode;
	ParseArmyControl(EngineCallback(id)->SkirmishAI_OptionValues_getValueByKey(id, ARMY_CONTROL_OPTION), mode);
	if (mode == ArmyControlMode::PLAYER) {
		SetArmyController(id, std::make_unique<PlayerController>(circuit));
	}
}

}  // namespace reason8
