/* Reason8 army general controller; see GeneralController.h. GPL-2.0-or-later. */

#include "GeneralController.h"

#include "ArmyControl.h"
#include "ArmyTrees.h"
#include "ControlInputs.h"
#include "ControlSetup.h"
#include "Events.h"
#include "GeneralInputs.h"
#include "Governor.h"
#include "Model.h"
#include "OnnxModel.h"
#include "RetreatInputs.h"
#include "RetreatOrders.h"
#include "Sha256.h"
#include "TeamNews.h"

#include "CircuitAI.h"
#include "module/BuilderManager.h"
#include "module/FactoryManager.h"
#include "setup/SetupManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"
#include "util/math/Geometry.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"
#include "Sim/Units/CommandAI/Command.h"

#include "json/json.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using control::ExportPlace;
using control::IsPositionLineFrame;
using control::PositionLog;
using namespace general;

/* The general in the AI's folder, copied there by `reason8 bot build --army-general`. */
const char* const MODELS_DIR = "reason8/army_general";
const char* const MANIFEST_FILE = "manifest.json";
const char* const MANIFEST_FORMAT = "reason8.army-general/2";
constexpr int HORIZONS = 3;
constexpr int FRAMES_PER_MINUTE = 60 * SECOND;
/* A unit with no order for this long counts as idle in the minute's line. */
constexpr int IDLE_FRAMES = 60 * SECOND;
constexpr int RETREAT_CHECK_FRAMES = SECOND / 2;
/* A unit going back is matched again over this share of its health, as BARb's
 * fighters rejoin (a stopgap for the officer). */
constexpr float RETURN_HEALTH = 0.98f;
/* A decision slower than this is a slow one (the bot check's limit). */
constexpr double SLOW_MS = 50.;
/* Enemy army in sight within this of a threat's first event is its size
 * (reason8.context.army.THREAT_REACH). */
constexpr float THREAT_REACH = 1200.f;
/* Where a unit counts as in the middle: its way to the enemy between these
 * (the central fifth). */
constexpr double MIDDLE_FROM = 0.4;
constexpr double MIDDLE_TO = 0.6;
constexpr int MAX_UNITS = 32000;
/* A unit begun this near a factory of the team is the factory's: it is built
 * inside the factory's footprint. */
constexpr float FACTORY_REACH = 160.f;
/* A MOVE in a new unit's queue this near a rally point is the rally point's:
 * the engine moves each copy it gives a new unit by up to 2 pi map units on
 * each axis. */
constexpr float RALLY_REACH = 12.f;

/* What the general counts a unit def as (the manifest's unit_classes.json). */
struct Kind {
	float metal = 0.f;
	bool army = false;
	int armyClass = -1;  // among CLASS_NAMES, for the army
	int placedClass = -1;
	bool scout = false;
	bool extractor = false;
	bool builder = false;
	bool commander = false;
	bool structure = false;
	bool factory = false;
	bool moves = false;
	bool critter = false;  // Gaia's animals
};

/* What the controller learned of a friendly unit: where its life began. */
struct Known {
	int team = -1;
	float x = 0.f, z = 0.f;
	int fromFrame = 0;
};

/* An order of the matching that the governor held: it is sent later, or
 * replaced by a newer one before it is. */
struct Held {
	int decided = 0;
	int gesture = 0;
};

struct GestureState {
	int held = 0;
	int sentLater = 0;
	int replaced = 0;
	int gone = 0;
};

/* A rally point given to a factory: the grid cell it is for and the place
 * sent, the nearest to the cell's centre a unit leaving the factory reaches. */
struct RallyPoint {
	int cell = -1;
	int placedClass = -1;  // the class it is for
	float x = 0.f, z = 0.f;
};

std::string Base64(std::span<const std::uint8_t> bytes)
{
	static const char* const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string text;
	text.reserve((bytes.size() + 2) / 3 * 4);
	for (std::size_t at = 0; at < bytes.size(); at += 3) {
		const std::uint32_t chunk = (static_cast<std::uint32_t>(bytes[at]) << 16)
			| (at + 1 < bytes.size() ? static_cast<std::uint32_t>(bytes[at + 1]) << 8 : 0u)
			| (at + 2 < bytes.size() ? static_cast<std::uint32_t>(bytes[at + 2]) : 0u);
		text += ALPHABET[(chunk >> 18) & 63u];
		text += ALPHABET[(chunk >> 12) & 63u];
		text += at + 1 < bytes.size() ? ALPHABET[(chunk >> 6) & 63u] : '=';
		text += at + 2 < bytes.size() ? ALPHABET[chunk & 63u] : '=';
	}
	return text;
}

/* Every team's start in the start script ([teamN] with StartPosX and
 * StartPosZ, as `reason8.bot.game` writes it). */
std::vector<Start> ScriptStarts(const char* script)
{
	std::string text = script == nullptr ? "" : script;
	std::ranges::transform(text, text.begin(), [](unsigned char c) { return std::tolower(c); });
	std::vector<Start> starts;
	const auto valueOf = [&text](std::size_t from, std::size_t to, const std::string& key, double& value) {
		const std::size_t at = text.find(key, from);
		if (at == std::string::npos || at >= to) {
			return false;
		}
		value = std::strtod(text.c_str() + at + key.size(), nullptr);
		return true;
	};
	for (std::size_t at = text.find("[team"); at != std::string::npos; at = text.find("[team", at + 1)) {
		const std::size_t end = std::min(text.find('[', at + 1), text.size());
		Start start;
		start.team = std::atoi(text.c_str() + at + 5);
		double ally = 0., x = 0., z = 0.;
		if (valueOf(at, end, "allyteam=", ally) && valueOf(at, end, "startposx=", x) && valueOf(at, end, "startposz=", z)) {
			start.allyTeam = static_cast<int>(ally);
			start.x = static_cast<float>(x);
			start.z = static_cast<float>(z);
			starts.push_back(start);
		}
	}
	return starts;
}

class GeneralController final : public ArmyController {
public:
	explicit GeneralController(CCircuitAI* circuit) : circuit(circuit)
	{
		const SSkirmishAICallback* engine = Engine();
		clampGameTime = OptionOn(engine, Id(), CLAMP_GAME_TIME_OPTION);
		rallyOn = OptionOn(engine, Id(), FACTORY_RALLY_OPTION);
		const char* inputs = engine->SkirmishAI_OptionValues_getValueByKey(Id(), LOG_INPUTS_OPTION);
		logInputs = inputs != nullptr && std::strcmp(inputs, "on") == 0;
		const char* retreatMode = engine->SkirmishAI_OptionValues_getValueByKey(Id(), GENERAL_RETREAT_OPTION);
		learnedOn = retreatMode == nullptr || *retreatMode == '\0' || std::strcmp(retreatMode, "learned") == 0;
		unknownRetreat = retreatMode != nullptr && *retreatMode != '\0' && !learnedOn && std::strcmp(retreatMode, "off") != 0;
		const char* script = engine->Game_getSetupScript(Id());
		allyTeam = engine->Game_getMyAllyTeam(Id());
		gaiaTeam = engine->Game_getTeams(Id()) - 1;  // BAR appends Gaia after the playing teams
		width = static_cast<float>(engine->Map_getWidth(Id()) * 8);
		depth = static_cast<float>(engine->Map_getHeight(Id()) * 8);
		const char* map = engine->Map_getName(Id());
		mapName = map == nullptr ? "" : map;
		starts = ScriptStarts(script);
		ready = LoadModel() && SetUpMap();
		if (unknownRetreat) {
			Notice("general_retreat_unknown", "unknown value of the AI option general_retreat: no unit goes back by the trees");
		}
		learnedOn = learnedOn && ready && LoadRetreat();
		if (ready && rallyOn) {
			KeepArmyQueues();
		}
		if (ready) {
			++news::Of(allyTeam).subscribers;
			subscribed = true;
			LogModels();
		}
	}

	/* BARb sets the repair level of every unit it finishes without shift,
	 * which for a unit that cannot fly (it has no such state) clears its queue
	 * and with it the rally order the unit left the factory with. The governor
	 * drops that command to the army units the general places that cannot fly;
	 * the level only matters to aircraft. */
	void KeepArmyQueues()
	{
		const SSkirmishAICallback* engine = Engine();
		std::unordered_set<int> grounded;
		for (const auto& [defId, kind] : kinds) {
			if (kind.placedClass >= 0 && !engine->UnitDef_isAbleToFly(Id(), defId)) {
				grounded.insert(defId);
			}
		}
		const int skirmishAIId = Id();
		SetCommandDrop(skirmishAIId, [engine, skirmishAIId, grounded = std::move(grounded), dropped = repairLevelsDropped](int topic, const void* data) {
			if (topic != COMMAND_UNIT_SET_AUTO_REPAIR_LEVEL) {
				return false;
			}
			const int unitId = static_cast<const SSetAutoRepairLevelUnitCommand*>(data)->unitId;
			if (unitId < 0 || !grounded.contains(engine->Unit_getDef(skirmishAIId, unitId))) {
				return false;
			}
			++*dropped;
			return true;
		});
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
		const int stateFrame = frame - 1;  // the moment, as the state export has it
		if (stateFrame >= 0 && IsPositionLineFrame(stateFrame)) {
			KnowFriends(frame);
			SamplePositions(stateFrame);
			LookForSightings(stateFrame);
		}
		if (stateFrame >= 0 && stateFrame % SNAPSHOT_FRAMES == 0) {
			FindArrivals(stateFrame);
		}
		ReadNews(stateFrame);
		if (frame % SECOND == 0) {
			FollowIdle(frame, control);
		}
		CloseMinutes(frame, control);
		if (learnedOn && stateFrame >= 0 && stateFrame % RETREAT_CHECK_FRAMES == 0) {
			RateHits(frame, stateFrame, control);
		}
		if (rallyOn && !begun.empty()) {
			RallyBegun(frame, stateFrame, control);
		}
		bool tick = false;
		unsigned kinds = 0;
		if (stateFrame > 0 && moments.Due(stateFrame, tick, kinds)) {
			Decide(frame, stateFrame, tick, kinds, control);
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
				float position[3] = {0.f, 0.f, 0.f};
				engine->Unit_getPos(Id(), unitId, position);
				known[unitId] = {circuit->GetTeamId(), ExportPlace(position[0]), ExportPlace(position[2]), frame};
				positions.Forget(unitId);
				if (change == UnitChange::RECEIVED && !engine->Unit_isBeingBuilt(Id(), unitId)) {
					Finished(unitId, frame);
				}
				const int defId = engine->Unit_getDef(Id(), unitId);
				if (change == UnitChange::CREATED && rallyOn && defId >= 0 && KindOf(defId).moves
					&& engine->Unit_isBeingBuilt(Id(), unitId)) {
					begun.push_back(unitId);
				}
				break;
			}
			case UnitChange::FINISHED:
				Finished(unitId, frame);
				break;
			case UnitChange::DESTROYED:
			case UnitChange::GIVEN_AWAY:
				positions.Forget(unitId);
				known.erase(unitId);
				finishedAt.erase(unitId);
				idleSince.erase(unitId);
				assigned.erase(unitId);
				sentTo.erase(unitId);
				lastOrder.erase(unitId);
				Resolve(unitId, &GestureState::gone);
				hits.erase(unitId);
				factories.erase(unitId);
				rallies.erase(unitId);
				making.erase(unitId);
				adopted.erase(unitId);
				if (const int since = retreats.Forget(unitId); since >= 0) {
					retreatFrames += frame - since;
					++retreatsLost;
				}
				break;
		}
	}

	void EnemySight(int enemyId, bool inSight, int frame) override
	{
		if (!ready) {
			return;
		}
		if (!inSight) {
			positions.Forget(enemyId);  // a line is the enemy's only while it stays in sight
			counted.erase(enemyId);
			return;
		}
		Sighted(enemyId, frame);
	}

	/* Enemy damage to a unit the learned retreat rates, as the state export
	 * counts it: no paralysis, and not by the team or its allies. An attacker
	 * out of sight is -1 to the AI; a weapon's hit then counts as the enemy's. */
	void UnitDamaged(const UnitDamage& damage, int frame) override
	{
		if (!learnedOn || damage.paralyzer || !(damage.damage > 0.f)) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const bool enemy = damage.attackerId >= 0
			? engine->Unit_getAllyTeam(Id(), damage.attackerId) != allyTeam && engine->Unit_getTeam(Id(), damage.attackerId) != gaiaTeam
			: damage.weaponDefId >= 0;
		if (!enemy) {
			return;
		}
		const int defId = engine->Unit_getDef(Id(), damage.unitId);
		if (defId >= 0 && RetreatTypeOf(defId).classIndex != 0 && !engine->Unit_isBeingBuilt(Id(), damage.unitId)) {
			hits[damage.unitId].Damaged(frame, damage.damage);
		}
	}

	void OrderSent(int unitId, int /*frame*/) override { Resolve(unitId, &GestureState::sentLater); }

	void OrderRejected(int unitId, int frame) override
	{
		Resolve(unitId, &GestureState::gone);
		RecordFailure(retreats.Failed(unitId, frame), frame);
	}

	void MoveFailed(int unitId, ArmyControl& control) override
	{
		if (!retreats.Contains(unitId)) {
			return;
		}
		const auto base = circuit->GetSetupManager()->GetBasePos();
		const int frame = Engine()->Game_getCurrentFrame(Id());
		RecordFailure(retreats.MoveFailed(control, {unitId, base.x, base.z}, GovernorHolds(Id(), unitId), frame), frame);
	}

	void Release(int frame) override
	{
		if (subscribed && --news::Of(allyTeam).subscribers == 0) {
			news::Boards().erase(allyTeam);
		}
		subscribed = false;
		if (learnedOn) {
			retreatFrames += retreats.Frames(frame);
			double sumMs = 0., maxMs = 0.;
			for (const double ms : retreatMs) {
				sumMs += ms;
				maxMs = std::max(maxMs, ms);
			}
			Event(events::Kind::general_retreats, frame)
				.Int("started", retreatsStarted)
				.Int("returned", retreatsReturned)
				.Int("lost", retreatsLost)
				.Int("failed", retreatsFailed)
				.Int("at_end", retreats.Count())
				.Num("unit_seconds", static_cast<double>(retreatFrames) / SECOND)
				.Str("trigger", "learned")
				.Num("cut", retreatCut.value)
				.Int("checks", static_cast<long>(retreatMs.size()))
				.Int("rated", ratedHits)
				.Num("mean_ms", retreatMs.empty() ? 0. : sumMs / static_cast<double>(retreatMs.size()))
				.Num("max_ms", maxMs);
		}
		if (rallyOn) {
			double sumMs = 0., maxMs = 0.;
			for (const double ms : rallyMs) {
				sumMs += ms;
				maxMs = std::max(maxMs, ms);
			}
			Event(events::Kind::general_rallies, frame)
				.Int("set", rallyTotals.set)
				.Int("cleared", rallyTotals.cleared)
				.Int("adopted", rallyTotals.adopted)
				.Int("kept", rallyTotals.kept)
				.Int("moved", rallyTotals.moved)
				.Int("repair_levels_dropped", *repairLevelsDropped)
				.Int("runs", static_cast<long>(rallyMs.size()))
				.Num("mean_ms", rallyMs.empty() ? 0. : sumMs / static_cast<double>(rallyMs.size()))
				.Num("max_ms", maxMs);
		}
		if (decisionMs.empty()) {
			return;
		}
		std::vector<double> sorted = decisionMs;
		std::ranges::sort(sorted);
		const auto quantile = [&sorted](double q) {
			return sorted[std::min(sorted.size() - 1, static_cast<std::size_t>(q * sorted.size()))];
		};
		double sum = 0.;
		for (double ms : sorted) {
			sum += ms;
		}
		Event(events::Kind::general_times, frame)
			.Int("decisions", static_cast<long>(sorted.size()))
			.Num("mean_ms", sum / sorted.size())
			.Num("median_ms", quantile(0.5))
			.Num("p99_ms", quantile(0.99))
			.Num("max_ms", sorted.back())
			.Int("slow", totals.slow)
			.Int("gestures", totals.gestures)
			.Int("orders", totals.orders)
			.Int("sent_at_once", totals.sentAtOnce)
			.Int("held", totals.held)
			.Int("sent_later", totals.sentLater)
			.Int("replaced", totals.replaced)
			.Int("reassigned", totals.reassigned)
			.Int("first_orders", totals.firstOrders)
			.Int("sent_elsewhere", totals.sentElsewhere)
			.Int("sent_again", totals.sentAgain)
			.Int("clamped", totals.clamped);
		Log("totals: " + std::to_string(sorted.size()) + " decisions, " + std::to_string(totals.gestures) + " gestures of "
			+ std::to_string(totals.orders) + " orders (" + std::to_string(totals.held) + " held by the governor, "
			+ std::to_string(totals.replaced) + " of them replaced before they were sent); slowest decision "
			+ std::to_string(sorted.back()) + " ms");
	}

private:
	struct Minute {
		long decisions = 0;
		long ticks = 0;
		long gestures = 0;
		long orders = 0;
		long sentAtOnce = 0;
		long held = 0;
		long sentLater = 0;
		long replaced = 0;
		long clamped = 0;
		long slow = 0;
		long reassigned = 0;
		long firstOrders = 0;
		long sentElsewhere = 0;
		long sentAgain = 0;
		double sumMs = 0.;
		double maxMs = 0.;
	};

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }
	int Id() const { return circuit->GetSkirmishAIId(); }
	int Team() const { return circuit->GetTeamId(); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 army general: team " + std::to_string(Team()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	events::Event Event(events::Kind kind, int frame = -1) const
	{
		return events::Event(Id(), Team(), frame < 0 ? Engine()->Game_getCurrentFrame(Id()) : frame, kind);
	}

	void Notice(const std::string& code, const std::string& text) const
	{
		Log(text);
		Event(events::Kind::notice).Str("code", code).Str("text", text);
	}

	std::string Folder() const
	{
		const char* folder = Engine()->SkirmishAI_Info_getValueByKey(Id(), SKIRMISH_AI_PROPERTY_DATA_DIR);
		return std::string(folder == nullptr ? "." : folder) + "/" + MODELS_DIR;
	}

	/* The network, its manifest and its tables; false, with a notice, when one
	 * is missing or does not read as this library builds its inputs: the army
	 * then keeps the orders its factories gave it. */
	bool LoadModel() try
	{
		const std::string folder = Folder();
		std::string error;
		if (!ReadJson(folder + "/" + MANIFEST_FILE, manifest, error)) {
			Notice("general_missing", "no army general (" + error + "): the army stands where its factories send it");
			return false;
		}
		const Json::Value& settings = manifest["settings"];
		const bool layout = manifest["format"].asString() == MANIFEST_FORMAT && manifest["cell"].asInt() == CELL
			&& manifest["side"].asInt() == SIDE && manifest["played_horizon"].asInt() == 60 * SECOND
			&& manifest["horizons"].size() == HORIZONS && manifest["horizons"][1].asInt() == 60 * SECOND
			&& (SameNames(manifest["classes"], CLASS_NAMES) || SameNames(manifest["classes"], PLACED_CLASS_NAMES))
			&& SameNames(manifest["channels"]["cells"], CELL_CHANNEL_NAMES)
			&& SameNames(manifest["channels"]["static"], STATIC_NAMES)
			&& SameNames(manifest["channels"]["global"], GLOBAL_NAMES)
			&& SameNames(manifest["moment_kinds"], MOMENT_KIND_NAMES) && settings["tick_frames"].asInt() == TICK_FRAMES
			&& settings["last_frame"].asInt() == LAST_FRAME && settings["debounce_frames"].asInt() == DEBOUNCE_FRAMES
			&& settings["snapshot_frames"].asInt() == SNAPSHOT_FRAMES && settings["arrival_frames"].asInt() == ARRIVAL_FRAMES
			&& settings["arrival_share"].asFloat() == ARRIVAL_SHARE && settings["arrival_metal"].asFloat() == ARRIVAL_METAL
			&& settings["big_metal"].asFloat() == BIG_METAL && settings["loss_frames"].asInt() == LOSS_FRAMES
			&& settings["damage_frames"].asInt() == DAMAGE_FRAMES && settings["event_frames"].asInt() == EVENT_FRAMES
			&& settings["event_half_life_frames"].asInt() == EVENT_HALF_LIFE_FRAMES;
		if (!layout) {
			Notice("general_unknown", "the army general's manifest does not match the inputs this library builds");
			return false;
		}
		for (const char* key : {"general", "unit_classes", "maps"}) {
			const std::string file = manifest[key]["file"].asString();
			if (HashOf(folder + "/" + file).sha256 != manifest[key]["sha256"].asString()) {
				Notice("general_unreadable", "the army general's " + file + " is not the one its manifest names");
				return false;
			}
		}
		Json::Value classes, maps;
		if (!ReadJson(folder + "/" + manifest["unit_classes"]["file"].asString(), classes, error)
			|| !ReadJson(folder + "/" + manifest["maps"]["file"].asString(), maps, error)
			|| !network.Load(folder + "/" + manifest["general"]["file"].asString(), error)) {
			Notice("general_unreadable", "cannot read the army general: " + error);
			return false;
		}
		placedClasses = manifest["classes"].size();
		ReadKinds(classes);
		for (const Json::Value& spot : maps["metal_spots"][mapName]) {
			spots.push_back({spot[0].asFloat(), spot[1].asFloat()});
		}
		if (spots.empty()) {
			Notice("general_no_spots", "the army general knows no metal spots of " + mapName + ": it sees none");
		}
		return true;
	} catch (const std::exception& exception) {
		Notice("general_unreadable", std::string("invalid model data: ") + exception.what());
		return false;
	}

	void ReadKinds(const Json::Value& classes)
	{
		const SSkirmishAICallback* engine = Engine();
		const int unitDefinitionCount = engine->getUnitDefs(Id(), nullptr, 0);
		std::vector<int> ids(static_cast<std::size_t>(std::max(unitDefinitionCount, 0)));
		engine->getUnitDefs(Id(), ids.data(), unitDefinitionCount);
		for (const int defId : ids) {
			const char* name = engine->UnitDef_getName(Id(), defId);
			const Json::Value& entry = classes[name == nullptr ? "" : name];
			Kind kind;
			kind.moves = engine->UnitDef_getSpeed(Id(), defId) > 0.f;
			kind.critter = name != nullptr && std::strncmp(name, "critter_", 8) == 0;
			if (entry.isObject()) {
				const std::string className = entry["class"].asString();
				kind.metal = entry["metal"].asFloat();
				kind.extractor = entry["extractor"].asBool();
				kind.scout = className == "scout";
				for (int index = 0; index < CLASSES; ++index) {
					if (className == CLASS_NAMES[static_cast<std::size_t>(index)]) {
						kind.armyClass = index;
					}
				}
				kind.army = kind.armyClass >= 0;
				kind.placedClass = kind.scout && placedClasses > CLASSES ? CLASSES : kind.armyClass;
				kind.builder = className == "builder";
				kind.commander = className == "commander";
				kind.structure = className == "factory" || className == "structure" || className == "defence";
				kind.factory = className == "factory";
			}
			kinds[defId] = kind;
		}
	}

	const Kind& KindOf(int defId) const
	{
		static const Kind none;
		const auto found = kinds.find(defId);
		return found == kinds.end() ? none : found->second;
	}

	/* The map's cells for the player, the opponent across the front and the
	 * map's planes, from the starts of the start script. */
	bool SetUpMap()
	{
		const Start* own = nullptr;
		for (const Start& start : starts) {
			own = start.team == Team() ? &start : own;
		}
		if (own == nullptr) {
			Notice("general_no_start", "the start script gives no start of this team: the general cannot place the map");
			return false;
		}
		layout = Layout::Of(width, depth, own->x, own->z);
		const std::map<int, int> across = AcrossFront(mapName, starts, width, depth);
		const auto opponent = across.find(Team());
		acrossTeam = opponent == across.end() ? -1 : opponent->second;
		if (acrossTeam < 0) {
			Notice("general_no_front", "no opponent across the front known on " + mapName + ": every enemy start is one of the others");
		}
		mapPlanes = MapInputs(layout, starts, own, acrossTeam, spots);
		return true;
	}

	void LogModels()
	{
		const std::string folder = Folder();
		Event(events::Kind::general_models)
			.Str("folder", MODELS_DIR)
			.Str("manifest_sha256", HashOf(folder + "/" + MANIFEST_FILE).sha256)
			.Str("general_sha256", manifest["general"]["sha256"].asString())
			.Int("across_team", acrossTeam)
			.Bool("clamp_game_time", clampGameTime)
			.Bool("factory_rally", rallyOn)
			.Num("retreat_cut", learnedOn ? retreatCut.value : 0.f)
			.Str("retreat_cut_source", learnedOn ? retreatCut.source : "off")
			.Bool("log_inputs", logInputs);
	}

	/* The units the team had before the controller started. */
	void SweepTeam(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_UNITS);
		const int count = std::min(engine->getTeamUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < count; ++index) {
			const int unitId = ids[index];
			if (!known.contains(unitId) && engine->Unit_getHealth(Id(), unitId) > 0.f) {
				UnitChanged(unitId, UnitChange::CREATED, frame);
				if (!engine->Unit_isBeingBuilt(Id(), unitId)) {
					Finished(unitId, frame);
				}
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
		const int neutral = std::min(engine->getNeutralUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < neutral; ++index) {
			if (engine->Unit_getAllyTeam(Id(), ids[index]) == allyTeam) {
				found.push_back(ids[index]);
			}
		}
		return found;
	}

	/* The team's and its allies' units alive one frame before `frame`, each
	 * with the place and frame it was first seen at: its creation for the
	 * team's own, the first look for an ally's (the AI hears of its allies'
	 * units only by looking, each second). */
	void KnowFriends(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::unordered_set<int> before(friends.begin(), friends.end());
		friends = FriendlyUnits();
		for (const int unitId : friends) {
			const int team = engine->Unit_getTeam(Id(), unitId);
			const auto found = known.find(unitId);
			// the AI is not told of its allies' losses: an id it did not see
			// on the last look is a new unit's, which may reuse a lost one's
			const bool seen = before.erase(unitId) > 0 || (team == Team() && found != known.end());
			if (found != known.end() && found->second.team == team && seen) {
				continue;
			}
			if (found != known.end()) {
				positions.Forget(unitId);
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			known.insert_or_assign(unitId, Known{team, ExportPlace(position[0]), ExportPlace(position[2]), frame - 1});
		}
		for (const int unitId : before) {
			const auto found = known.find(unitId);
			if (found != known.end() && found->second.team != Team()) {
				known.erase(found);
				positions.Forget(unitId);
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
		for (const auto units : {std::span<const int>(friends), std::span<const int>(enemies)}) {
			for (const int unitId : units) {
				const float health = engine->Unit_getHealth(Id(), unitId);
				const int defId = engine->Unit_getDef(Id(), unitId);
				if (health <= 0.f || defId < 0 || !KindOf(defId).moves || engine->Unit_isBeingBuilt(Id(), unitId)) {
					continue;
				}
				float position[3];
				engine->Unit_getPos(Id(), unitId, position);
				positions.Add(unitId, lineFrame, ExportPlace(position[0]), ExportPlace(position[2]));
			}
		}
	}

	/* Where the export places a friendly unit at `frame`: its last position
	 * line of this life, else where its life began. */
	void Placed(int unitId, const Known& life, int frame, float& x, float& z) const
	{
		const control::Sample* line = positions.Before(unitId, frame + 1);  // up to `frame`, as the queries' asof join
		if (line != nullptr && line->frame >= life.fromFrame) {
			x = line->x;
			z = line->z;
			return;
		}
		x = life.x;
		z = life.z;
	}

	/* An enemy came into sight: the team's first sight of enemy army in a cell
	 * is an event (04_events.sql's first_sightings), for a unit still being
	 * built when it is finished (LookForSightings). */
	void Sighted(int enemyId, int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		const int defId = engine->Unit_getDef(Id(), enemyId);
		if (defId < 0 || !KindOf(defId).army || counted.contains(enemyId) || IsGaia(enemyId, defId)) {
			return;
		}
		if (engine->Unit_isBeingBuilt(Id(), enemyId)) {
			return;
		}
		counted.insert(enemyId);
		float position[3];
		engine->Unit_getPos(Id(), enemyId, position);
		const int column = layout.Column(ExportPlace(position[0])), row = layout.Row(ExportPlace(position[2]));
		if (!sightedCells.insert(column * SIDE + row).second) {
			return;
		}
		Happened(SIGHTING, frame, (column + 0.5f) * CELL, (row + 0.5f) * CELL, frame);
	}

	/* Enemy army in sight that no sighting counted yet: one that was built or
	 * created in sight, which the engine does not tell as coming into it. */
	void LookForSightings(int lineFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> enemies(MAX_UNITS);
		enemies.resize(std::min(engine->getEnemyUnits(Id(), enemies.data(), MAX_UNITS), MAX_UNITS));
		for (const int enemyId : enemies) {
			if (!counted.contains(enemyId) && engine->Unit_getHealth(Id(), enemyId) > 0.f) {
				Sighted(enemyId, lineFrame);
			}
		}
	}

	/* The snapshot of the player's finished army every SNAPSHOT_FRAMES, and the
	 * cells it arrived in. */
	void FindArrivals(int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<Arrivals::Placed> army;
		for (const auto& [unitId, life] : known) {
			const auto finished = finishedAt.find(unitId);
			if (life.team != Team() || finished == finishedAt.end() || finished->second > stateFrame) {
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId < 0 || !KindOf(defId).army) {
				continue;
			}
			float x = 0.f, z = 0.f;
			Placed(unitId, life, stateFrame, x, z);
			army.push_back({layout.Column(x), layout.Row(z), KindOf(defId).metal, finished->second});
		}
		for (const Arrivals::Arrival& arrival : arrivals.Snapshot(stateFrame, army)) {
			Happened(ARRIVAL, arrival.frame, arrival.x, arrival.z, stateFrame);
		}
	}

	/* An event the player knows of from `known` on. */
	void Happened(int kind, int frame, float x, float z, int known)
	{
		happenings.push_back({frame, kind, x, z});
		moments.Heard(MomentKindOf(kind), frame, known);
		++eventCounts[kind];
	}

	/* The team's news posted since the last read: the player's threats and its
	 * extractors and builders lost, its allies' threats and pings. */
	void ReadNews(int stateFrame)
	{
		news::Board& board = news::Of(allyTeam);
		for (const news::Threat& threat : board.threats) {
			if (threat.id < newsRead) {
				continue;
			}
			const bool own = threat.team == Team();
			Happened(own ? THREAT : ALLY_THREAT, threat.frame, threat.x, threat.z, stateFrame);
			if (EnemyArmyNear(threat.x, threat.z) >= BIG_METAL) {
				Happened(BIG, threat.frame, threat.x, threat.z, stateFrame);
			}
		}
		for (const news::Ping& ping : board.pings) {
			if (ping.id >= newsRead && ping.team != Team()) {
				Happened(ping.help ? HELP : PING, ping.frame, ping.x, ping.z, stateFrame);
			}
		}
		for (const news::Hurt& hurt : board.hurt) {
			if (hurt.id < newsRead || hurt.team != Team() || hurt.how != news::Hurt::LOST) {
				continue;
			}
			const Kind& kind = KindOf(hurt.defId);
			if (kind.extractor || kind.builder) {
				Happened(LOSS, hurt.frame, hurt.x, hurt.z, stateFrame);
			}
		}
		newsRead = board.Next();
		std::erase_if(happenings,
			[stateFrame](const Happening& happening) { return stateFrame - happening.frame >= EVENT_FRAMES; });
	}

	/* Gaia's units, which the training's queries leave out with every unit of
	 * no ally team: its team's, and its animals by name when the engine does
	 * not tell a blip's team. */
	bool IsGaia(int unitId, int defId) const
	{
		return Engine()->Unit_getTeam(Id(), unitId) == gaiaTeam || (defId >= 0 && KindOf(defId).critter);
	}

	/* The enemy army in the team's sight within THREAT_REACH of a place: a
	 * threat's size when it opens (reason8.context.army.threat_size). */
	double EnemyArmyNear(float x, float z) const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> enemies(MAX_UNITS);
		enemies.resize(std::min(engine->getEnemyUnits(Id(), enemies.data(), MAX_UNITS), MAX_UNITS));
		double metal = 0.;
		for (const int enemyId : enemies) {
			const int defId = engine->Unit_getDef(Id(), enemyId);
			if (defId < 0 || engine->Unit_getHealth(Id(), enemyId) <= 0.f || IsGaia(enemyId, defId)) {
				continue;
			}
			const Kind& kind = KindOf(defId);
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			if ((kind.army || kind.scout) && std::hypot(position[0] - x, position[2] - z) <= THREAT_REACH) {
				metal += kind.metal;
			}
		}
		return metal;
	}

	/* What the team knew at the moment `stateFrame`. */
	View Look(int stateFrame, bool tick, unsigned kinds)
	{
		const SSkirmishAICallback* engine = Engine();
		View view;
		view.frame = stateFrame;
		view.timeFrame = clampGameTime ? std::min(stateFrame, LAST_FRAME) : stateFrame;
		view.tick = tick;
		view.kinds = kinds;
		for (const int unitId : friends) {
			const auto life = known.find(unitId);
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (life == known.end() || defId < 0 || engine->Unit_getHealth(Id(), unitId) <= 0.f
				|| engine->Unit_isBeingBuilt(Id(), unitId)) {
				continue;
			}
			const Kind& kind = KindOf(defId);
			Friendly unit;
			Placed(unitId, life->second, stateFrame, unit.x, unit.z);
			unit.own = life->second.team == Team();
			unit.metal = kind.metal;
			unit.army = kind.army;
			unit.armyClass = kind.armyClass;
			unit.scout = kind.scout;
			unit.extractor = kind.extractor;
			unit.builder = kind.builder;
			unit.commander = kind.commander;
			unit.structure = kind.structure;
			view.friends.push_back(unit);
			if (unit.own && unit.army) {
				view.armyMetal += unit.metal;
				++view.armyUnits;
			}
			if (unit.own && unit.scout) {
				view.scoutMetal += unit.metal;
			}
		}
		std::vector<int> ids(MAX_UNITS);
		const int listed = std::min(engine->getEnemyUnitsInRadarAndLos(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < listed; ++index) {
			const int enemyId = ids[index];
			const float health = engine->Unit_getHealth(Id(), enemyId);
			const int defId = engine->Unit_getDef(Id(), enemyId);
			if (health == 0.f || IsGaia(enemyId, defId)) {
				continue;  // dying, or Gaia's
			}
			Enemy enemy;
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			enemy.x = ExportPlace(position[0]);
			enemy.z = ExportPlace(position[2]);
			enemy.inSight = health > 0.f;
			if (enemy.inSight && defId >= 0) {
				const Kind& kind = KindOf(defId);
				const control::Sample* line = positions.Before(enemyId, stateFrame + 1);
				if (kind.moves && line != nullptr) {
					enemy.x = line->x;
					enemy.z = line->z;
				}
				enemy.owner = engine->Unit_getTeam(Id(), enemyId);
				enemy.metal = kind.metal;
				enemy.mobileArmy = kind.army || kind.scout;
				enemy.moves = kind.moves;
				enemy.armyClass = kind.army ? kind.armyClass : -1;
			}
			view.enemies.push_back(enemy);
		}
		for (const news::Hurt& hurt : news::Of(allyTeam).hurt) {
			if (hurt.frame <= stateFrame && stateFrame - hurt.frame < LOSS_FRAMES) {
				view.hurt.push_back({hurt.frame, hurt.x, hurt.z, hurt.how == news::Hurt::LOST, KindOf(hurt.defId).metal});
			}
		}
		for (const Happening& happening : happenings) {
			if (happening.frame <= stateFrame) {
				view.happenings.push_back(happening);
			}
		}
		return view;
	}

	void Decide(int frame, int stateFrame, bool tick, unsigned kinds, ArmyControl& control)
	{
		const auto started = std::chrono::steady_clock::now();
		KnowFriends(frame);
		const View view = Look(stateFrame, tick, kinds);
		if (view.armyUnits == 0) {
			// a moment needs the player's army; its factories' rally points do not
			if (rallyOn && !factories.empty()) {
				RallyWithoutArmy(frame, view, started, control);
			}
			return;
		}
		const Grid inputs = general::Inputs(view, layout, mapPlanes);
		std::vector<std::array<float, CELLS>> acted;
		if (!Maps(inputs, acted)) {
			return;
		}
		const std::vector<ArmyUnit> army = PlacedArmy(control);
		if (rallyOn) {
			AdoptRallies(frame, army);
			headingTo.clear();  // matched from now on, or adopted
		}
		const std::unordered_map<int, int> cells = Assign(army, acted, assigned, layout);
		events::Event decision = Event(events::Kind::general_decision, frame);
		decision.Int("moment", stateFrame).Bool("tick", tick).Array("kinds");
		for (int kind = 0; kind < static_cast<int>(MOMENT_KIND_NAMES.size()); ++kind) {
			if ((kinds >> kind) & 1u) {
				decision.Item(MOMENT_KIND_NAMES[static_cast<std::size_t>(kind)]);
			}
		}
		decision.End()
			.Bool("clamped", view.timeFrame != stateFrame)
			.Num("army_metal", view.armyMetal)
			.Int("army_units", view.armyUnits)
			.Array("classes");
		for (int armyClass = 0; armyClass < placedClasses; ++armyClass) {
			long units = 0;
			double metal = 0.;
			for (const ArmyUnit& unit : army) {
				units += unit.armyClass == armyClass;
				metal += unit.armyClass == armyClass ? unit.metal : 0.f;
			}
			if (units > 0) {
				decision.Object(nullptr)
					.Str("class", PLACED_CLASS_NAMES[static_cast<std::size_t>(armyClass)])
					.Int("units", units)
					.Num("metal", metal)
					.Items("acted", acted[static_cast<std::size_t>(armyClass)])
					.End();
			}
		}
		decision.End();
		Order(frame, ++decisions, army, cells, control, decision);
		if (rallyOn) {
			maps = std::move(acted);
			RallyAll(frame, army, control);
		}
		const double ms = Timed(started);
		decision.Num("ms", ms);
		++minute.decisions;
		minute.ticks += tick;
		minute.clamped += view.timeFrame != stateFrame;
		totals.clamped += view.timeFrame != stateFrame;
		if (logInputs) {
			std::vector<std::uint8_t> bytes;
			bytes.reserve(inputs.size() * 2);
			for (const float value : inputs) {
				const std::uint16_t bits = HalfBits(value);
				bytes.push_back(static_cast<std::uint8_t>(bits & 0xffu));
				bytes.push_back(static_cast<std::uint8_t>(bits >> 8));
			}
			Event(events::Kind::general_inputs, frame).Int("moment", stateFrame).Str("grid", Base64(bytes));
		}
	}

	/* The general's map of each class it places, the share of the class's
	 * metal per cell 60 s later; false, with a notice, when the network fails:
	 * the general then gives no more orders. */
	bool Maps(const Grid& inputs, std::vector<std::array<float, CELLS>>& acted)
	{
		std::vector<std::uint8_t> onMap(CELLS);
		for (int cell = 0; cell < CELLS; ++cell) {
			onMap[static_cast<std::size_t>(cell)] = mapPlanes[ON_MAP * CELLS + cell] > 0.f;
		}
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> outputShapes;
		std::string error;
		const std::vector<std::int64_t> expectedShape = {1, placedClasses, HORIZONS, CELLS};
		if (!network.Run({OnnxModel::Tensor("inputs", inputs, {1, CHANNELS, SIDE, SIDE}), OnnxModel::Bools("on_map", onMap, {1, CELLS})},
				{"log_shares"}, outputs, error, &outputShapes)
			|| outputShapes[0] != expectedShape
			|| outputs[0].size() != static_cast<std::size_t>(placedClasses * HORIZONS * CELLS)) {
			ready = false;
			if (error.empty()) {
				error = "unexpected log_shares output shape";
			}
			Notice("general_failed", "the army general failed: " + error + "; it gives no more orders");
			return false;
		}
		acted.assign(placedClasses, {});
		for (int armyClass = 0; armyClass < placedClasses; ++armyClass) {
			// the class's second horizon: 60 s
			const float* played = outputs[0].data() + static_cast<std::ptrdiff_t>(armyClass * HORIZONS + 1) * CELLS;
			acted[static_cast<std::size_t>(armyClass)] = Shares(played, mapPlanes);
		}
		return true;
	}

	void RecordFailure(int since, int frame)
	{
		if (since >= 0) {
			retreatFrames += frame - since;
			++retreatsFailed;
		}
	}

	/* Whether the unit is still going back: at over 98% health it is matched
	 * again, as BARb's fighters rejoin. */
	bool Retreating(int unitId, circuit::CCircuitUnit& unit, int frame)
	{
		if (!retreats.Contains(unitId)) {
			return false;
		}
		if (unit.GetHealthPercent() > RETURN_HEALTH) {
			retreatFrames += frame - retreats.End(unitId);
			++retreatsReturned;
		}
		return true;
	}

	/* Sends the unit to the factories' closest haven, or the base, as BARb's
	 * fighters retreat, with a repair asked of the builders unless it flies;
	 * it is out of the matching until it is repaired. */
	void SendBack(int unitId, circuit::CCircuitUnit& unit, Gesture& gesture)
	{
		springai::AIFloat3 haven = circuit->GetFactoryManager()->GetClosestHaven(&unit);
		if (!::geom::is_valid(haven)) {
			haven = circuit->GetSetupManager()->GetBasePos();
		}
		gesture.orders.push_back({unitId, haven.x, haven.z});
	}

	void StartRetreat(int unitId, int frame)
	{
		lastOrder[unitId] = frame;
		++retreatsStarted;
		assigned.erase(unitId);
		sentTo.erase(unitId);
		Resolve(unitId, &GestureState::replaced);
		auto* unit = circuit->GetTeamUnit(unitId);
		if (unit != nullptr && !unit->GetCircuitDef()->IsAbleToFly() && !unit->IsAttrNoRepair()) {
			circuit->GetBuilderManager()->Enqueue(circuit::TaskB::Repair(circuit::IBuilderTask::Priority::HIGH, unit));
		}
	}

	/* The learned retreat's trees and unit table (the manifest's `retreat`),
	 * the cut and the starts; false, with a notice, when one is missing or the
	 * trees read other inputs than this library builds: no unit is then sent
	 * back. */
	bool LoadRetreat() try
	{
		const std::string folder = Folder();
		const Json::Value& entry = manifest["retreat"];
		std::string error;
		Json::Value units;
		for (const char* key : {"trees", "units"}) {
			const std::string file = entry[key]["file"].asString();
			if (file.empty() || HashOf(folder + "/" + file).sha256 != entry[key]["sha256"].asString()) {
				Notice("general_retreat_unreadable", "the learned retreat's " + std::string(key)
					+ " are not the ones the general's manifest names: no unit goes back");
				return false;
			}
		}
		if (!retreatTrees.Load(folder + "/" + entry["trees"]["file"].asString(), error)
			|| !ReadJson(folder + "/" + entry["units"]["file"].asString(), units, error)) {
			Notice("general_retreat_unreadable", "cannot read the learned retreat: " + error + "; no unit goes back");
			return false;
		}
		if (!retreat::SameInputs(retreatTrees.Inputs())) {
			Notice("general_retreat_unknown", "the learned retreat's trees read other inputs than this library builds: no unit goes back");
			return false;
		}
		if (!entry["cut"].isNumeric()) {
			Notice("general_retreat_unknown", "the learned retreat's manifest gives no cut: no unit goes back");
			return false;
		}
		const char* cut = Engine()->SkirmishAI_OptionValues_getValueByKey(Id(), GENERAL_RETREAT_CUT_OPTION);
		if (!retreatCut.Read(entry["cut"].asFloat(), cut)) {
			Notice("general_retreat_unknown", "invalid retreat cut: no unit goes back");
			return false;
		}
		ReadRetreatTypes(units);
		int enemies = 0;
		float enemyX = 0.f, enemyZ = 0.f;
		for (const Start& start : starts) {
			if (start.team == Team()) {
				homes.ownX = start.x;
				homes.ownZ = start.z;
			} else if (start.allyTeam != allyTeam) {
				enemyX += start.x;
				enemyZ += start.z;
				++enemies;
			}
		}
		if (enemies > 0) {
			homes.enemyX = enemyX / static_cast<float>(enemies);
			homes.enemyZ = enemyZ / static_cast<float>(enemies);
		}
		Log("the learned retreat sends a hit unit back at a risk of dying of " + std::to_string(retreatCut.value)
			+ " or more, by " + std::to_string(retreatTrees.TreeCount()) + " trees; where it goes and when it returns are BARb's rule's (stopgaps)");
		return true;
	} catch (const std::exception& exception) {
		Notice("general_unreadable", std::string("invalid retreat data: ") + exception.what());
		return false;
	}

	/* Every unit def of the trees' unit table: [class, metal, health, speed,
	 * range] by name, the class's index among `classes` from 1, 0 for one the
	 * trees do not rate. */
	void ReadRetreatTypes(const Json::Value& units)
	{
		const SSkirmishAICallback* engine = Engine();
		const int unitDefinitionCount = engine->getUnitDefs(Id(), nullptr, 0);
		std::vector<int> ids(static_cast<std::size_t>(std::max(unitDefinitionCount, 0)));
		engine->getUnitDefs(Id(), ids.data(), unitDefinitionCount);
		for (const int defId : ids) {
			const char* name = engine->UnitDef_getName(Id(), defId);
			const Json::Value& entry = units["units"][name == nullptr ? "" : name];
			if (!entry.isObject()) {
				continue;
			}
			retreat::UnitType type;
			const std::string className = entry["class"].asString();
			type.defence = className == "defence";
			type.army = !type.defence;
			for (Json::ArrayIndex index = 0; index < units["classes"].size(); ++index) {
				if (units["classes"][index].asString() == className) {
					type.classIndex = static_cast<int>(index) + 1;
				}
			}
			type.metal = entry["metal"].asFloat();
			type.health = entry["health"].asFloat();
			type.speed = entry["speed"].asFloat();
			type.range = entry["range"].asFloat();
			retreatTypes[defId] = type;
		}
	}

	const retreat::UnitType& RetreatTypeOf(int defId) const
	{
		static const retreat::UnitType none;
		const auto found = retreatTypes.find(defId);
		return found == retreatTypes.end() ? none : found->second;
	}

	/* The learned retreat, the trigger of a stopgap for the officer: each half
	 * second every ground or naval army unit of the task hit in the last second
	 * gets its risk of dying in the next 20 s from the trees, and at or above
	 * the cut goes back. Where it goes and when it returns follow BARb (SendBack, Retreating), stopgaps too. */
	void RateHits(int frame, int stateFrame, ArmyControl& control)
	{
		const auto started = std::chrono::steady_clock::now();
		const SSkirmishAICallback* engine = Engine();
		const bool second = stateFrame % retreat::SECOND_FRAMES == 0;
		struct Hit {
			int unitId;
			int defId;
			int healthPercent;
			circuit::CCircuitUnit* unit;
		};
		std::vector<Hit> rated;
		for (const int unitId : control.Units()) {
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId < 0 || RetreatTypeOf(defId).classIndex == 0 || engine->Unit_isBeingBuilt(Id(), unitId)) {
				continue;
			}
			circuit::CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr) {
				continue;
			}
			const int healthPercent = reason8::control::ExportHealth(
				engine->Unit_getHealth(Id(), unitId),
				engine->Unit_getMaxHealth(Id(), unitId));
			retreat::UnitHits& unitHits = hits[unitId];
			unitHits.Health(stateFrame, healthPercent);
			if (second) {
				unitHits.Second(stateFrame);
			}
			unitHits.Forget(stateFrame);
			if (Retreating(unitId, *unit, frame) || retreats.CoolingDown(unitId, frame) || !unitHits.Hit(stateFrame)) {
				continue;
			}
			rated.push_back({unitId, defId, healthPercent, unit});
		}
		if (rated.empty()) {
			retreatMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
			return;
		}
		const std::vector<retreat::Neighbour> neighbours = RetreatNeighbours();
		Gesture gesture;
		gesture.command = Gesture::Command::MOVE;
		for (const Hit& hit : rated) {
			const retreat::UnitHits& unitHits = hits[hit.unitId];
			float position[3];
			engine->Unit_getPos(Id(), hit.unitId, position);
			retreat::Moment moment;
			moment.frame = stateFrame;
			moment.x = ExportPlace(position[0]);
			moment.z = ExportPlace(position[2]);
			moment.healthPercent = hit.healthPercent;
			moment.healthBefore = unitHits.HealthBefore(stateFrame);
			moment.damage1s = unitHits.DamageIn(stateFrame - retreat::SECOND_FRAMES, stateFrame);
			moment.damage5s = unitHits.DamageIn(stateFrame - retreat::RECENT_FRAMES, stateFrame);
			moment.framesIntoEpisode = unitHits.FramesIntoEpisode(stateFrame);
			const retreat::Around around = retreat::CountAround(hit.unitId, Team(), moment.x, moment.z, neighbours);
			const retreat::Row row = retreat::Inputs(moment, RetreatTypeOf(hit.defId), around, homes);
			const float risk = retreatTrees.Probability(row);
			++ratedHits;
			if (logInputs) {
				Event(events::Kind::general_retreat_inputs, frame)
					.Int("moment", stateFrame)
					.Int("unit", hit.unitId)
					.Num("risk", risk)
					.Items("inputs", row);
			}
			// NaN stays; so does a unit at the return's health, which would be
			// matched again at the next check
			if (!(risk >= retreatCut.value) || hit.unit->GetHealthPercent() > RETURN_HEALTH) {
				continue;
			}
			SendBack(hit.unitId, *hit.unit, gesture);
		}
		if (!gesture.orders.empty()) {
			for (const auto& order : retreats.Start(control, gesture, frame)) {
				StartRetreat(order.unitId, frame);
			}
		}
		retreatMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
	}

	/* What the learned retreat counts around a hit unit: the finished army of
	 * the team and its allies, and the enemy's finished army and defences in
	 * the team's sight, Gaia's left out. */
	std::vector<retreat::Neighbour> RetreatNeighbours() const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<retreat::Neighbour> neighbours;
		const auto add = [&](int unitId, bool side) {
			const int defId = engine->Unit_getDef(Id(), unitId);
			const retreat::UnitType& type = RetreatTypeOf(defId);
			if (defId < 0 || (!type.army && !(type.defence && !side))) {
				return;
			}
			if (engine->Unit_getHealth(Id(), unitId) <= 0.f || engine->Unit_isBeingBuilt(Id(), unitId)) {
				return;
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			neighbours.push_back({unitId, engine->Unit_getTeam(Id(), unitId), side, type.army, ExportPlace(position[0]),
				ExportPlace(position[2]), type.metal});
		};
		for (const int unitId : FriendlyUnits()) {
			add(unitId, true);
		}
		std::vector<int> enemies(MAX_UNITS);
		enemies.resize(std::min(engine->getEnemyUnits(Id(), enemies.data(), MAX_UNITS), MAX_UNITS));
		for (const int enemyId : enemies) {
			if (engine->Unit_getTeam(Id(), enemyId) != gaiaTeam) {
				add(enemyId, false);
			}
		}
		return neighbours;
	}

	/* The army the matching places: the finished army units of the control
	 * task, scouts left out for seven-class models. */
	std::vector<ArmyUnit> Army(const ArmyControl& control) const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<ArmyUnit> army;
		for (const int unitId : control.Units()) {
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId < 0 || KindOf(defId).placedClass < 0 || engine->Unit_isBeingBuilt(Id(), unitId)) {
				continue;
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			army.push_back({unitId, position[0], position[2], KindOf(defId).metal, KindOf(defId).placedClass,
				engine->Unit_getCurrentCommands(Id(), unitId) == 0});
		}
		return army;
	}

	/* The army the matching places now: Army's, those going back left out. */
	std::vector<ArmyUnit> PlacedArmy(const ArmyControl& control) const
	{
		std::vector<ArmyUnit> army = Army(control);
		std::erase_if(army, [this](const ArmyUnit& unit) { return retreats.Contains(unit.id); });
		return army;
	}

	/* Every unit to the middle of its cell (`cells`), as attack-moves in one
	 * gesture: one action through the governor. A unit in its cell gets none,
	 * nor one with the order to its cell still going. */
	void Order(int frame, int decided, const std::vector<ArmyUnit>& army, const std::unordered_map<int, int>& cells,
		ArmyControl& control, events::Event& decision)
	{
		Gesture gesture;
		gesture.command = Gesture::Command::ATTACK_MOVE;
		long kept = 0, onTheWay = 0, reassigned = 0;
		for (const ArmyUnit& unit : army) {
			const bool adoptedNow = adopted.erase(unit.id) > 0;
			const auto found = cells.find(unit.id);
			if (found == cells.end()) {
				assigned.erase(unit.id);  // its class has no places: it stays out of the next ties
				continue;
			}
			const int cell = found->second;
			const auto before = assigned.find(unit.id);
			reassigned += before != assigned.end() && before->second != cell;
			assigned[unit.id] = cell;
			const auto last = sentTo.find(unit.id);
			const Placing placing = PlacingOf(cell, layout.CellOf(ExportPlace(unit.x), ExportPlace(unit.z)), unit.idle,
				last == sentTo.end() ? nullptr : &last->second);
			kept += placing == Placing::KEPT;
			onTheWay += placing == Placing::ON_THE_WAY;
			if (adoptedNow) {
				++(placing == Placing::ORDER ? rallyTotals.moved : rallyTotals.kept);
			}
			if (placing != Placing::ORDER) {
				continue;
			}
			float x = 0.f, z = 0.f;
			layout.Centre(cell, x, z);
			gesture.orders.push_back({unit.id, std::clamp(x, 0.f, width), std::clamp(z, 0.f, depth)});
			Resolve(unit.id, &GestureState::replaced);  // a held order to it gives way to this one
		}
		const std::vector<Gesture::Order> orders = gesture.orders.empty() ? std::vector<Gesture::Order>() : control.Give(gesture);
		GestureState& state = gestureStates[{decided, 0}];
		long sentNow = 0, first = 0, elsewhere = 0, again = 0;
		decision.Array("orders");
		for (const Gesture::Order& order : orders) {
			const int cell = assigned[order.unitId];
			const auto last = sentTo.find(order.unitId);
			first += last == sentTo.end();
			elsewhere += last != sentTo.end() && last->second.cell != cell;
			again += last != sentTo.end() && last->second.cell == cell;
			sentTo[order.unitId] = {cell, layout.CellOf(ExportPlace(order.x), ExportPlace(order.z))};
			lastOrder[order.unitId] = frame;
			decision.Items(nullptr, std::array<long, 2>{order.unitId, cell});
			if (GovernorHolds(Id(), order.unitId)) {
				held[order.unitId] = {decided, 0};
				++state.held;
			} else {
				++sentNow;
			}
		}
		decision.End();
		if (state.held == 0) {
			gestureStates.erase({decided, 0});
		}
		const long given = static_cast<long>(orders.size());
		decision.Int("kept", kept)
			.Int("on_the_way", onTheWay)
			.Int("reassigned", reassigned)
			.Int("first_orders", first)
			.Int("sent_elsewhere", elsewhere)
			.Int("sent_again", again)
			.Int("sent", sentNow)
			.Int("held", given - sentNow);
		for (Minute* counts : {&minute, &totals}) {
			counts->gestures += given > 0;
			counts->orders += given;
			counts->sentAtOnce += sentNow;
			counts->held += given - sentNow;
			counts->reassigned += reassigned;
			counts->firstOrders += first;
			counts->sentElsewhere += elsewhere;
			counts->sentAgain += again;
		}
	}

	/* A unit of the team is finished: from now on a factory of the team, if it
	 * is one. */
	void Finished(int unitId, int frame)
	{
		finishedAt[unitId] = frame;
		const int defId = Engine()->Unit_getDef(Id(), unitId);
		const auto life = known.find(unitId);
		if (defId >= 0 && KindOf(defId).factory && life != known.end() && life->second.team == Team()) {
			factories.insert(unitId);
		}
	}

	/* The factories' rally points (the AI option factory_rally), as a player
	 * sets one near the front so that every unit leaves with a destination:
	 * each factory gets the cell the matching would give one more unit of the
	 * class it makes, standing at the factory (NewcomerCell), by the general's
	 * last maps. A factory that makes units of several classes gets the place of
	 * the class of the unit it began last; one that makes a unit the general
	 * does not place (a builder) loses its rally point until that unit is out.
	 * The order goes again only when the maps leave no free place for the unit
	 * in the cell of the factory's rally point. */
	void RallyAll(int frame, const std::vector<ArmyUnit>& army, ArmyControl& control)
	{
		for (const int factoryId : factories) {
			const int defId = MakingOf(factoryId);
			if (defId >= 0 && KindOf(defId).placedClass >= 0) {
				SetRally(frame, factoryId, defId, army, control);
			}
		}
	}

	/* A moment with no army of the player: the maps for its factories' rally
	 * points alone. The network was never trained on an empty army; offline, on
	 * held-out replays, the place it gives a player's first unit then lies about
	 * where players' first units go. */
	void RallyWithoutArmy(int frame, const View& view, std::chrono::steady_clock::time_point started, ArmyControl& control)
	{
		if (!Maps(general::Inputs(view, layout, mapPlanes), maps)) {
			return;
		}
		RallyAll(frame, PlacedArmy(control), control);
		rallyMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
	}

	/* The units the team began since the last update: the factory each comes
	 * out of gets the rally point of the unit's class, or loses its rally point
	 * for a unit the general does not place. */
	void RallyBegun(int frame, int stateFrame, ArmyControl& control)
	{
		const std::vector<int> units = std::exchange(begun, {});
		const SSkirmishAICallback* engine = Engine();
		std::vector<ArmyUnit> army;
		bool armyRead = false;
		for (const int unitId : units) {
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId < 0 || engine->Unit_getHealth(Id(), unitId) <= 0.f) {
				continue;
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			const int factoryId = FactoryAt(position[0], position[2]);
			if (factoryId < 0) {
				continue;
			}
			making[factoryId] = defId;
			if (KindOf(defId).placedClass < 0) {
				ClearRally(frame, factoryId, control);
				continue;
			}
			if (maps.empty() && !FirstMaps(frame, stateFrame)) {
				continue;
			}
			if (!armyRead) {
				army = PlacedArmy(control);
				armyRead = true;
			}
			SetRally(frame, factoryId, defId, army, control);
			const RallyPoint& rally = rallies[factoryId];
			if (rally.cell >= 0) {
				++headingTo[{rally.placedClass, rally.cell}];
			}
		}
	}

	/* The maps before the general's first moment with a factory: asked now. */
	bool FirstMaps(int frame, int stateFrame)
	{
		const auto started = std::chrono::steady_clock::now();
		KnowFriends(frame);
		if (!Maps(general::Inputs(Look(std::max(stateFrame, 0), false, 0), layout, mapPlanes), maps)) {
			return false;
		}
		rallyMs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
		return true;
	}

	/* The team's factory a unit begun at (x, z) comes out of: the nearest within
	 * FACTORY_REACH; -1 for none. */
	int FactoryAt(float x, float z) const
	{
		const SSkirmishAICallback* engine = Engine();
		int nearest = -1;
		float nearestDistance = FACTORY_REACH;
		for (const int factoryId : factories) {
			float position[3];
			engine->Unit_getPos(Id(), factoryId, position);
			const float distance = std::hypot(position[0] - x, position[2] - z);
			if (distance <= nearestDistance) {
				nearest = factoryId;
				nearestDistance = distance;
			}
		}
		return nearest;
	}

	/* The unit def a factory makes: the unit it began last, else the first
	 * build in its queue; -1 for none. */
	int MakingOf(int factoryId) const
	{
		const auto found = making.find(factoryId);
		if (found != making.end()) {
			return found->second;
		}
		const SSkirmishAICallback* engine = Engine();
		if (engine->Unit_getCurrentCommands(Id(), factoryId) <= 0) {
			return -1;
		}
		const int command = engine->Unit_CurrentCommand_getId(Id(), factoryId, 0);
		return command < 0 ? -command : -1;  // a build order's id is the unit def's, negated
	}

	void SetRally(int frame, int factoryId, int defId, const std::vector<ArmyUnit>& army, ArmyControl& control)
	{
		const Kind& kind = KindOf(defId);
		if (kind.placedClass >= static_cast<int>(maps.size())) {
			return;
		}
		float position[3];
		Engine()->Unit_getPos(Id(), factoryId, position);
		std::vector<ArmyUnit> members;
		for (const ArmyUnit& unit : army) {
			if (unit.armyClass == kind.placedClass) {
				members.push_back(unit);
			}
		}
		const ArmyUnit newcomer{-1, position[0], position[2], kind.metal, kind.placedClass, false};
		RallyPoint& rally = rallies[factoryId];
		const bool sameClass = rally.placedClass == kind.placedClass;
		const int kept = sameClass ? rally.cell : -1;
		const auto heading = headingTo.find({kind.placedClass, kept});
		const int cell = NewcomerCell(members, maps[static_cast<std::size_t>(kind.placedClass)], newcomer, assigned,
			layout, kept, heading == headingTo.end() ? 0 : heading->second);
		if (cell < 0 || rally.cell == cell) {
			return;
		}
		float x = 0.f, z = 0.f;
		layout.Centre(cell, x, z);
		x = std::clamp(x, 0.f, width);
		z = std::clamp(z, 0.f, depth);
		if (!control.Rally(factoryId, defId, x, z)) {
			return;
		}
		rally = {.cell = cell, .placedClass = kind.placedClass, .x = x, .z = z};
		rallyPoints.push_back(rally);
		++rallyTotals.set;
		RallyEvent(frame, factoryId, defId, rally);
	}

	void ClearRally(int frame, int factoryId, ArmyControl& control)
	{
		const auto found = rallies.find(factoryId);
		if (found == rallies.end() || found->second.cell < 0 || !control.ClearRally(factoryId, making[factoryId])) {
			return;
		}
		found->second = RallyPoint();
		++rallyTotals.cleared;
		RallyEvent(frame, factoryId, making[factoryId], found->second);
	}

	void RallyEvent(int frame, int factoryId, int defId, const RallyPoint& rally) const
	{
		const char* name = Engine()->UnitDef_getName(Id(), defId);
		const int placedClass = KindOf(defId).placedClass;
		Event(events::Kind::general_rally, frame)
			.Int("factory", factoryId)
			.Str("unit_def", name == nullptr ? "" : name)
			.Str("army_class", placedClass < 0 ? "" : PLACED_CLASS_NAMES[static_cast<std::size_t>(placedClass)])
			.Int("cell", rally.cell)
			.Num("x", rally.x)
			.Num("z", rally.z);
	}

	/* A unit that left its factory with a rally order the general gave is on
	 * its way: the general takes the order as its own, to the rally point's
	 * cell, so that the matching neither sends it there again nor, on equal
	 * travel, elsewhere. */
	void AdoptRallies(int frame, const std::vector<ArmyUnit>& army)
	{
		if (rallyPoints.empty()) {
			return;
		}
		for (const ArmyUnit& unit : army) {
			if (sentTo.contains(unit.id) || lastOrder.contains(unit.id)) {
				continue;
			}
			const RallyPoint* rally = RallyOrderOf(unit.id);
			if (rally == nullptr) {
				continue;
			}
			sentTo[unit.id] = {rally->cell, layout.CellOf(ExportPlace(rally->x), ExportPlace(rally->z))};
			assigned.try_emplace(unit.id, rally->cell);
			lastOrder[unit.id] = frame;
			adopted.insert(unit.id);
			++rallyTotals.adopted;
		}
	}

	/* The rally point a MOVE in the unit's queue goes to; null for none. */
	const RallyPoint* RallyOrderOf(int unitId) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int count = engine->Unit_getCurrentCommands(Id(), unitId);
		for (int index = 0; index < count; ++index) {
			float params[3] = {0.f, 0.f, 0.f};
			if (engine->Unit_CurrentCommand_getId(Id(), unitId, index) != CMD_MOVE
				|| engine->Unit_CurrentCommand_getParams(Id(), unitId, index, params, 3) < 3) {
				continue;
			}
			for (auto rally = rallyPoints.rbegin(); rally != rallyPoints.rend(); ++rally) {
				if (std::hypot(params[0] - rally->x, params[2] - rally->z) <= RALLY_REACH) {
					return &*rally;
				}
			}
		}
		return nullptr;
	}

	/* A held order to `unitId` is over: sent, replaced or its unit gone. */
	void Resolve(int unitId, int GestureState::*outcome)
	{
		const auto found = held.find(unitId);
		if (found == held.end()) {
			return;
		}
		const auto [decision, gesture] = found->second;
		held.erase(found);
		const auto state = gestureStates.find({decision, gesture});
		if (state == gestureStates.end()) {
			return;
		}
		++(state->second.*outcome);
		if (outcome == &GestureState::sentLater) {
			++minute.sentLater;
			++totals.sentLater;
		} else if (outcome == &GestureState::replaced) {
			++minute.replaced;
			++totals.replaced;
		}
		const GestureState& counts = state->second;
		if (counts.sentLater + counts.replaced + counts.gone < counts.held) {
			return;
		}
		Event(events::Kind::general_gesture_resolved)
			.Int("decision", decision)
			.Int("gesture", gesture)
			.Int("held", counts.held)
			.Int("sent_later", counts.sentLater)
			.Int("replaced", counts.replaced)
			.Int("gone", counts.gone);
		gestureStates.erase(state);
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

	/* Where the army's metal is, by its way to the enemy between the starts
	 * (WayForward), of all of it and of each class, and the minute's
	 * decisions. */
	void LogMinute(int frame, ArmyControl& control)
	{
		++minuteIndex;
		struct RegionMetal {
			double total = 0.;
			std::vector<double> byClass;
			explicit RegionMetal(int count) : byClass(count) {}
		};
		RegionMetal own(placedClasses), middle(placedClasses), enemy(placedClasses);
		const auto metalAt = [&](double progressToEnemy) -> RegionMetal& {
			if (progressToEnemy < MIDDLE_FROM) {
				return own;
			}
			if (progressToEnemy > MIDDLE_TO) {
				return enemy;
			}
			return middle;
		};
		std::vector<long> classUnits(placedClasses);
		long units = 0, neverOrdered = 0, neverPlaced = 0, idle = 0;
		for (const ArmyUnit& unit : Army(control)) {
			RegionMetal& region = metalAt(WayForward(starts, allyTeam, unit.x, unit.z));
			const auto index = static_cast<std::size_t>(unit.armyClass);
			region.byClass[index] += unit.metal;
			++classUnits[index];
			if (unit.armyClass >= CLASSES) {
				continue;  // Keep the army totals comparable across model layouts.
			}
			++units;
			region.total += unit.metal;
			neverOrdered += !lastOrder.contains(unit.id);
			neverPlaced += !assigned.contains(unit.id);
			const auto since = idleSince.find(unit.id);
			idle += since != idleSince.end() && frame - since->second >= IDLE_FRAMES;
		}
		events::Event line = Event(events::Kind::general_minute, frame);
		line.Int("minute", minuteIndex)
			.Int("units", units)
			.Num("metal_own_half", own.total)
			.Num("metal_middle", middle.total)
			.Num("metal_enemy_half", enemy.total)
			.Items("class_units", classUnits)
			.Items("class_metal_own_half", own.byClass)
			.Items("class_metal_middle", middle.byClass)
			.Items("class_metal_enemy_half", enemy.byClass)
			.Int("never_ordered", neverOrdered)
			.Int("never_placed", neverPlaced)
			.Int("idle_60s", idle)
			.Int("decisions", minute.decisions)
			.Int("ticks", minute.ticks)
			.Items("events", eventCounts)
			.Int("gestures", minute.gestures)
			.Int("orders", minute.orders)
			.Int("sent_at_once", minute.sentAtOnce)
			.Int("held", minute.held)
			.Int("sent_later", minute.sentLater)
			.Int("replaced", minute.replaced)
			.Int("reassigned", minute.reassigned)
			.Int("first_orders", minute.firstOrders)
			.Int("sent_elsewhere", minute.sentElsewhere)
			.Int("sent_again", minute.sentAgain)
			.Int("clamped", minute.clamped)
			.Num("mean_ms", minute.decisions > 0 ? minute.sumMs / minute.decisions : 0.)
			.Num("max_ms", minute.maxMs)
			.Int("slow", minute.slow);
		minute = Minute();
		eventCounts = {};
	}

	CCircuitAI* circuit;
	bool ready = false;
	bool subscribed = false;
	bool swept = false;
	bool clampGameTime = true;
	bool logInputs = false;
	int allyTeam = -1;
	int gaiaTeam = -1;
	float width = 0.f, depth = 0.f;
	std::string mapName;
	Json::Value manifest;
	int placedClasses = CLASSES;
	OnnxModel network;
	std::unordered_map<int, Kind> kinds;
	std::vector<std::array<float, 2>> spots;
	std::vector<Start> starts;
	int acrossTeam = -1;
	Layout layout;
	StaticPlanes mapPlanes{};
	MomentClock moments;
	Arrivals arrivals;
	PositionLog positions;
	std::vector<int> friends;                     // KnowFriends' units, alive
	std::unordered_map<int, Known> known;
	std::unordered_map<int, int> finishedAt;      // the team's units, when finished
	std::unordered_set<int> counted;              // enemies in sight a sighting looked at
	std::unordered_set<int> sightedCells;         // column * SIDE + row of the map
	std::vector<Happening> happenings;            // the last EVENT_FRAMES
	long newsRead = 0;
	std::unordered_map<int, int> assigned;        // each unit's cell at the last decision
	retreat::Orders retreats;
	long retreatsStarted = 0, retreatsReturned = 0, retreatsLost = 0, retreatsFailed = 0;
	long long retreatFrames = 0;
	bool learnedOn = false;
	bool unknownRetreat = false;
	ArmyTrees retreatTrees;
	retreat::Cut retreatCut;
	std::unordered_map<int, retreat::UnitType> retreatTypes;  // by unit def
	std::unordered_map<int, retreat::UnitHits> hits;          // the task's units the trees rate
	retreat::Homes homes;
	long ratedHits = 0;
	std::vector<double> retreatMs;                            // each rating's time
	std::unordered_map<int, SentTo> sentTo;       // where each unit's last order sent it
	std::unordered_map<int, int> lastOrder;
	std::unordered_map<int, int> idleSince;
	std::unordered_map<int, Held> held;           // orders the governor held, by unit
	std::map<std::pair<int, int>, GestureState> gestureStates;
	std::array<long, EVENT_KINDS> eventCounts{};
	int decisions = 0;
	std::vector<double> decisionMs;
	bool rallyOn = true;
	std::unordered_set<int> factories;            // the team's finished factories
	std::vector<int> begun;                       // units begun since the last update, for their factories
	std::unordered_map<int, int> making;          // each factory's last unit begun, its unit def
	std::unordered_map<int, RallyPoint> rallies;  // each factory's rally point now
	std::vector<RallyPoint> rallyPoints;          // every rally point given, to know a unit leaving with one
	std::map<std::pair<int, int>, int> headingTo; // units begun since the last decision, by class and rally cell
	std::unordered_set<int> adopted;              // units on a rally order, before their first matching
	std::vector<std::array<float, CELLS>> maps;   // the general's last maps, per placed class
	std::vector<double> rallyMs;                  // each network run for rally points alone
	std::shared_ptr<long> repairLevelsDropped = std::make_shared<long>(0);
	struct {
		long set = 0;
		long cleared = 0;
		long adopted = 0;
		long kept = 0;
		long moved = 0;
	} rallyTotals;
	int minuteIndex = 0;
	Minute minute;
	Minute totals;
};

}  // namespace

void StartGeneralController(CCircuitAI* circuit)
{
	const int id = circuit->GetSkirmishAIId();
	ArmyControlMode mode;
	ParseArmyControl(EngineCallback(id)->SkirmishAI_OptionValues_getValueByKey(id, ARMY_CONTROL_OPTION), mode);
	if (mode == ArmyControlMode::GENERAL) {
		SetArmyController(id, std::make_unique<GeneralController>(circuit));
	}
}

}  // namespace reason8
