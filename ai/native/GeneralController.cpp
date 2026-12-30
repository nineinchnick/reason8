/* Reason8 army general controller; see GeneralController.h. GPL-2.0-or-later. */

#include "GeneralController.h"

#include "ArmyAnswers.h"
#include "ArmyControl.h"
#include "ArmyTrees.h"
#include "ControlInputs.h"
#include "ControlSetup.h"
#include "EnemySightings.h"
#include "EnemyUnits.h"
#include "Events.h"
#include "GeneralExplore.h"
#include "GeneralInputs.h"
#include "GeneralNetwork.h"
#include "GeneralPings.h"
#include "Governor.h"
#include "Model.h"
#include "NextOrder.h"
#include "RetreatInputs.h"
#include "RetreatOrders.h"
#include "ScriptStarts.h"
#include "Sha256.h"
#include "TeamNews.h"
#include "TeamPings.h"
#include "TeamSight.h"
#include "WorkerRetreat.h"

#include "CircuitAI.h"
#include "map/MapManager.h"
#include "module/BuilderManager.h"
#include "module/FactoryManager.h"
#include "setup/SetupManager.h"
#include "spring/SpringMap.h"
#include "task/UnitTask.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"
#include "util/math/Geometry.h"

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
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
const char* const MANIFEST_FORMAT = "reason8.army-general/3";
constexpr int FRAMES_PER_MINUTE = 60 * SECOND;
/* A unit with no order for this long counts as idle in the minute's line. */
constexpr int IDLE_FRAMES = 60 * SECOND;
constexpr int RETREAT_CHECK_FRAMES = SECOND / 2;
/* A unit going back is matched again over this share of its health, as BARb's
 * fighters rejoin (a stopgap for the officer). */
constexpr float RETURN_HEALTH = 0.98f;
/* Orders that put a place at the end of a unit's queue: MOVE, PATROL, FIGHT, and
 * ATTACK and AREA_ATTACK on the ground (reason8.army.general_data.PLACE_COMMANDS). */
constexpr std::array<int, 5> PLACE_COMMANDS = {10, 15, 16, 20, 21};
/* A decision slower than this is a slow one (the bot check's limit). */
constexpr double SLOW_MS = 50.;
/* Decisions in a row the network may fail to answer before the general gives up. */
constexpr int MAX_CONSECUTIVE_FAILURES = 3;
/* Enemy army in sight within this of a threat's first event is its size
 * (reason8.context.army.THREAT_REACH). */
constexpr float THREAT_REACH = 1200.f;
/* Where a unit counts as in the middle: its way to the enemy between these
 * (the central fifth). */
constexpr double MIDDLE_FROM = 0.4;
constexpr double MIDDLE_TO = 0.6;
constexpr int MAX_UNITS = 32000;
constexpr int MAX_FEATURES = 32000;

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
	bool moves = false;
	bool critter = false;  // Gaia's animals
	int building = -1;     // among BUILDING_NAMES
	int tech = 1;
	float range = 0.f;     // its weapons' reach
	bool mapWeapon = false;  // a tower whose weapon strikes the whole map
};

/* What the controller learned of a friendly unit: where its life began. */
struct Known {
	int team = -1;
	float x = 0.f, z = 0.f;
	int fromFrame = 0;
};

/* An order of the matching that the governor held: it is sent later, or
 * replaced by a newer decision before it is. */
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

/* Process-wide ally-team limits for learned team pings. */
std::mutex pingTeamsMutex;
std::map<int, learned_pings::TeamLimiter> pingTeams;

learned_pings::Limit TryTeamPing(
	int allyTeam, int frame, learned_pings::Kind kind, int mapCell, const learned_pings::Config& config)
{
	const std::lock_guard<std::mutex> lock(pingTeamsMutex);
	return pingTeams[allyTeam].TryConsume(frame, kind, mapCell, config);
}

void EraseTeamPing(int allyTeam)
{
	const std::lock_guard<std::mutex> lock(pingTeamsMutex);
	pingTeams.erase(allyTeam);
}

class GeneralController final : public ArmyController {
public:
	explicit GeneralController(CCircuitAI* circuit) : circuit(circuit)
	{
		const SSkirmishAICallback* engine = Engine();
		const char* inputs = engine->SkirmishAI_OptionValues_getValueByKey(Id(), LOG_INPUTS_OPTION);
		logInputs = inputs != nullptr && std::strcmp(inputs, "on") == 0;
		const char* retreatMode = engine->SkirmishAI_OptionValues_getValueByKey(Id(), GENERAL_RETREAT_OPTION);
		learnedOn = retreatMode == nullptr || *retreatMode == '\0' || std::strcmp(retreatMode, "learned") == 0;
		unknownRetreat = retreatMode != nullptr && *retreatMode != '\0' && !learnedOn && std::strcmp(retreatMode, "off") != 0;
		const char* script = engine->Game_getSetupScript(Id());
		const std::optional<explore::Mode> explored =
			explore::ModeOf(engine->SkirmishAI_OptionValues_getValueByKey(Id(), GENERAL_EXPLORE_OPTION));
		exploreMode = explored.value_or(explore::Mode::OFF);
		allyTeam = engine->Game_getMyAllyTeam(Id());
		gaiaTeam = engine->Game_getTeams(Id()) - 1;  // BAR appends Gaia after the playing teams
		width = static_cast<float>(engine->Map_getWidth(Id()) * 8);
		depth = static_cast<float>(engine->Map_getHeight(Id()) * 8);
		const char* map = engine->Map_getName(Id());
		mapName = map == nullptr ? "" : map;
		starts = ScriptStarts(script == nullptr ? "" : script, [this](int team) { return AllyTeamOf(team); });
		neutralListed = AlliancesAreMutual(engine, Id());
		if (!neutralListed) {
			Log("an alliance goes one way: the general sees no neutral enemy units");
		}
		Json::Value classes;
		ready = LoadModel(classes) && SetUpMap() && NetworkAnswers();
		if (unknownRetreat) {
			Notice("general_retreat_unknown", "unknown value of the AI option general_retreat: no unit goes back by the trees");
		}
		if (!explored) {
			Notice("general_explore_unknown", "unknown value of the AI option general_explore: the general's plan is played as it is");
		}
		learnedOn = learnedOn && ready && LoadRetreat(classes);
		if (ready) {
			++news::Of(allyTeam).subscribers;
			subscribed = true;
			if (hasPings) {
				pingsOn = StartLearnedPings();
			}
			LogModels();
			if (learnedOn && workers) {
				auto line = Event(events::Kind::worker_retreat_mode);
				workerMoves = NextOrderWorkers(Id());
				if (workerMoves) {
					workerMoves->Enable(workerTypes);
				}
				line.Str("mode", workerMoves ? "live" : "shadow").Object("cuts");
				for (const auto& [role, cut] : workers->cuts) {
					line.Num(role.c_str(), cut);
				}
			}
			if (exploreMode != explore::Mode::OFF) {
				exploreSeed = explore::SeedOf(script == nullptr ? "" : script);
				LogExploring();
			}
		}
	}

	/* Whether it can play this game, and has not given up since (DecisionFailed). */
	bool CanCommand() const override { return ready; }

	void Update(int frame, ArmyControl& control) override
	{
		if (!ready) {
			return;
		}
		if (!swept) {
			swept = true;
			SweepTeam(frame);
			mapFeatures = FeatureIds();
		}
		const int stateFrame = frame - 1;  // the moment, as the state export has it
		if (stateFrame >= 0 && IsPositionLineFrame(stateFrame)) {
			KnowFriends(frame);
			SamplePositions(stateFrame);
			LookForSightings(stateFrame);
		}
		if (stateFrame >= 0 && stateFrame % control::SNAPSHOT_LINE_FRAMES == 0) {
			KnowFriends(frame);
			SampleSnapshot(stateFrame);
		}
		if (stateFrame >= 0 && stateFrame % COVERAGE_FRAMES == 0) {
			SampleCoverage(stateFrame);
		}
		if (stateFrame >= 0 && stateFrame % general::SNAPSHOT_FRAMES == 0) {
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
		bool tick = false;
		unsigned kinds = 0;
		if (stateFrame > 0 && moments.Due(stateFrame, tick, kinds)) {
			Decide(frame, stateFrame, tick, kinds, control);
		}
	}

	void UnitChanged(int unitId, UnitChange change, int frame) override
	{
		if (workerMoves && change != UnitChange::ALLY_RECEIVED && change != UnitChange::FINISHED) {
			workerMoves->Forget(unitId);
		}
		if (!ready) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		// Recoil reports starting units at -1, before the export's first frame.
		const int lifeStart = std::max(0, frame);
		switch (change) {
			case UnitChange::CREATED:
			case UnitChange::RECEIVED: {
				workerHits.erase(unitId);
				float position[3] = {0.f, 0.f, 0.f};
				engine->Unit_getPos(Id(), unitId, position);
				known[unitId] = {circuit->GetTeamId(), ExportPlace(position[0]), ExportPlace(position[2]), frame};
				ForgetLines(unitId);
				finishedAt.erase(unitId);  // of the unit that had this id before
				if (change == UnitChange::RECEIVED) {
					// the engine tells no enemy leaving sight for a unit that changes hands
					EnemyGone(unitId, frame, Departure::friendly);
				}
				if (change == UnitChange::RECEIVED && !engine->Unit_isBeingBuilt(Id(), unitId)) {
					finishedAt[unitId] = lifeStart;
				}
				break;
			}
			case UnitChange::ALLY_RECEIVED:
				EnemyGone(unitId, frame, Departure::friendly);
				break;
			case UnitChange::FINISHED:
				finishedAt[unitId] = lifeStart;
				break;
			case UnitChange::DESTROYED:
			case UnitChange::GIVEN_AWAY:
				sight.Disowned(unitId);
				ForgetLines(unitId);
				known.erase(unitId);
				finishedAt.erase(unitId);
				idleSince.erase(unitId);
				assigned.erase(unitId);
				sentTo.erase(unitId);
				lastOrder.erase(unitId);
				Resolve(unitId, &GestureState::gone);
				hits.erase(unitId);
				workerHits.erase(unitId);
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
			ForgetLines(enemyId);
			sight.Left(enemyId, frame);
			return;
		}
		if (EnteredSight(enemyId, frame)) {
			Sighted(enemyId, frame);
		}
	}

	void EnemyDestroyed(int enemyId, int frame) override
	{
		EnemyGone(enemyId, frame, Departure::destroyed);
	}

	/* The one way a unit leaves the enemy the general knows of (EnemySightings::Gone),
	 * for the army's memory as well when it is the team's or an ally's now. */
	void EnemyGone(int unitId, int frame, Departure why)
	{
		sight.Gone(unitId, frame, why);
		Forgotten(unitId, why);
	}

	/* What the controller and the army's memory keep of a unit Gone. */
	void Forgotten(int unitId, Departure why)
	{
		ForgetLines(unitId);
		listedFrame = -1;  // a listing earlier in the frame has it
		switch (why) {
			case Departure::destroyed:
				break;  // the army's memory hears of it itself (ArmyEnemyDestroyed)
			case Departure::friendly:
				ArmyForgetEnemy(Id(), unitId);
				break;
		}
	}

	/* A unit's position lines and their health are its own only while the team
	 * has it, and an enemy's only while it stays in sight: a later unit can get
	 * its id. */
	void ForgetLines(int unitId)
	{
		positions.Forget(unitId);
		lineHealth.erase(unitId);
	}

	/* Enemy damage to a unit the learned retreat rates, as the state export
	 * counts it: no paralysis, and not by the team or its allies. An attacker
	 * out of sight is -1 to the AI; a weapon's hit then counts as the enemy's.
	 * The export lacks the weapon id and can only approximate this filter. */
	void UnitDamaged(const UnitDamage& damage, int frame) override
	{
		if (!ready || !learnedOn || damage.paralyzer || !(damage.damage > 0.f)) {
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
		} else if (workers && workerTypes.contains(defId) && finishedAt.contains(damage.unitId)
			&& engine->Unit_getTeam(Id(), damage.unitId) == Team() && !engine->Unit_isBeingBuilt(Id(), damage.unitId)) {
			workerHits[damage.unitId].Damaged(frame, damage.damage);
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
			EraseTeamPing(allyTeam);
		}
		subscribed = false;
		if (learnedOn) {
			if (workers) {
				Event(events::Kind::worker_retreat_totals, frame).Int("rated", workersRated);
			}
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
			.Int("sent_again", totals.sentAgain);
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

	/* The ally team of the engine's team `team`, -1 for a number it has no team for:
	 * the engine reads past its teams when asked about one. */
	int AllyTeamOf(int team) const
	{
		return team >= 0 && team < Engine()->Game_getTeams(Id()) ? Engine()->Game_getTeamAllyTeam(Id(), team) : -1;
	}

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
	 * is missing or does not read as this library builds its inputs. */
	bool LoadModel(Json::Value& classes) try
	{
		const std::string folder = Folder();
		std::string error;
		if (!ReadJson(folder + "/" + MANIFEST_FILE, manifest, error)) {
			Notice("general_missing", "no army general (" + error + ")");
			return false;
		}
		const Json::Value& settings = manifest["settings"];
		const Json::Value& knowledge = manifest["knowledge"];
		const auto names = [](const Json::Value& list) {
			std::vector<std::string> found;
			for (const Json::Value& name : list) {
				found.push_back(name.asString());
			}
			return found;
		};
		const std::vector<std::string> cellNames = names(manifest["channels"]["cells"]);
		const std::vector<std::string> staticNames = names(manifest["channels"]["static"]);
		const std::vector<std::string> globalNames = names(manifest["channels"]["global"]);
		channelIndex = ChannelIndex(cellNames, staticNames, globalNames);
		// bundles made before the general learned the map's start spots have no rule
		const bool namesStartRule = manifest.isMember("starts");
		startsFromSpots = namesStartRule && manifest["starts"].isString() && manifest["starts"].asString() == "map_spots";
		const bool layout = manifest["format"].asString() == MANIFEST_FORMAT && manifest["cell"].asInt() == CELL
			&& (startsFromSpots || !namesStartRule)
			&& manifest["side"].asInt() == SIDE && manifest["played_horizon"].asInt() == 60 * SECOND
			&& manifest["horizons"].size() == GeneralNetwork::HORIZONS && manifest["horizons"][1].asInt() == 60 * SECOND
			&& (SameNames(manifest["classes"], CLASS_NAMES) || SameNames(manifest["classes"], PLACED_CLASS_NAMES))
			&& !channelIndex.empty() && std::ranges::find(staticNames, "on_map") != staticNames.end()
			&& SameNames(manifest["moment_kinds"], MOMENT_KIND_NAMES) && settings["tick_frames"].asInt() == TICK_FRAMES
			&& TrainedOnWholeGames(settings)
			&& knowledge["unseen_frames"].asInt() == UNSEEN_FRAMES && knowledge["past_frames"].asInt() == PAST_FRAMES
			&& knowledge["clear_frames"].asInt() == CLEAR_FRAMES && knowledge["clear_coverage"].asFloat() == CLEAR_COVERAGE
			&& knowledge["clear_reach"].asFloat() == CLEAR_REACH && knowledge["commander_reach"].asFloat() == COMMANDER_REACH
			&& settings["debounce_frames"].asInt() == DEBOUNCE_FRAMES
			&& settings["snapshot_frames"].asInt() == general::SNAPSHOT_FRAMES && settings["arrival_frames"].asInt() == ARRIVAL_FRAMES
			&& settings["arrival_share"].asFloat() == ARRIVAL_SHARE && settings["arrival_metal"].asFloat() == ARRIVAL_METAL
			&& settings["big_metal"].asFloat() == BIG_METAL && settings["loss_frames"].asInt() == LOSS_FRAMES
			&& settings["damage_frames"].asInt() == DAMAGE_FRAMES && settings["event_frames"].asInt() == EVENT_FRAMES
			&& settings["event_half_life_frames"].asInt() == EVENT_HALF_LIFE_FRAMES;
		if (!layout) {
			Notice("general_unknown", "the army general's manifest does not match the inputs this library builds");
			return false;
		}
		if (!LoadPingConfig()) {
			Notice("general_unknown", "the army general's ping configuration does not match this library");
			return false;
		}
		for (const char* key : {"general", "unit_classes", "maps"}) {
			const std::string file = manifest[key]["file"].asString();
			if (HashOf(folder + "/" + file).sha256 != manifest[key]["sha256"].asString()) {
				Notice("general_unreadable", "the army general's " + file + " is not the one its manifest names");
				return false;
			}
		}
		Json::Value maps;
		if (!ReadJson(folder + "/" + manifest["unit_classes"]["file"].asString(), classes, error)
			|| !ReadJson(folder + "/" + manifest["maps"]["file"].asString(), maps, error)
			|| !network.Load(folder, manifest, error)) {
			Notice("general_unreadable", "cannot read the army general: " + error);
			return false;
		}
		placedClasses = manifest["classes"].size();
		ReadKinds(classes);
		for (const Json::Value& spot : maps["metal_spots"][mapName]) {
			spots.push_back({spot[0].asFloat(), spot[1].asFloat()});
		}
		for (const Json::Value& entry : maps["start_spots"][mapName]) {
			StartLayout& spotLayout = startLayouts.emplace_back();
			spotLayout.playersPerSide = entry["players_per_side"].asInt();
			for (Json::ArrayIndex side = 0; side < spotLayout.sides.size() && side < entry["sides"].size(); ++side) {
				for (const Json::Value& point : entry["sides"][side]) {
					spotLayout.sides[side].push_back({point[0].asFloat(), point[1].asFloat()});
				}
			}
		}
		for (const Json::Value& row : maps["terrain"][mapName]) {
			auto& columns = ground.emplace_back();
			for (const Json::Value& cell : row) {
				columns.push_back({cell[0].asFloat(), cell[1].asFloat(), cell[2].asFloat()});
			}
		}
		readsGround = std::ranges::find(staticNames, "height") != staticNames.end();
		if (ground.empty() && readsGround) {
			Notice("general_no_ground", "the army general knows no ground of " + mapName + ": it sees it flat and dry");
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
				const std::string building = entry["building"].isString() ? entry["building"].asString() : "";
				for (int index = 0; index < BUILDING_KINDS; ++index) {
					kind.building = building == BUILDING_NAMES[static_cast<std::size_t>(index)] ? index : kind.building;
				}
				kind.tech = entry["tech"].isNumeric() ? entry["tech"].asInt() : 1;
				kind.range = entry["range"].isNumeric() ? entry["range"].asFloat() : 0.f;
				kind.mapWeapon = entry["map_weapon"].isBool() && entry["map_weapon"].asBool();
				kind.builder = className == "builder";
				kind.commander = className == "commander";
				kind.structure = className == "factory" || className == "structure" || className == "defence";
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

	/* The map's cells for the player, the enemy starts it knows, the one across
	 * the front and the map's planes, from the starts of the start script and,
	 * for a general that learned them, the map's start spots. */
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
		if (readsGround && !ground.empty() && !GroundFits()) {
			Notice("general_ground_mismatch", "the army general's ground of " + mapName + " does not have the map's rows and columns of cells");
			return false;
		}
		if (startsFromSpots) {
			const std::vector<Start> enemies = EnemySpots(startLayouts, starts, own->allyTeam);
			if (enemies.empty()) {
				Notice("general_no_start_spots", "the army general knows no start spots of " + mapName + " for this many players: it cannot place the enemy starts");
				return false;
			}
			acrossSpot = AcrossSpot(mapName, starts, *own, enemies, width, depth);
			mapPlanes = MapInputs(layout, starts, own, enemies, acrossSpot, spots, ground);
			for (const Start& enemy : enemies) {
				enemyStarts.Add(enemy.x, enemy.z);
			}
		} else {
			const std::map<int, int> across = AcrossFront(mapName, starts, width, depth);
			const auto opponent = across.find(Team());
			acrossTeam = opponent == across.end() ? -1 : opponent->second;
			mapPlanes = MapInputs(layout, starts, own, acrossTeam, spots, ground);
			for (const Start& start : starts) {
				if (start.allyTeam != own->allyTeam) {
					enemyStarts.Add(start.x, start.z);
				}
			}
		}
		if (acrossTeam < 0 && acrossSpot < 0) {
			Notice("general_no_front", "no enemy start across the front known on " + mapName + ": every enemy start is one of the others");
		}
		coverage.Size(width, depth);
		for (const Start& start : starts) {
			if (start.allyTeam == own->allyTeam) {
				teammates.push_back(start.team);
			}
		}
		metalId = Engine()->getResourceByName(Id(), "Metal");
		energyId = Engine()->getResourceByName(Id(), "Energy");
		return true;
	}

	/* Whether the bundle's ground has a row of cells for every CELL of the map's
	 * depth and a column for every CELL of its width, as reason8.game.terrain
	 * cuts it from the map: a ground of another map, or of another size of
	 * cell, would put hills where the map has none. */
	bool GroundFits() const
	{
		const auto rows = static_cast<std::size_t>(static_cast<int>(depth) / CELL);
		const auto columns = static_cast<std::size_t>(static_cast<int>(width) / CELL);
		return ground.size() == rows
			&& std::ranges::all_of(ground, [columns](const auto& row) { return row.size() == columns; });
	}

	/* Loads optional learned ping configuration from manifest["pings"],
	 * rejecting booleans, fractional counts, and out-of-range values. */
	bool LoadPingConfig()
	{
		hasPings = manifest.isMember("pings");
		if (!hasPings) {
			return true;
		}
		const Json::Value& config = manifest["pings"];
		const Json::Value& outputs = manifest["general"]["outputs"];
		bool hasPingOutput = false;
		for (const Json::Value& name : outputs) {
			if (name.isString() && name.asString() == "ping_logits") {
				hasPingOutput = true;
			}
		}
		if (!hasPingOutput || !config.isObject() || !SameNames(config["kinds"], learned_pings::KIND_NAMES)
			|| !SameNames(config["labels"], learned_pings::LABELS)
			|| !config["thresholds"].isArray()
			|| config["thresholds"].size() != static_cast<Json::ArrayIndex>(learned_pings::KINDS)) {
			return false;
		}
		const auto readPositiveInt = [&config](const char* key, int& out) {
			const Json::Value& value = config[key];
			if (!value.isIntegral() || value.isBool()) {
				return false;
			}
			const Json::Int64 raw = value.asInt64();
			if (raw <= 0 || raw > std::numeric_limits<int>::max()) {
				return false;
			}
			out = static_cast<int>(raw);
			return true;
		};
		for (int kind = 0; kind < learned_pings::KINDS; ++kind) {
			const Json::Value& threshold = config["thresholds"][static_cast<Json::ArrayIndex>(kind)];
			if (!threshold.isNumeric() || threshold.isBool()) {
				return false;
			}
			pingConfig.thresholds[static_cast<std::size_t>(kind)] = threshold.asFloat();
		}
		if (!readPositiveInt("bot_cap_20m", pingConfig.botCap20m)
			|| !readPositiveInt("bot_bucket_cap", pingConfig.botBucketCap)
			|| !readPositiveInt("bot_refill_frames", pingConfig.botRefillFrames)
			|| !readPositiveInt("team_bucket_cap", pingConfig.teamBucketCap)
			|| !readPositiveInt("team_refill_frames", pingConfig.teamRefillFrames)) {
			return false;
		}
		return pingConfig.Valid();
	}

	/* The network answers a grid of the size its manifest names: run once at
	 * the start on this map without a unit on it, so that a bundle whose network
	 * reads another size is refused at once instead of failing at its first
	 * decision, which would leave the army without a general for the game. The map
	 * itself is there because a pushing general averages over its cells. */
	bool NetworkAnswers()
	{
		const Grid inputs = Selected(general::Inputs(View{}, layout, mapPlanes), channelIndex);
		GeneralNetwork::Answer answer;
		std::string error;
		if (!network.Run(inputs, MapMask(), PushMemory::NONE, answer, error)) {
			Notice("general_unreadable", "the army general does not answer a grid of its manifest's inputs: " + error);
			return false;
		}
		if (hasPings && !answer.pingsValid) {
			Notice("general_unreadable", "the army general's ping_logits output is invalid");
			return false;
		}
		return true;
	}

	std::vector<std::uint8_t> MapMask() const
	{
		std::vector<std::uint8_t> onMap(CELLS);
		for (int cell = 0; cell < CELLS; ++cell) {
			onMap[static_cast<std::size_t>(cell)] = mapPlanes[ON_MAP * CELLS + cell] > 0.f;
		}
		return onMap;
	}

	/* Learned pings obey only the AI option `team_pings` and the "never visible
	 * to the enemy" host guard (PingHost::Of). */
	bool StartLearnedPings()
	{
		const SSkirmishAICallback* engine = Engine();
		const char* option = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "team_pings");
		const bool wanted = option == nullptr || *option == '\0' || std::strcmp(option, "off") != 0;
		if (!wanted) {
			return ReportPingState(false, "off (the AI option team_pings)");
		}
		const char* script = engine->Game_getSetupScript(Id());
		const PingHost::Seen seen = PingHost::Of(script == nullptr ? "" : script, Team(), allyTeam,
			[this](int team) { return AllyTeamOf(team); });
		switch (seen) {
			case PingHost::ALLIES:
				return ReportPingState(true,
					"on: the markers are the AI's host's, a player of this ally team, and its allies see them");
			case PingHost::SPECTATORS:
				return ReportPingState(true,
					"on: the markers are the AI's host's, a spectator, and only spectators see them");
			case PingHost::ENEMIES:
				return ReportPingState(false,
					"off: the AI's host plays in another ally team, which would see the markers");
			case PingHost::UNKNOWN:
				break;
		}
		return ReportPingState(false,
			"off: the start script does not say who hosts the AI, so who would see the markers is not known");
	}

	bool ReportPingState(bool enabled, const std::string& reason) const
	{
		const std::string line = "Reason8 pings: team " + std::to_string(Team()) + ": " + reason;
		Engine()->Log_log(Id(), line.c_str());
		Event(events::Kind::pings_state).Bool("on", enabled).Str("text", reason);
		return enabled;
	}

	void EvaluatePings(int frame, int stateFrame, unsigned kinds, std::span<const std::uint8_t> onMap,
		std::span<const float> pingLogits)
	{
		const learned_pings::Evaluation eval = learned_pings::Evaluate(pingLogits, onMap, pingConfig);
		news::Point point{.team = Team(), .frame = frame, .x = 0.f, .z = 0.f, .label = {}};
		bool validPoint = false;
		if (eval.chosenCell >= 0) {
			layout.Centre(eval.chosenCell, point.x, point.z);
			validPoint = point.ClampToMap(Engine()->Map_getWidth(Id()), Engine()->Map_getHeight(Id()));
			if (!validPoint) {
				point.x = 0.f;
				point.z = 0.f;
			}
		}
		learned_pings::Limit limit = learned_pings::Limit::below_threshold;
		if (!pingsOn) {
			limit = learned_pings::Limit::off;
		} else if (eval.chosenKind >= 0 && validPoint) {
			limit = PingLimit(frame, kinds, static_cast<learned_pings::Kind>(eval.chosenKind), point);
		}
		const char* kindName = eval.chosenKind >= 0
			? learned_pings::KIND_NAMES[static_cast<std::size_t>(eval.chosenKind)]
			: "";
		const char* label = limit == learned_pings::Limit::allowed && eval.chosenKind >= 0
			? learned_pings::LABELS[static_cast<std::size_t>(eval.chosenKind)]
			: "";
		const float x = point.x;
		const float z = point.z;
		if (limit == learned_pings::Limit::allowed && eval.chosenKind >= 0) {
			point.label = label;
			SendPingMarker(std::move(point));
			Event(events::Kind::ping, frame)
				.Str("ping", kindName)
				.Str("label", label)
				.Num("x", x)
				.Num("z", z);
		} else if (pingsOn && eval.chosenKind >= 0 && validPoint) {
			Event(events::Kind::ping_held_back, frame)
				.Str("ping", kindName)
				.Str("limit", learned_pings::LimitName(limit))
				.Num("x", x)
				.Num("z", z);
		}
		events::Event logged = Event(events::Kind::general_ping_eval, frame);
		logged.Int("moment", stateFrame).Array("probs");
		for (const float prob : eval.maxProb) {
			logged.Item(prob);
		}
		logged.End().Array("cells");
		for (const int cell : eval.maxCell) {
			logged.Item(cell);
		}
		logged.End()
			.Str("ping", kindName)
			.Int("cell", eval.chosenCell)
			.Num("p", eval.chosenProb)
			.Str("limit", learned_pings::LimitName(limit))
			.Str("label", label)
			.Num("x", x)
			.Num("z", z);
	}

	/* Whether the player may say `kind` at `point` now; one it may say is counted as said. */
	learned_pings::Limit PingLimit(int frame, unsigned kinds, learned_pings::Kind kind, const news::Point& point)
	{
		if (learned_pings::AnswersPing(kinds)) {
			return learned_pings::Limit::answers_ping;
		}
		if (const auto limit = botPingLimiter.Check(frame, pingConfig); limit != learned_pings::Limit::allowed) {
			return limit;
		}
		const int mapCell = layout.Row(point.z) * SIDE + layout.Column(point.x);
		const learned_pings::Limit limit = TryTeamPing(allyTeam, frame, kind, mapCell, pingConfig);
		if (limit == learned_pings::Limit::allowed) {
			botPingLimiter.Consume(frame, pingConfig);
		}
		return limit;
	}

	void SendPingMarker(news::Point point)
	{
		float position[3] = {point.x, 0.f, point.z};
		SAddPointDrawCommand command = {position, point.label.c_str()};
		Engine()->Engine_handleCommand(Id(), COMMAND_TO_ID_ENGINE, -1, COMMAND_DRAWER_POINT_ADD, &command);
		if (auto* board = news::Subscribers(allyTeam)) {
			board->Sent(std::move(point));
		}
	}

	void LogModels()
	{
		const std::string folder = Folder();
		events::Event line = Event(events::Kind::general_models);
		line.Str("folder", MODELS_DIR)
			.Str("manifest_sha256", HashOf(folder + "/" + MANIFEST_FILE).sha256)
			.Str("general_sha256", manifest["general"]["sha256"].asString())
			.Str("starts", startsFromSpots ? "map_spots" : "script")
			.Int("across_team", acrossTeam)
			.Int("across_spot", acrossSpot)
			.Num("retreat_cut", learnedOn ? retreatCut.value : 0.f)
			.Str("retreat_cut_source", learnedOn ? retreatCut.source : "off")
			.Bool("log_inputs", logInputs);
		if (network.Pushes()) {
			line.Num("push_cut", network.PushCut());
		}
	}

	void LogExploring() const
	{
		const char* mode = nullptr;
		switch (exploreMode) {
			case explore::Mode::OFF:
				return;
			case explore::Mode::BLOCKS:
				mode = "blocks";
				break;
		}
		if (mode == nullptr) {
			return;
		}
		Event(events::Kind::general_explore)
			.Str("mode", mode)
			.Int("seed", exploreSeed)
			.Items("strengths", explore::STRENGTHS)
			.Int("block_frames", explore::BLOCK_FRAMES)
			.Int("first_frame", explore::FIRST_FRAME)
			.Int("end_frame", explore::END_FRAME);
	}

	/* The units the team had before the controller started. */
	void SweepTeam(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_UNITS);
		const int count = std::min(engine->getTeamUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		for (int index = 0; index < count; ++index) {
			const int unitId = ids[index];
			if (!(engine->Unit_getHealth(Id(), unitId) > 0.f)) {
				continue;
			}
			if (!known.contains(unitId)) {
				UnitChanged(unitId, UnitChange::CREATED, frame);
			}
			if (!finishedAt.contains(unitId) && !engine->Unit_isBeingBuilt(Id(), unitId)) {
				UnitChanged(unitId, UnitChange::FINISHED, frame);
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
		// the engine tells a gain of the team's or an ally's (UnitChanged); the
		// look holds the general to it should one come untold
		for (const int unitId : sight.Owned(friends, frame)) {
			Forgotten(unitId, Departure::friendly);
		}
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
				ForgetLines(unitId);
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			known.insert_or_assign(unitId, Known{team, ExportPlace(position[0]), ExportPlace(position[2]), frame - 1});
		}
		for (const int unitId : before) {
			const auto found = known.find(unitId);
			if (found != known.end() && found->second.team != Team()) {
				known.erase(found);
				ForgetLines(unitId);
			}
		}
	}

	/* The export's position line at `lineFrame`: every finished unit that
	 * moves, of the team, its allies and the enemy in sight. */
	void SamplePositions(int lineFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		const std::vector<int>& enemies = ListedEnemies();
		for (const auto units : {std::span<const int>(friends), std::span<const int>(enemies)}) {
			for (const int unitId : units) {
				const float health = engine->Unit_getHealth(Id(), unitId);
				const int defId = engine->Unit_getDef(Id(), unitId);
				if (health == 0.f || !InSight(engine, Id(), unitId) || defId < 0 || !KindOf(defId).moves
					|| engine->Unit_isBeingBuilt(Id(), unitId)) {
					continue;
				}
				float position[3];
				engine->Unit_getPos(Id(), unitId, position);
				positions.Add(unitId, lineFrame, ExportPlace(position[0]), ExportPlace(position[2]));
				lineHealth[unitId] = {
					.frame = lineFrame,
					.percent = control::ExportHealth(health, engine->Unit_getMaxHealth(Id(), unitId)),
				};
			}
		}
		// where the enemy in sight was, for the enemy army of a moment ago and the
		// commanders where last seen
		for (const int enemyId : enemies) {
			const control::Sample* line = positions.Before(enemyId, lineFrame + 1);
			if (line == nullptr || line->frame != lineFrame) {
				continue;
			}
			sight.Placed(enemyId, *line);
			if (sight.Stretches().contains(enemyId)) {
				auto& trail = enemyTrail[enemyId];
				trail.push_back(*line);
				while (!trail.empty() && trail.front().frame < lineFrame - PAST_FRAMES - TICK_FRAMES) {
					trail.pop_front();
				}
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
		if (sight.Counted(enemyId) || defId < 0 || !KindOf(defId).army || IsGaia(enemyId, defId)) {
			return;
		}
		if (engine->Unit_isBeingBuilt(Id(), enemyId)) {
			return;
		}
		if (!sight.CountSighting(enemyId, frame)) {
			return;
		}
		float position[3];
		engine->Unit_getPos(Id(), enemyId, position);
		const int column = layout.Column(ExportPlace(position[0])), row = layout.Row(ExportPlace(position[2]));
		if (!sightedCells.insert(column * SIDE + row).second) {
			return;
		}
		Happened(SIGHTING, frame, (column + 0.5f) * CELL, (row + 0.5f) * CELL, frame);
	}

	/* Enemy army in sight that no sighting counted yet: one that was built or
	 * created in sight, which the engine does not tell as coming into it, or
	 * one in sight since the record refused it (EnemySightings::Readmitted). */
	void LookForSightings(int lineFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		for (const int enemyId : sight.Readmitted(lineFrame)) {
			if (InSight(engine, Id(), enemyId)) {
				EnteredSight(enemyId, lineFrame);
			}
		}
		for (const int enemyId : ListedEnemies()) {
			if (InSight(engine, Id(), enemyId) && !sight.Counted(enemyId) && engine->Unit_getHealth(Id(), enemyId) > 0.f) {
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

	/* An event the player knows of from `known` on, of the threat news `news` told of. */
	void Happened(int kind, int frame, float x, float z, int known, long news = -1)
	{
		happenings.push_back({frame, kind, x, z, news});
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
			const int kind = own ? THREAT : ALLY_THREAT;
			const bool moved = threat.opened >= 0;
			const long opened = moved ? threat.opened : threat.id;
			if (!moved) {
				Happened(kind, threat.frame, threat.x, threat.z, stateFrame, opened);
			} else if (MoveThreat(happenings, opened, threat.frame, threat.x, threat.z)) {
				// heard again at its first event, as the training has it; a decision the
				// opening made or queued stays
				moments.Heard(MomentKindOf(kind), threat.frame, stateFrame);
				const bool big = std::ranges::any_of(happenings, [opened](const Happening& happening) {
					return happening.news == opened && happening.kind == BIG;
				});
				if (big) {
					moments.Heard(MomentKindOf(BIG), threat.frame, stateFrame);
				}
			} else {
				continue;  // already forgotten: nothing is read or logged
			}
			if (moved && !logInputs) {
				continue;  // a moved threat keeps its opening's size: measured only for the log
			}
			const ArmyNear around = EnemyArmyNear(ListedEnemies(), threat.x, threat.z, logInputs);
			if (!moved && around.metal >= BIG_METAL) {
				Happened(BIG, threat.frame, threat.x, threat.z, stateFrame, opened);
			}
			if (logInputs) {
				events::Event line = Event(events::Kind::general_threat);
				events::WriteGeneralThreat(line, {
					.moment = stateFrame,
					.threatFrame = threat.frame,
					.own = own,
					.x = threat.x,
					.z = threat.z,
					.metal = around.metal,
					.enemies = around.units,
				});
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

	struct ArmyNear {
		double metal = 0.;
		std::vector<int> units;  // in the order the engine lists them
	};

	/* The enemy army in the team's sight within THREAT_REACH of a place: a
	 * threat's size when it opens (reason8.context.army.threat_size). As there,
	 * a unit counts at its full metal from its creation to its destruction:
	 * one still being built, a plant's aircraft or a crashing one too. The
	 * units that make it are kept when `withUnits`, for the input log. */
	ArmyNear EnemyArmyNear(std::span<const int> enemies, float x, float z, bool withUnits) const
	{
		const SSkirmishAICallback* engine = Engine();
		ArmyNear found;
		for (const int enemyId : enemies) {
			const int defId = engine->Unit_getDef(Id(), enemyId);
			if (defId < 0 || !InSight(engine, Id(), enemyId) || IsGaia(enemyId, defId)) {
				continue;  // on radar only, or Gaia's
			}
			const Kind& kind = KindOf(defId);
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			if ((kind.army || kind.scout) && std::hypot(position[0] - x, position[2] - z) <= THREAT_REACH) {
				found.metal += kind.metal;
				if (withUnits) {
					found.units.push_back(enemyId);
				}
			}
		}
		return found;
	}

	/* The enemy units in sight or on radar now, without those the team saw
	 * destroyed that the engine still lists: the training counts a unit until
	 * its destruction, and the engine goes on listing a destroyed one, with
	 * less than no health as a crashing aircraft has before its end. Listed
	 * once a frame for every view of it, after a look at what the engine shows
	 * in sight no more. */
	const std::vector<int>& ListedEnemies()
	{
		const SSkirmishAICallback* engine = Engine();
		const int frame = engine->Game_getCurrentFrame(Id());
		if (frame != listedFrame) {
			listedFrame = frame;
			EndUnshownSight(frame);
			listedEnemies = sight.Admitted(EnemyUnitsInRadarAndLos(engine, Id(), MAX_UNITS, neutralListed), frame);
		}
		return listedEnemies;
	}

	/* Ends the sight of the enemies the engine shows in sight no more without
	 * having told it (EnemySightings::Unshown), as EnemySight ends one told.
	 * Each unit is asked by itself: the listing leaves out neutral units when
	 * alliances are not mutual. A unit in sight has a type; with cheats on the
	 * engine names team 0 as the owner of a unit that is no more, and no type. */
	void EndUnshownSight(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		const auto shownInSight = [this, engine](int unitId) {
			return InSight(engine, Id(), unitId) && engine->Unit_getDef(Id(), unitId) >= 0;
		};
		for (const int enemyId : sight.Unshown(shownInSight, frame)) {
			ForgetLines(enemyId);
		}
	}

	/* Where the enemy in sight or on radar stands at the export's snapshot at
	 * `stateFrame`: the enemy commanders in sight, and the last place of each,
	 * where the queries remember a unit that leaves (moving_states.sql). */
	void SampleSnapshot(int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		for (const int enemyId : ListedEnemies()) {
			if (engine->Unit_getHealth(Id(), enemyId) == 0.f) {
				continue;  // dying
			}
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			const float x = ExportPlace(position[0]), z = ExportPlace(position[2]);
			sight.Placed(enemyId, {.frame = stateFrame, .x = x, .z = z});
		}
	}

	/* A unit's health as the queries read it: from its last position line since
	 * `fromFrame`, when its life or an enemy's stretch of sight began, else full. */
	float HealthAt(int unitId, int fromFrame) const
	{
		const auto found = lineHealth.find(unitId);
		if (found == lineHealth.end() || found->second.frame < fromFrame) {
			return 1.f;
		}
		return static_cast<float>(found->second.percent) / 100.f;
	}

	/* Where the player last sent `unitId`: the last place in its order queue as it
	 * stands, the way the queries read the export's army queues. */
	std::optional<std::array<float, 2>> Heading(int unitId) const
	{
		const SSkirmishAICallback* engine = Engine();
		for (int index = engine->Unit_getCurrentCommands(Id(), unitId) - 1; index >= 0; --index) {
			const int command = engine->Unit_CurrentCommand_getId(Id(), unitId, index);
			if (std::ranges::find(PLACE_COMMANDS, command) == PLACE_COMMANDS.end()) {
				continue;
			}
			float position[3];
			if (engine->Unit_CurrentCommand_getParams(Id(), unitId, index, position, 3) == 3) {
				return std::array<float, 2>{position[0], position[2]};
			}
		}
		return std::nullopt;
	}

	/* The team's sight at the export's coverage sample at `stateFrame`, and the enemy
	 * starts it saw cleared by then. */
	void SampleCoverage(int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		ReadSightMap(engine, Id(), sightMap);
		coverage.Sample(stateFrame, SquaresInSight(sightMap, coverage));
		std::vector<std::array<float, 2>> groundArmy, seenCommanders;
		for (const int unitId : friends) {
			const auto life = known.find(unitId);
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (life == known.end() || defId < 0 || engine->Unit_getHealth(Id(), unitId) <= 0.f
				|| engine->Unit_isBeingBuilt(Id(), unitId)) {
				continue;
			}
			const Kind& kind = KindOf(defId);
			const bool flies = kind.armyClass >= 0
				&& (std::string_view(CLASS_NAMES[static_cast<std::size_t>(kind.armyClass)]) == "air"
					|| std::string_view(CLASS_NAMES[static_cast<std::size_t>(kind.armyClass)]) == "fighter"
					|| std::string_view(CLASS_NAMES[static_cast<std::size_t>(kind.armyClass)]) == "naval");
			if ((kind.army || kind.scout) && !flies) {
				float x = 0.f, z = 0.f;
				Placed(unitId, life->second, stateFrame, x, z);
				groundArmy.push_back({x, z});
			}
		}
		for (const auto& [enemyId, seenCommander] : sight.Commanders()) {
			if (seenCommander.inSight) {
				seenCommanders.push_back({seenCommander.x, seenCommander.z});
			}
		}
		enemyStarts.Sample(coverage, layout, groundArmy, seenCommanders);
	}

	/* An enemy came into the team's sight: its stretch of sight begins, and a
	 * commander is where it is seen. False for no enemy the team counts, and
	 * for one that comes into sight destroyed (InSightDestroyed): the team saw
	 * no more of it than before. */
	bool EnteredSight(int enemyId, int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		const int defId = engine->Unit_getDef(Id(), enemyId);
		if (defId < 0 || IsGaia(enemyId, defId)) {
			return false;
		}
		if (InSightDestroyed(engine, Id(), enemyId)) {
			listedFrame = -1;  // a listing earlier in the frame can have it, as a blip
			return false;
		}
		ForgetFriendLost(enemyId);
		float position[3];
		engine->Unit_getPos(Id(), enemyId, position);
		const float x = ExportPlace(position[0]), z = ExportPlace(position[2]);
		return sight.Entered(enemyId, frame, x, z, defId, KindOf(defId).commander);
	}

	/* The engine does not tell that an ally lost a unit to the enemy. When the unit
	 * comes into sight as the enemy's, the last look can still have it as a friend. */
	void ForgetFriendLost(int enemyId)
	{
		const SSkirmishAICallback* engine = Engine();
		const int ownerAllyTeam = engine->Unit_getAllyTeam(Id(), enemyId);
		if (!sight.IsFriendly(enemyId) || ownerAllyTeam < 0 || engine->Game_isAllied(Id(), ownerAllyTeam, allyTeam)) {
			return;
		}
		sight.Disowned(enemyId);
		std::erase(friends, enemyId);
		known.erase(enemyId);
		finishedAt.erase(enemyId);
		ForgetLines(enemyId);
	}

	/* The enemy army the team had in sight at `pastFrame`, where the export placed it
	 * then (08_knowledge.sql's past_enemy_cells). */
	std::vector<general::Placed> ArmyInSightAt(int pastFrame)
	{
		std::vector<general::Placed> found;
		auto& sightings = sight.Stretches();
		for (auto entry = sightings.begin(); entry != sightings.end();) {
			auto& [enemyId, stretches] = *entry;
			std::erase_if(stretches, [pastFrame](const EnemySightings::Stretch& stretch) { return stretch.until <= pastFrame - SECOND; });
			if (stretches.empty()) {
				enemyTrail.erase(enemyId);
				entry = sightings.erase(entry);
				continue;
			}
			const auto covering = std::ranges::find_if(stretches,
				[pastFrame](const EnemySightings::Stretch& stretch) { return stretch.from <= pastFrame && stretch.until > pastFrame; });
			const Kind* counted = covering == stretches.end() ? nullptr : &KindOf(covering->defId);
			if (counted != nullptr && (counted->army || counted->scout)) {
				general::Placed enemy{covering->x, covering->z, counted->metal};
				const auto trail = enemyTrail.find(enemyId);
				if (trail != enemyTrail.end()) {
					// a line of this stretch of sight only: one of an earlier stretch is
					// where the team saw it before it went out of sight
					for (const control::Sample& line : trail->second) {
						if (line.frame >= covering->from && line.frame <= pastFrame) {
							enemy.x = line.x;
							enemy.z = line.z;
						}
					}
				}
				found.push_back(enemy);
			}
			++entry;
		}
		return found;
	}

	std::unordered_set<int> FeatureIds() const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_FEATURES);
		ids.resize(std::min(engine->getFeatures(Id(), ids.data(), MAX_FEATURES), MAX_FEATURES));
		return {ids.begin(), ids.end()};
	}

	/* Metal in the wrecks and heaps made during the game, where they lie. */
	std::vector<general::Placed> Wrecks() const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_FEATURES);
		ids.resize(std::min(engine->getFeatures(Id(), ids.data(), MAX_FEATURES), MAX_FEATURES));
		std::vector<general::Placed> found;
		for (const int featureId : ids) {
			if (mapFeatures.contains(featureId)) {
				continue;
			}
			const int defId = engine->Feature_getDef(Id(), featureId);
			const float metal = defId < 0 ? 0.f
				: engine->FeatureDef_getContainedResource(Id(), defId, metalId) * engine->Feature_getReclaimLeft(Id(), featureId);
			if (!(metal > 0.f)) {
				continue;
			}
			float position[3];
			engine->Feature_getPosition(Id(), featureId, position);
			found.push_back({position[0], position[2], metal});
		}
		return found;
	}

	/* The player's and its team's income, as the export's resource lines have it. */
	Economy Income() const
	{
		const SSkirmishAICallback* engine = Engine();
		Economy economy;
		economy.ownMetal = engine->Economy_getIncome(Id(), metalId);
		economy.ownEnergy = engine->Economy_getIncome(Id(), energyId);
		for (const int team : teammates) {
			economy.teamMetal += std::max(engine->Game_getTeamResourceIncome(Id(), team, metalId), 0.f);
			economy.teamEnergy += std::max(engine->Game_getTeamResourceIncome(Id(), team, energyId), 0.f);
		}
		return economy;
	}

	/* What the team knew at the moment `stateFrame`. */
	View Look(int frame, int stateFrame, bool tick, unsigned kinds)
	{
		const SSkirmishAICallback* engine = Engine();
		View view;
		view.frame = stateFrame;
		view.tick = tick;
		view.kinds = kinds;
		for (const int unitId : friends) {
			const auto life = known.find(unitId);
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (life == known.end() || !CountsAsFriendly(engine, Id(), unitId, defId)) {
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
			unit.moves = kind.moves;
			unit.building = kind.building;
			unit.tech = kind.tech;
			unit.health = unit.own && unit.army ? HealthAt(unitId, life->second.fromFrame) : 1.f;
			view.friends.push_back(unit);
			if (unit.own && unit.army) {
				view.armyMetal += unit.metal;
				++view.armyUnits;
				if (const auto heading = Heading(unitId)) {
					view.headings.push_back({.x = (*heading)[0], .z = (*heading)[1], .metal = unit.metal});
				}
			}
			if (unit.own && unit.scout) {
				view.scoutMetal += unit.metal;
			}
		}
		for (const int enemyId : ListedEnemies()) {
			const float health = engine->Unit_getHealth(Id(), enemyId);
			const int defId = engine->Unit_getDef(Id(), enemyId);
			if (health == 0.f || IsGaia(enemyId, defId)) {
				continue;  // dying, or Gaia's
			}
			Enemy enemy;
			enemy.unitId = enemyId;
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			enemy.x = ExportPlace(position[0]);
			enemy.z = ExportPlace(position[2]);
			enemy.inSight = InSight(engine, Id(), enemyId);
			if (enemy.inSight && defId >= 0) {
				const Kind& kind = KindOf(defId);
				const std::optional<control::Sample> place = sight.PlaceInSight(enemyId, stateFrame, positions);
				if (kind.moves && place.has_value()) {
					enemy.x = place->x;
					enemy.z = place->z;
				}
				enemy.owner = engine->Unit_getTeam(Id(), enemyId);
				enemy.metal = kind.metal;
				enemy.mobileArmy = kind.army || kind.scout;
				enemy.moves = kind.moves;
				enemy.armyClass = kind.army ? kind.armyClass : -1;
				enemy.building = kind.building;
				enemy.tech = kind.tech;
				enemy.range = kind.range;
				enemy.mapWeapon = kind.mapWeapon;
				// the engine tells no coming into sight for one built in it: all its lines count
				enemy.health = enemy.mobileArmy ? HealthAt(enemyId, sight.InSightSince(enemyId).value_or(0)) : 1.f;
			}
			view.enemies.push_back(enemy);
		}
		for (const EnemyMemory::Remembered& seen : ArmyRemembered(Id(), frame, stateFrame, friends)) {
			if (!sight.Admits(seen.unitId, stateFrame)) {
				continue;  // the army's memory keeps its own record of the destroyed
			}
			const Kind& kind = KindOf(seen.defId);
			RememberedEnemy enemy;
			enemy.unitId = seen.unitId;
			const control::Sample place = sight.Where(seen);
			enemy.x = place.x;
			enemy.z = place.z;
			enemy.typeKnown = seen.defId >= 0;
			enemy.moves = seen.moves;
			enemy.mobileArmy = kind.army || kind.scout;
			enemy.metal = kind.metal;
			enemy.building = kind.building;
			enemy.range = kind.range;
			enemy.mapWeapon = kind.mapWeapon;
			enemy.ageFrames = stateFrame - seen.until;
			view.remembered.push_back(enemy);
		}
		view.sight = coverage.Cells(layout);
		view.enemyArmyBefore = ArmyInSightAt(stateFrame - PAST_FRAMES);
		for (const auto& [enemyId, seen] : sight.Commanders()) {
			view.commanders.push_back({seen.x, seen.z, seen.inSight ? 0 : std::max(stateFrame - seen.lastSeen, 0)});
		}
		view.wrecks = Wrecks();
		view.unclearedStarts = enemyStarts.Uncleared();
		view.economy = Income();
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
		View view = Look(frame, stateFrame, tick, kinds);
		if (view.armyUnits == 0) {
			return;  // a moment needs the player's army
		}
		float enemyArmy = 0.f;
		for (const Enemy& enemy : view.enemies) {
			enemyArmy += enemy.inSight && enemy.mobileArmy ? enemy.metal : 0.f;
		}
		largestEnemyArmy = std::max(largestEnemyArmy, enemyArmy);
		view.economy.largestEnemyArmy = largestEnemyArmy;
		const Grid every = general::Inputs(view, layout, mapPlanes);
		const Grid inputs = Selected(every, channelIndex);
		const std::vector<std::uint8_t> onMap = MapMask();
		const int lastTarget = pushMemory.Last();
		GeneralNetwork::Answer answer;
		std::string error;
		if (!network.Run(inputs, onMap, lastTarget, answer, error)) {
			DecisionFailed(error, frame);
			return;
		}
		if (consecutiveFailures > 0) {
			Log("the army general answers again after " + std::to_string(consecutiveFailures) + " failed decisions in a row");
			consecutiveFailures = 0;
		}
		if (answer.push) {
			pushMemory.Answered(tick, answer.push->target);
		}
		if (hasPings) {
			if (answer.pingsValid) {
				EvaluatePings(frame, stateFrame, kinds, onMap, answer.pingLogits);
			} else {
				hasPings = false;
				pingsOn = false;
				Notice("general_pings_failed", "the army general produced invalid ping logits: pings disabled for this game");
			}
		}
		std::vector<std::array<float, CELLS>> acted(placedClasses);
		for (int armyClass = 0; armyClass < placedClasses; ++armyClass) {
			// the class's second horizon: 60 s
			const float* played = answer.logShares.data() + static_cast<std::ptrdiff_t>(armyClass * GeneralNetwork::HORIZONS + 1) * CELLS;
			acted[static_cast<std::size_t>(armyClass)] = Shares(played, mapPlanes);
		}
		const std::optional<explore::Block> block = explore::BlockAt(exploreMode, exploreSeed, Team(), stateFrame);
		std::vector<std::array<float, CELLS>> planned;  // the general's own shares, where a draw shifts them
		if (block && !block->control) {
			planned = acted;
			explore::ShiftPlan(acted, *block, every, mapPlanes);
		}
		std::vector<ArmyUnit> army = Army(control);
		std::erase_if(army, [this](const ArmyUnit& unit) { return retreats.Contains(unit.id); });
		const std::unordered_map<int, int> cells = Assign(army, acted, assigned, layout);
		events::Event decision = Event(events::Kind::general_decision, frame);
		decision.Int("moment", stateFrame).Bool("tick", tick).Array("kinds");
		for (int kind = 0; kind < static_cast<int>(MOMENT_KIND_NAMES.size()); ++kind) {
			if ((kinds >> kind) & 1u) {
				decision.Item(MOMENT_KIND_NAMES[static_cast<std::size_t>(kind)]);
			}
		}
		decision.End()
			.Num("army_metal", view.armyMetal)
			.Int("army_units", view.armyUnits);
		if (block) {
			decision.Int("explore_block", block->index)
				.Bool("explore_control", block->control)
				.Items("explore_draw", block->draw);
		}
		if (answer.push) {
			LogPush(decision, *answer.push, lastTarget);
		}
		decision.Array("classes");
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
					.Items("acted", acted[static_cast<std::size_t>(armyClass)]);
				if (!planned.empty() && explore::Explores(armyClass)) {
					decision.Items("planned", planned[static_cast<std::size_t>(armyClass)]);
				}
				decision.End();
			}
		}
		decision.End();
		Order(frame, ++decisions, army, cells, control, decision);
		const double ms = Timed(started);
		decision.Num("ms", ms);
		++minute.decisions;
		minute.ticks += tick;
		if (logInputs) {
			std::vector<std::uint8_t> bytes;
			// every channel the library makes, those the network does not read too
			bytes.reserve(every.size() * 2);
			for (const float value : every) {
				const std::uint16_t bits = HalfBits(value);
				bytes.push_back(static_cast<std::uint8_t>(bits & 0xffu));
				bytes.push_back(static_cast<std::uint8_t>(bits >> 8));
			}
			events::Event logged = Event(events::Kind::general_inputs, frame);
			logged.Int("moment", stateFrame).Str("grid", Base64(bytes));
			LogEnemies(logged, view);
		}
	}

	/* The army keeps its orders over a failure: an input that is wrong for a moment is
	 * right again at the next decision. */
	void DecisionFailed(const std::string& error, int frame)
	{
		++consecutiveFailures;
		ready = consecutiveFailures < MAX_CONSECUTIVE_FAILURES;
		Notice("general_failed", "the army general failed (attempt " + std::to_string(consecutiveFailures) + " of "
			+ std::to_string(MAX_CONSECUTIVE_FAILURES) + "): " + error
			+ (ready ? "; it skips this decision and tries again at the next" : "; it gives no more orders"));
		if (!ready) {
			retreats.Stop(frame);
			hits.clear();
			workerHits.clear();
			if (workerMoves) {
				workerMoves->HandBack();
			}
		}
	}

	/* The grid is turned to each player's own start, so teammates who push at one start
	 * name other cells: its place on the map tells that they agree. */
	void LogPush(events::Event& decision, const GeneralNetwork::Push& push, int lastTarget) const
	{
		decision.Num("push_chance", push.chance).Int("push_last", lastTarget).Int("push_target", push.target);
		if (push.target == PushMemory::NONE) {
			return;
		}
		float x = 0.f, z = 0.f;
		layout.Centre(push.target, x, z);
		decision.Num("push_x", x).Num("push_z", z);
	}

	/* Each enemy of the view as the library placed it, for `bot check` to compare unit by
	 * unit: in sight or on radar [id, x, z, in sight, army], remembered [id, x, z, age
	 * in frames, moves, army, type known]. */
	static void LogEnemies(events::Event& logged, const View& view)
	{
		logged.Array("enemies");
		for (const Enemy& enemy : view.enemies) {
			logged.Array(nullptr)
				.Item(enemy.unitId)
				.Item(static_cast<int>(enemy.x))
				.Item(static_cast<int>(enemy.z))
				.Item(enemy.inSight ? 1 : 0)
				.Item(enemy.mobileArmy ? 1 : 0)
				.End();
		}
		logged.End().Array("remembered");
		for (const RememberedEnemy& enemy : view.remembered) {
			logged.Array(nullptr)
				.Item(enemy.unitId)
				.Item(static_cast<int>(enemy.x))
				.Item(static_cast<int>(enemy.z))
				.Item(enemy.ageFrames)
				.Item(enemy.moves ? 1 : 0)
				.Item(enemy.mobileArmy ? 1 : 0)
				.Item(enemy.typeKnown ? 1 : 0)
				.End();
		}
		logged.End();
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
	bool LoadRetreat(const Json::Value& classes) try
	{
		const std::string folder = Folder();
		const Json::Value& entry = manifest["retreat"];
		std::string error;
		Json::Value trees, units;
		for (const char* key : {"trees", "units"}) {
			const std::string file = entry[key]["file"].asString();
			if (file.empty() || HashOf(folder + "/" + file).sha256 != entry[key]["sha256"].asString()) {
				Notice("general_retreat_unreadable", "the learned retreat's " + std::string(key)
					+ " are not the ones the general's manifest names: no unit goes back");
				return false;
			}
		}
		if (!ReadJson(folder + "/" + entry["trees"]["file"].asString(), trees, error)
			|| !retreatTrees.Read(trees, error)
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
		try {
			workers = retreat::WorkerRetreat::Read(entry, trees, units, classes);
		} catch (const std::exception& exception) {
			Notice("worker_retreat_invalid", std::string("cannot score workers: ") + exception.what());
		}
		if (!logInputs && !NextOrderWorkers(Id())) {
			workers.reset();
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
			if (workers && name != nullptr) {
				const auto found = workers->types.find(name);
				if (found != workers->types.end() && workers->cuts.contains(workers->Role(found->second))) {
					workerTypes.emplace(defId, found->second);
				}
			}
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

	struct Hit {
		int unitId;
		const retreat::UnitType& type;
		int healthPercent;
		circuit::CCircuitUnit* unit;
	};

	/* The learned retreat, the trigger of a stopgap for the officer: each half
	 * second every ground or naval army unit of the task hit in the last second
	 * gets its risk of dying in the next 20 s from the trees, and at or above
	 * the cut goes back. Where it goes and when it returns follow BARb (SendBack, Retreating), stopgaps too. */
	void RateHits(int frame, int stateFrame, ArmyControl& control)
	{
		RetreatCheck check{frame, std::chrono::steady_clock::now()};
		const SSkirmishAICallback* engine = Engine();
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
			unitHits.Observe(stateFrame, healthPercent);
			if (Retreating(unitId, *unit, frame) || retreats.CoolingDown(unitId, frame) || !unitHits.Hit(stateFrame)) {
				continue;
			}
			rated.push_back({unitId, RetreatTypeOf(defId), healthPercent, unit});
		}
		const auto workerRows = HitWorkers(stateFrame);
		check.workers = static_cast<int>(workerRows.size());
		check.units = static_cast<int>(control.Units().size());
		check.rated = static_cast<int>(rated.size());
		check.Lap(check.unitsMs);
		if (rated.empty() && workerRows.empty()) {
			EndRetreatCheck(check);
			return;
		}
		const std::vector<retreat::Neighbour> neighbours = RetreatNeighbours(rated.empty());
		check.neighbours = static_cast<int>(neighbours.size());
		check.Lap(check.neighboursMs);
		Gesture gesture;
		gesture.command = Gesture::Command::MOVE;
		for (const Hit& hit : rated) {
			const retreat::Row row = RetreatRow(hit, stateFrame, hits.at(hit.unitId), neighbours);
			const float risk = retreatTrees.Probability(row);
			++ratedHits;
			if (logInputs) {
				const auto writing = std::chrono::steady_clock::now();
				Event(events::Kind::general_retreat_inputs, frame)
					.Int("moment", stateFrame)
					.Int("unit", hit.unitId)
					.Num("risk", risk)
					.Items("inputs", row);
				check.logMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - writing).count();
			}
			// NaN stays; so does a unit at the return's health, which would be
			// matched again at the next check
			if (!(risk >= retreatCut.value) || hit.unit->GetHealthPercent() > RETURN_HEALTH) {
				continue;
			}
			SendBack(hit.unitId, *hit.unit, gesture);
		}
		for (const Hit& hit : workerRows) {
			const auto row = RetreatRow(hit, stateFrame, workerHits.at(hit.unitId), neighbours);
			const auto role = workers->Role(hit.type);
			const float risk = workers->Risk(hit.type, row);
			const float cut = workers->cuts.at(role);
			const int life = finishedAt.at(hit.unitId);
			++workersRated;
			if (workerMoves && risk >= cut) {
				workerMoves->Trigger(hit.unit, life, stateFrame, workerHits.at(hit.unitId));
			}
			if (!logInputs) {
				continue;
			}
			const auto writing = std::chrono::steady_clock::now();
			Event(events::Kind::worker_retreat_inputs, frame)
				.Int("moment", stateFrame).Int("unit", hit.unitId).Str("role", role).Int("life", life)
				.Items("inputs", row);
			Event(events::Kind::worker_retreat_score, frame)
				.Int("moment", stateFrame).Int("unit", hit.unitId).Str("role", role).Int("life", life)
				.Num("risk", risk).Num("cut", cut).Bool("would_retreat", risk >= cut);
			check.logMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - writing).count();
		}
		check.Lap(check.rateMs);
		check.rateMs -= check.logMs;
		if (!gesture.orders.empty()) {
			for (const auto& order : retreats.Start(control, gesture, frame)) {
				StartRetreat(order.unitId, frame);
			}
		}
		check.sent = static_cast<int>(gesture.orders.size());
		check.Lap(check.ordersMs);
		EndRetreatCheck(check);
	}

	std::vector<Hit> HitWorkers(int stateFrame)
	{
		std::vector<Hit> rated;
		if (!workers || !circuit->IsInitialized() || !circuit->GetBuilderManager()) {
			return rated;
		}
		const auto* engine = Engine();
		using Type = circuit::IUnitTask::Type;
		// GetTeamUnits is ordered by unit id. Idle and waiting workers have tasks too.
		for (const auto& [id, unit] : circuit->GetTeamUnits()) {
			if (!unit || unit->IsDead() || unit->GetManager() != circuit->GetBuilderManager()
				|| !unit->GetCircuitDef() || !unit->GetCircuitDef()->IsMobile()
				|| engine->Unit_getTeam(Id(), id) != Team() || engine->Unit_isBeingBuilt(Id(), id)) {
				continue;
			}
			const auto type = workerTypes.find(engine->Unit_getDef(Id(), id));
			const auto life = finishedAt.find(id);
			const float health = engine->Unit_getHealth(Id(), id);
			if (type == workerTypes.end() || life == finishedAt.end() || life->second > stateFrame || !(health > 0.f)) {
				continue;
			}
			const int percent = control::ExportHealth(health, engine->Unit_getMaxHealth(Id(), id));
			auto& history = workerHits[id];
			history.Observe(stateFrame, percent);
			const auto* task = unit->GetTask();
			if (!task || task->GetManager() != unit->GetManager() || task->GetType() == Type::NIL
				|| (task->GetType() == Type::PLAYER && !(workerMoves && workerMoves->Owns(id, task)))) {
				continue;
			}
			if (workerMoves) {
				workerMoves->Check(unit, life->second, history, stateFrame);
			}
			if (!history.Hit(stateFrame)) {
				continue;
			}
			rated.push_back({id, type->second, percent, unit});
		}
		return rated;
	}

	retreat::Row RetreatRow(const Hit& hit, int stateFrame, const retreat::UnitHits& unitHits,
		const std::vector<retreat::Neighbour>& neighbours) const
	{
		float position[3];
		Engine()->Unit_getPos(Id(), hit.unitId, position);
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
		return retreat::Inputs(moment, hit.type, around, homes);
	}

	/* One retreat check's time by part, so that a slow one can be told apart
	 * from a host that stalled: a stall shows in a part that is cheap in every
	 * other check, work in the part that grew with the units. */
	struct RetreatCheck {
		int frame;
		std::chrono::steady_clock::time_point started;
		std::chrono::steady_clock::time_point lap = started;
		int units = 0;
		int rated = 0;
		int workers = 0;
		int neighbours = 0;
		int sent = 0;
		double unitsMs = 0.;
		double neighboursMs = 0.;
		double rateMs = 0.;
		double logMs = 0.;  // writing the inputs to the event file, apart from rating them
		double ordersMs = 0.;

		void Lap(double& partMs)
		{
			const auto now = std::chrono::steady_clock::now();
			partMs = std::chrono::duration<double, std::milli>(now - lap).count();
			lap = now;
		}

		double Ms() const { return std::chrono::duration<double, std::milli>(lap - started).count(); }
	};

	void EndRetreatCheck(const RetreatCheck& check)
	{
		const double ms = check.Ms();
		retreatMs.push_back(ms);
		if (ms <= SLOW_MS) {
			return;
		}
		Event(events::Kind::slow_retreat, check.frame)
			.Num("ms", ms)
			.Num("units_ms", check.unitsMs)
			.Num("neighbours_ms", check.neighboursMs)
			.Num("rate_ms", check.rateMs)
			.Num("log_ms", check.logMs)
			.Num("orders_ms", check.ordersMs)
			.Int("units", check.units)
			.Int("rated", check.rated)
			.Int("neighbours", check.neighbours)
			.Int("sent", check.sent)
			.Int("workers", check.workers);
	}

	/* What the learned retreat counts around a hit unit: the finished army of
	 * the team and its allies, and the enemy's finished army and defences in
	 * the team's sight, Gaia's left out. */
	std::vector<retreat::Neighbour> RetreatNeighbours(bool workersOnly)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<retreat::Neighbour> neighbours;
		const auto add = [&](int unitId, bool side) {
			const int defId = engine->Unit_getDef(Id(), unitId);
			const retreat::UnitType& type = RetreatTypeOf(defId);
			if (defId < 0 || (!type.army && !(type.defence && !side)) || engine->Unit_isBeingBuilt(Id(), unitId)) {
				return;
			}
			if (!AliveForRetreat(unitId, side)) {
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
		// in sight, as the training's enemy, and the neutral ones too: a crashing
		// aircraft counts until its destruction
		// A worker-only check must not end sightings in the general's memory.
		const int frame = engine->Game_getCurrentFrame(Id());
		const auto addEnemy = [&](int enemyId) {
			if (InSight(engine, Id(), enemyId) && engine->Unit_getTeam(Id(), enemyId) != gaiaTeam) {
				add(enemyId, false);
			}
		};
		if (workersOnly && frame != listedFrame) {
			for (const int id : EnemyUnitsInRadarAndLos(engine, Id(), MAX_UNITS, neutralListed)) {
				if (sight.Admits(id, frame)) {
					addEnemy(id);
				}
			}
		} else {
			std::ranges::for_each(ListedEnemies(), addEnemy);
		}
		return neighbours;
	}

	/* Whether a finished unit the engine lists counts for the retreat's
	 * inputs, as the training counts one from its finish to its destruction
	 * (learned_retreat/01_state.sql), with less than no health as a crashing
	 * aircraft has. The enemy's destroyed ones are already out of the list;
	 * the team's own are out of `known` on destruction. The AI is not told of
	 * its allies' losses, so of theirs only health tells, and an ally's
	 * crashing aircraft is left out. */
	bool AliveForRetreat(int unitId, bool friendly) const
	{
		if (!friendly) {
			return true;
		}
		const SSkirmishAICallback* engine = Engine();
		if (engine->Unit_getTeam(Id(), unitId) == Team()) {
			return known.contains(unitId);
		}
		return engine->Unit_getHealth(Id(), unitId) > 0.f;
	}

	/* The army the matching places: the finished army units of the control
	 * task, scouts left out for eight-class models. */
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
			if (placing == Placing::KEPT && (last == sentTo.end() || last->second.cell != cell)) {
				WithdrawHeld(unit.id);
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

	/* The unit stays where it stands, and gets no order to replace one to another
	 * place that the governor still holds: that one would take it away. Orders to
	 * the cell it is to hold are left alone. An order that never went out sent the
	 * unit nowhere, so `sentTo` must not say that it is on its way there. */
	void WithdrawHeld(int unitId)
	{
		if (GovernorWithdrawOrders(Id(), unitId) == 0) {
			return;
		}
		sentTo.erase(unitId);
		Resolve(unitId, &GestureState::replaced);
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
			.Num("mean_ms", minute.decisions > 0 ? minute.sumMs / minute.decisions : 0.)
			.Num("max_ms", minute.maxMs)
			.Int("slow", minute.slow);
		minute = Minute();
		eventCounts = {};
	}

	CCircuitAI* circuit;
	bool ready = false;
	bool readsGround = false;  // the network reads the ground: height, water, passable
	bool subscribed = false;
	bool swept = false;
	bool logInputs = false;
	explore::Mode exploreMode = explore::Mode::OFF;
	std::uint32_t exploreSeed = 0;
	int allyTeam = -1;
	int gaiaTeam = -1;
	float width = 0.f, depth = 0.f;
	std::string mapName;
	Json::Value manifest;
	int placedClasses = CLASSES;
	std::vector<int> channelIndex;  // the channels the network reads, among every channel
	bool hasPings = false;
	bool pingsOn = false;
	learned_pings::Config pingConfig;
	learned_pings::BotLimiter botPingLimiter;
	GeneralNetwork network;
	PushMemory pushMemory;
	int consecutiveFailures = 0;  // of the network's answers
	std::unordered_map<int, Kind> kinds;
	std::vector<std::array<float, 2>> spots;
	std::vector<Start> starts;
	bool startsFromSpots = false;  // the enemy starts are the map's spots, not the enemy teams' script starts
	std::vector<StartLayout> startLayouts;
	int acrossTeam = -1;  // with the script's starts
	int acrossSpot = -1;  // with the map's spots
	Layout layout;
	StaticPlanes mapPlanes{};
	MomentClock moments;
	Arrivals arrivals;
	general::Ground ground;
	Coverage coverage;
	EnemyStarts enemyStarts;
	std::vector<int> teammates;  // the teams of the player's ally team, the player's too
	int metalId = -1, energyId = -1;
	SightMap sightMap;  // the engine's, at the last coverage sample
	struct LineHealth {
		int frame = 0;
		int percent = 100;
	};
	std::unordered_map<int, LineHealth> lineHealth;  // at each unit's last position line
	EnemySightings sight;        // its stretches of sight, the commanders, the destroyed, the counted and the places
	std::unordered_map<int, std::deque<control::Sample>> enemyTrail;
	bool neutralListed = false;    // the enemy's neutral units too (AlliancesAreMutual)
	int listedFrame = -1;          // the frame of `listedEnemies`
	std::vector<int> listedEnemies;
	std::unordered_set<int> mapFeatures;      // at the first look: the map's own
	float largestEnemyArmy = 0.f;
	PositionLog positions;
	std::vector<int> friends;                     // KnowFriends' units, alive
	std::unordered_map<int, Known> known;
	std::unordered_map<int, int> finishedAt;      // the team's units, when finished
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
	std::optional<retreat::WorkerRetreat> workers;
	std::unordered_map<int, retreat::UnitType> workerTypes;
	std::unordered_map<int, retreat::UnitHits> workerHits;
	retreat::WorkerMoves* workerMoves = nullptr;
	long workersRated = 0;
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
	int minuteIndex = 0;
	Minute minute;
	Minute totals;
};

}  // namespace

std::unique_ptr<ArmyController> MakeGeneralController(CCircuitAI* circuit)
{
	auto general = std::make_unique<GeneralController>(circuit);
	if (!general->CanCommand()) {
		return nullptr;
	}
	return general;
}

}  // namespace reason8
