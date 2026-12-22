/* Reason8 army answers; see ArmyAnswers.h. GPL-2.0-or-later. */

#include "ArmyAnswers.h"

#include "ArmyControl.h"
#include "GeneralController.h"

#include "Events.h"
#include "Sha256.h"

#include "ArmyModel.h"
#include "ArmyState.h"
#include "EnemyUnits.h"
#include "Governor.h"
#include "LiveEntities.h"
#include "Model.h"
#include "TeamNews.h"
#include "TeamPings.h"
#include "TeamSight.h"
#include "UnitClasses.h"

#include "CircuitAI.h"
#include "map/MapManager.h"
#include "module/MilitaryManager.h"
#include "setup/SetupManager.h"
#include "spring/SpringMap.h"
#include "task/UnitTask.h"
#include "terrain/TerrainData.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using circuit::CCircuitUnit;
using circuit::IUnitTask;

/* The army model and the reaction delays in the AI's folder, copied there by
 * `reason8 bot build --army-model`. */
const char* const ARMY_FILE = "reason8/army.r8army";
const char* const REACTIONS_FILE = "army_reactions.json";
/* Whether the bot pings its team about big fights when the AI option
 * team_pings is not given. */
constexpr bool PINGS_DEFAULT_ON = true;
/* Units taken for an answer go back to BARb's manager at the latest this long
 * after they were first taken, whether or not the threat is still open. */
constexpr int ANSWER_LONGEST = 150 * army::SECOND;
/* Besides every DECISION_STEP, a team decides when something happens, but never
 * sooner than this after its last moment (reason8.context.army.MOMENT_GAP). */
constexpr int MOMENT_GAP = army::SECOND;
/* A gesture's units make a moment when one goes idle (the first) or is lost this
 * long after it (GROUP_EVENTS_WITHIN). */
constexpr int GROUP_EVENTS_WITHIN = army::OPEN_LONGEST;
/* Most units a team can have, for the buffers of the unit lists. */
constexpr int MAX_UNITS = 32000;
/* The command ids the steps name (the engine's), and BAR's set-target. */
constexpr int STOP_COMMAND = 0;
constexpr int MOVE_COMMAND = 10;
constexpr int PATROL_COMMAND = 15;
constexpr int FIGHT_COMMAND = 16;
constexpr int ATTACK_COMMAND = 20;
constexpr int AREA_ATTACK_COMMAND = 21;
constexpr int GUARD_COMMAND = 25;
constexpr int SET_TARGET_COMMAND = 34923;
/* The time decisions take is logged every this many decisions of a team. */
constexpr int TIMES_LOGGED_EVERY = 50;
const char* const ANSWER_NAMES[army::ANSWERS] = {"send", "pull_back", "in_place", "other", "none"};

std::string Number(double value)
{
	char text[32];
	std::snprintf(text, sizeof(text), "%.4g", value);
	return text;
}

class ArmyAnswers;
int AskBoard(int allyTeam, int frame, float x, float z, int kind);

/* The task of the units of one answer: BARb's player-controlled type, so that
 * BARb's managers leave the units alone (no reevaluation, no retreat) until it
 * hands them back. */
class AnswerTask final : public IUnitTask {
public:
	AnswerTask(circuit::ITaskModule* manager, ArmyAnswers* answers, int threatId)
		: IUnitTask(manager, Priority::HIGH, Type::PLAYER, -1), answers(answers), threatId(threatId) {}

	void Start(CCircuitUnit*) override {}
	void Update() override {}
	void OnUnitIdle(CCircuitUnit* unit) override;
	void OnUnitDamaged(CCircuitUnit*, circuit::CEnemyInfo*) override {}
	void OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*) override;

	int ThreatId() const { return threatId; }

private:
	ArmyAnswers* answers;
	int threatId;
};

/* What the library knows of a unit type. */
struct DefFacts {
	std::string name;
	bool critter = false;  // Gaia's animals: no enemy's, and none of the samples' entities
	int type = -1;        // among the army model's unit types
	int unitClass = -1;   // among its classes
	float metal = 0.f;
	bool moves = false;
};

class ArmyAnswers final {
public:
	ArmyAnswers(CCircuitAI* circuit, ArmyWorld* world) : circuit(circuit), world(world), random(std::random_device()())
	{
		metalId = Engine()->getResourceByName(Id(), "Metal");
		allyTeam = Engine()->Game_getMyAllyTeam(Id());
		neutralListed = AlliancesAreMutual(Engine(), Id());
		if (!neutralListed) {
			Log("an alliance goes one way: the army's memory takes in no neutral enemy units");
		}
		coverage.Size(
			static_cast<float>(Engine()->Map_getWidth(Id()) * 8), static_cast<float>(Engine()->Map_getHeight(Id()) * 8));
		answering = StartModel();
		if (answering) {
			eachSecond = network->EachSecond();
			world->KeepSnapshots(eachSecond);
		}
		// Learned team pings in GeneralController replace the fight-rule sender.
		pinging = false;
		// the general reads the team's news, which the threats and the hurt make
		tracking = answering || pinging || general;
		if (tracking && !answering) {
			classes = army::Classes::From(ENGINE_CLASS_NAMES);  // without the model's: the engine's unit defs
		}
		if (tracking) {
			ListExplosions();
		}
	}

	/* The weapons of units' death and self-destruct explosions: unnamed, such an
	 * explosion is no enemy's hit (EnemyHit). */
	void ListExplosions()
	{
		const SSkirmishAICallback* engine = Engine();
		const int unitDefinitionCount = engine->getUnitDefs(Id(), nullptr, 0);
		std::vector<int> ids(static_cast<std::size_t>(std::max(unitDefinitionCount, 0)));
		engine->getUnitDefs(Id(), ids.data(), unitDefinitionCount);
		for (const int defId : ids) {
			for (const int weapon : {engine->UnitDef_getDeathExplosion(Id(), defId), engine->UnitDef_getSelfDExplosion(Id(), defId)}) {
				if (weapon >= 0) {
					explosions.insert(weapon);
				}
			}
		}
	}

	Harm HarmOf(int attacker, int weaponDefId) const
	{
		const SSkirmishAICallback* engine = Engine();
		Harm harm;
		harm.attackerNamed = attacker >= 0;
		harm.attackerAlly = harm.attackerNamed && engine->Unit_getAllyTeam(Id(), attacker) == engine->Game_getMyAllyTeam(Id());
		harm.weaponDefId = weaponDefId;
		harm.explosion = explosions.contains(weaponDefId);
		return harm;
	}

	/* Reads the army model; whether it answers threats. */
	bool StartModel()
	{
		const SSkirmishAICallback* engine = Engine();
		// read before the returns below: the memory logs its forgets in every mode it keeps
		const char* logged = engine->SkirmishAI_OptionValues_getValueByKey(Id(), LOG_INPUTS_OPTION);
		logInputs = logged != nullptr && std::strcmp(logged, "on") == 0;
		const char* option = engine->SkirmishAI_OptionValues_getValueByKey(Id(), ARMY_CONTROL_OPTION);
		ArmyControlMode mode;
		if (!ParseArmyControl(option, mode)) {
			Log(std::string("unknown value of the AI option army_control: ") + option + "; BARb's military manager keeps the army");
			Event(events::Kind::notice)
				.Str("code", "army_control_unknown")
				.Str("text", std::string("unknown value of the AI option army_control: ") + option);
		}
		const std::string path = Folder() + "/" + ARMY_FILE;
		if (mode == ArmyControlMode::PLAYER || mode == ArmyControlMode::GENERAL) {
			const std::string value = mode == ArmyControlMode::PLAYER ? "player" : "general";
			general = mode == ArmyControlMode::GENERAL;
			Log("off (the AI option army_control=" + value + "): the bot's own controller has the army");
			Event(events::Kind::notice).Str("code", "army_off").Str("text", "off (the AI option army_control=" + value + ")");
			return false;
		}
		if (mode != ArmyControlMode::THREATS) {
			Log("off (the AI option army_control): BARb's military manager keeps the army");
			Event(events::Kind::notice).Str("code", "army_off").Str("text", "off (the AI option army_control)");
			return false;
		}
		if (!std::ifstream(path).is_open()) {
			Log(std::string("no army model in ") + ARMY_FILE + ": BARb's military manager keeps the army");
			Event(events::Kind::notice).Str("code", "army_missing").Str("text", std::string("no army model in ") + ARMY_FILE);
			return false;
		}
		std::string error;
		bool loaded = false;
		const auto start = std::chrono::steady_clock::now();
		network = ArmyNetwork::Shared(path, error, loaded);
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		if (!network) {
			Log(std::string("cannot read ") + ARMY_FILE + ": " + error + "; BARb's military manager keeps the army");
			Event(events::Kind::notice).Str("code", "army_unreadable").Str("text", std::string("cannot read ") + ARMY_FILE + ": " + error);
			return false;
		}
		classes = army::Classes::From(network->Classes());
		const double skill = world->Skill();
		const char* delays = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "reaction_delays");
		if (delays != nullptr && std::strcmp(delays, "off") == 0) {
			Log("no reaction delays (the AI option reaction_delays): the first answer to a threat waits for nothing");
			Event(events::Kind::notice).Str("code", "no_reaction_delays").Str("text", "the AI option reaction_delays");
		} else {
			std::ifstream reactionsFile(Folder() + "/" + REACTIONS_FILE);
			const bool hasReactions = reactionsFile.is_open();
			std::string reactionsText((std::istreambuf_iterator<char>(reactionsFile)), std::istreambuf_iterator<char>());
			std::string reactionsError;
			if (!hasReactions || !reactions.Read(reactionsText, skill, reactionsError)) {
				Log(std::string("no reaction delays (") + (hasReactions ? reactionsError : std::string(REACTIONS_FILE) + " missing")
					+ "): the first answer to a threat waits for nothing");
				Event(events::Kind::notice)
					.Str("code", "no_reaction_delays")
					.Str("text", hasReactions ? reactionsError : std::string(REACTIONS_FILE) + " missing");
			}
		}
		SetCommandObserver(Id(), [this](int frame, int topic, const void* data, bool) { CommandSent(frame, topic, data); });
		Log("model " + network->Name() + " (the army model) from " + ARMY_FILE + ": " + std::to_string(network->Weights())
			+ " weights, " + (loaded ? "read in " + Number(seconds) + " s, " + Number(network->Bytes() / 1e6) + " MB"
			                         : "shared with an AI of this process")
			+ "; reaction delays of the band " + (reactions.Band().empty() ? "none" : reactions.Band()));
		events::Event model = Event(events::Kind::model);
		model.Str("role", "army").Str("name", network->Name()).Str("file", ARMY_FILE);
		model.Int("state_format", network->StateFormat());
		if (model.On()) {
			const FileHash hash = HashOf(path);
			model.Str("sha256", hash.sha256).Int("bytes", hash.bytes);
		}
		if (loaded) {
			model.Num("read_seconds", seconds);
		} else {
			model.Null("read_seconds");
		}
		model.Num("megabytes", network->Bytes() / 1e6)
			.Int("weights", network->Weights())
			.Str("reaction_band", reactions.Band());
		return true;
	}

	/* Whether the bot pings its team about big fights: the AI option team_pings,
	 * and markers the enemy would not see. */
	bool StartPings()
	{
		const SSkirmishAICallback* engine = Engine();
		const char* option = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "team_pings");
		const bool wanted = option == nullptr || *option == '\0' ? PINGS_DEFAULT_ON : std::strcmp(option, "off") != 0;
		if (!wanted) {
			return ReportPingState(false, "off (the AI option team_pings)");
		}
		const char* script = engine->Game_getSetupScript(Id());
		allyTeam = engine->Game_getMyAllyTeam(Id());
		const PingHost::Seen seen = PingHost::Of(script == nullptr ? "" : script, circuit->GetTeamId(), allyTeam,
			[engine, this](int team) {
				// the engine reads its teams without a bounds check
				return team >= 0 && team < engine->Game_getTeams(Id()) ? engine->Game_getTeamAllyTeam(Id(), team) : -1;
			});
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

	/* Whether it follows the threats to the team, and whether the army model
	 * answers them. */
	bool Tracking() const { return tracking; }

	/* The enemies the team remembers at `stateFrame` (the frame before `frame`), as the
	 * army table's views have them, for the general: those that left sight or radar
	 * since the last update are remembered from the frame before. */
	std::vector<EnemyMemory::Remembered> Remembered(int frame, int stateFrame, std::span<const int> friendly)
	{
		ApplyLeft(frame);
		for (const int unitId : friendly) {
			memory.Forget(unitId);
		}
		return memory.At(stateFrame);
	}

	void Forget(int unitId) { memory.Forget(unitId); }
	bool Answering() const { return answering; }
	bool Ready() const { return circuit->IsInitialized(); }
	ArmyWorld* World() const { return world; }

	void Update(int frame)
	{
		if (!tracking) {
			return;
		}
		for (IUnitTask* task : released) {
			task->Release();
		}
		released.clear();
		if (!baseKnown) {
			FindBase(frame);
		}
		orders.FlushBefore(frame);
		ownStructuresFrame = -1;
		ApplyLeft(frame);
		const int stateFrame = frame - 1;
		if (stateFrame >= 0 && stateFrame % SNAPSHOT_FRAMES == 0) {
			Snapshot(stateFrame, true);
		} else if (eachSecond && stateFrame >= 0 && stateFrame % POSITION_FRAMES == 0) {
			Snapshot(stateFrame, false);
		}
		std::vector<int> threatIds;
		for (const Threat& threat : threats.All()) {
			threatIds.push_back(threat.id);
		}
		std::set<int> openNow;
		bool opened = false;
		for (int threatId : threatIds) {
			Threat* threat = threats.Find(threatId);
			auto found = states.find(threatId);
			if (threat == nullptr || found == states.end()) {
				continue;
			}
			ThreatState& state = found->second;
			if (state.taken >= 0 && frame - state.taken > ANSWER_LONGEST) {
				HandBack(*threat, state, "after " + std::to_string(ANSWER_LONGEST / army::SECOND) + " s");
			}
			if (!threat->OpenAt(frame)) {
				if (state.task != nullptr && !HandOver(*threat, state, frame)) {
					HandBack(*threat, state, "the threat closed");
				}
				continue;
			}
			openNow.insert(threatId);
			opened = opened || !wasOpen.contains(threatId);
		}
		// the gestures that waited for the reaction delay
		for (auto planned = pending.begin(); planned != pending.end();) {
			if (frame < planned->at) {
				++planned;
				continue;
			}
			// the joined threat is still there if any of its members is open
			for (int member : planned->members) {
				if (openNow.contains(member)) {
					planned->threatId = openNow.contains(planned->threatId) ? planned->threatId : member;
					Give(*planned, frame);
					break;
				}
			}
			planned = pending.erase(planned);
		}
		// a moment while any threat is open: when something happened (a threat opening,
		// an event that tells more, an answering group's own), no sooner than MOMENT_GAP
		// after the last, and DECISION_STEP after it otherwise
		if (opened) {
			Happened(frame);
		}
		if (answering && !openNow.empty()) {
			const bool happened = happenedAt >= 0 && happenedAt > lastMoment;
			const bool due = lastMoment < 0 || frame - lastMoment >= army::DECISION_STEP;
			if (due || (happened && frame - lastMoment >= MOMENT_GAP)) {
				if (!due) {
					++totals.momentsByEvent;
				}
				// seconds since the last moment, at most a minute (SINCE_LAST_MOMENT_CAP)
				const float since = lastMoment < 0 ? 60.f : std::min(60.f, static_cast<float>(frame - lastMoment) / army::SECOND);
				lastMoment = frame;
				happenedAt = -1;
				Moment(frame, openNow, since);
			}
		}
		wasOpen = openNow;
		if (pinging && frame % army::SECOND == 0) {
			JudgeFights(frame);
		}
		for (int threatId : threats.Prune(frame)) {
			auto found = states.find(threatId);
			if (found == states.end()) {
				continue;
			}
			ThreatState& state = found->second;
			if (state.task != nullptr) {
				Threat gone;
				gone.id = threatId;
				gone.kind = state.kind;
				HandBack(gone, state, "the threat is over");
			}
			if (answering) {
				Event(events::Kind::threat_over, frame)
					.Int("threat", threatId)
					.Str("threat_kind", army::KIND_NAMES[state.kind])
					.Int("decisions", state.decisions)
					.Int("answers", state.answers);
			}
			states.erase(found);
		}
	}

	void UnitDamaged(const SUnitDamagedEvent* event)
	{
		if (!tracking) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		if (!EnemyHit(HarmOf(event->attacker, event->weaponDefId))) {
			return;
		}
		const int attackerTeam = event->attacker >= 0 ? engine->Unit_getTeam(Id(), event->attacker) : -1;
		const int frame = engine->Game_getCurrentFrame(Id());
		hurt.TeamDamaged(frame);
		if (hurt.FirstHit(event->unit, attackerTeam)) {
			AddHurt(event->unit, frame, HurtEvent::HIT, -1);
		}
	}

	void UnitDestroyed(const SUnitDestroyedEvent* event)
	{
		if (!tracking) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const int frame = engine->Game_getCurrentFrame(Id());
		if (LostToTheEnemy(HarmOf(event->attacker, event->weaponDefID), hurt.HurtWithin(event->unit, frame))) {
			AddHurt(event->unit, frame, HurtEvent::LOST, event->unit);
			const int defId = engine->Unit_getDef(Id(), event->unit);
			if (pinging && defId >= 0 && !engine->Unit_isBeingBuilt(Id(), event->unit)) {
				const DefFacts& facts = FactsOf(defId);
				float position[3];
				engine->Unit_getPos(Id(), event->unit, position);
				ledger.OwnLost(frame, position[0], position[2], facts.metal, !facts.moves);
			}
		}
		hurt.Forget(event->unit);
		orders.Forget(event->unit);
	}

	void EnemySeen(int enemyId, bool inSight)
	{
		if (!tracking) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const int frame = engine->Game_getCurrentFrame(Id());
		float position[3];
		engine->Unit_getPos(Id(), enemyId, position);
		const int defId = engine->Unit_getDef(Id(), enemyId);
		const DefFacts* facts = defId >= 0 ? &FactsOf(defId) : nullptr;
		if ((facts != nullptr && facts->critter) || IsGaiaInSight(engine, Id(), enemyId)) {
			memory.Forget(enemyId);  // also a blip the team now sees is Gaia's
			return;
		}
		if (memory.Dying(enemyId, frame)) {
			return;  // a destroyed unit the engine has not deleted yet
		}
		// health does not tell sight: a crashing aircraft in sight has less than none
		const bool sighted = InSight(engine, Id(), enemyId);
		memory.Seen(enemyId, frame, position[0], position[2], defId, facts == nullptr || facts->moves);
		if (sighted && defId >= 0) {
			memory.SeenUnderWater(enemyId, IsUnderWater(engine, Id(), defId, position[1]));
		}
		// a sighting: enemy army entering sight or radar near the team's structures,
		// when the team knows what it is
		// on radar only the team does not know it is army (reason8.context.army.SIGHTED_SENSES)
		if (inSight && facts != nullptr && army::SightingClass(classes, facts->unitClass)
			&& NearestStructure(position[0], position[2], -1) <= army::NEAR_BASE) {
			AddEvent(army::SIGHTED, frame, position[0], position[2]);
		}
	}

	void EnemyLeft() { enemyLeft = true; }

	/* An enemy that became the team's or an ally's, taken or given, is no
	 * enemy to remember: the engine lists it among the friendly units, and
	 * does not tell the AI of its allies' gains. */
	void ForgetFriendly()
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(MAX_UNITS);
		const int friendly = std::clamp(engine->getFriendlyUnits(Id(), ids.data(), MAX_UNITS), 0, MAX_UNITS);
		for (int index = 0; index < friendly; ++index) {
			memory.Forget(ids[index]);
		}
	}

	/* Enemies left sight or radar: the memory has them from the frame before `frame`,
	 * when the army model or the general reads it. */
	void ApplyLeft(int frame)
	{
		if (!enemyLeft || !(answering || general)) {
			return;
		}
		enemyLeft = false;
		std::unordered_set<int> present;
		for (int id : EnemyIds()) {
			present.insert(id);
		}
		memory.Present(present, frame - 1);
	}

	void EnemyDestroyed(int enemyId)
	{
		if (!tracking) {
			return;
		}
		const int frame = Engine()->Game_getCurrentFrame(Id());
		if (pinging) {
			EnemyLost(enemyId, frame);
		}
		// the engine tells the team of an enemy destroyed in its sight or on its
		// radar only: it knows that one is gone (after the pings read where it was)
		memory.Destroyed(enemyId, frame);
	}

	void UnitCreated(int unitId)
	{
		if (tracking) {
			hurt.Forget(unitId);
			orders.Forget(unitId);
		}
	}

	/* A unit of an answer is gone (destroyed or captured): from its task. */
	void UnitGone(int unitId, int threatId)
	{
		const auto found = states.find(threatId);
		if (found != states.end() && found->second.units.erase(unitId) > 0) {
			++totals.gone;
		}
		const auto owner = unitThreat.find(unitId);
		if (owner != unitThreat.end() && owner->second == threatId) {
			unitThreat.erase(owner);
		}
	}

	/* Hands every unit back and logs the totals. */
	void Release()
	{
		if (pinging) {
			PingTotals();
			pinging = false;
		}
		if (!answering) {
			tracking = false;
			return;
		}
		for (auto& [threatId, state] : states) {
			if (state.task != nullptr) {
				totals.heldAtEnd += static_cast<long>(state.units.size());
				Threat gone;
				gone.id = threatId;
				gone.kind = state.kind;
				HandBack(gone, state, "the game ended");
			}
		}
		for (IUnitTask* task : released) {
			task->Release();
		}
		released.clear();
		std::string kinds;
		for (int kind = 0; kind < army::THREAT_KINDS; ++kind) {
			kinds += std::string(kind == 0 ? "" : " ") + army::KIND_NAMES[kind] + "=" + std::to_string(totals.threats[kind]);
		}
		std::string answered;
		for (int answer = 0; answer < army::ANSWERS; ++answer) {
			answered += std::string(answer == 0 ? "" : " ") + ANSWER_NAMES[answer] + "=" + std::to_string(totals.decided[answer]);
		}
		Log("totals: threats " + kinds + "; moments " + std::to_string(totals.moments) + " (" + std::to_string(totals.momentsByEvent)
			+ " sooner for an event; " + std::to_string(totals.groupEvents) + " answering groups' events); gestures " + answered
			+ "; units from another answer " + std::to_string(totals.passed) + ", handed over " + std::to_string(totals.handedOver)
			+ "; units taken " + std::to_string(totals.taken)
			+ ", handed back " + std::to_string(totals.handedBack) + ", gone " + std::to_string(totals.gone)
			+ ", taken back by BARb " + std::to_string(totals.takenByBarb) + ", held at the end "
			+ std::to_string(totals.heldAtEnd) + "; decisions took " + Number(MeanMilliseconds()) + " ms on average, "
			+ Number(slowest) + " ms at most; " + std::to_string(orders.Steps()) + " army steps");
		{
			events::Event event = Event(events::Kind::army_totals);
			event.Object("threats");
			for (int kind = 0; kind < army::THREAT_KINDS; ++kind) {
				event.Int(army::KIND_NAMES[kind], totals.threats[kind]);
			}
			event.End()
				.Int("moments", totals.moments)
				.Int("moments_by_event", totals.momentsByEvent)
				.Int("group_events", totals.groupEvents)
				.Object("gestures");
			for (int answer = 0; answer < army::ANSWERS; ++answer) {
				event.Int(ANSWER_NAMES[answer], totals.decided[answer]);
			}
			event.End()
				.Int("passed", totals.passed)
				.Int("handed_over", totals.handedOver)
				.Int("taken", totals.taken)
				.Int("handed_back", totals.handedBack)
				.Int("gone", totals.gone)
				.Int("taken_by_barb", totals.takenByBarb)
				.Int("held_at_end", totals.heldAtEnd)
				.Num("mean_ms", MeanMilliseconds())
				.Num("max_ms", slowest)
				.Int("steps", orders.Steps());
		}
		tracking = false;
		answering = false;
	}

private:
	/* A gesture decided and waiting for the reaction delay, or given now. */
	struct Planned {
		int answer = army::NONE;
		std::vector<int> units;
		float x = 0.f;
		float z = 0.f;
		int command = army::MOVE;
		int at = 0;  // the frame it is given
		int decided = 0;
		int threatId = -1;         // the joined threat's member with the latest event: its task holds the units
		std::vector<int> members;  // every threat joined into the one answered
	};

	/* An open threat of a moment, joined with those near it. */
	struct Joined {
		std::vector<const Threat*> members;
		float x = 0.f;  // the latest event of any of them
		float z = 0.f;
		int latest = -1;  // its frame
		int lead = -1;    // the member it is of
	};

	struct ThreatState {
		int kind = -1;
		int reactionAt = 0;  // its first answer is given no sooner
		bool answeredOnce = false;
		AnswerTask* task = nullptr;
		std::set<int> units;  // in the task
		int taken = -1;       // when units were first taken
		int decisions = 0;
		int answers = 0;
		long news = -1;  // the news it opened with, -1 when nobody subscribes
	};

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }
	int Id() const { return circuit->GetSkirmishAIId(); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 army: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	/* With log_inputs=on, a structure the memory forgot, with what the rule read
	 * (events::ForgottenStructure), so a forget can be traced to its cause. */
	void LogForgotten(const EnemyMemory::Remembered& gone, float half, const SightMap* sonar)
	{
		const SSkirmishAICallback* engine = Engine();
		const char* name = gone.defId < 0 ? nullptr : engine->UnitDef_getName(Id(), gone.defId);
		events::Event line = Event(events::Kind::structure_forgotten);
		events::WriteStructureForgotten(line, {
			.moment = coverage.SampleFrame(),
			.unit = gone.unitId,
			.unitDef = name == nullptr ? "" : name,
			.x = gone.x,
			.z = gone.z,
			.until = gone.until,
			.half = half,
			.underWater = gone.underWater,
			.ground = engine->Map_getElevationAt(Id(), gone.x, gone.z),
			.sonar = sonar != nullptr && sonar->AllInSight(gone.x, gone.z, half),
			.cell = sightMap.Cell(),
			.cells = sightMap.CellsUnder(gone.x, gone.z, half),
		});
	}

	/* A line of the events at `frame`, the current one when -1. */
	events::Event Event(events::Kind kind, int frame = -1) const
	{
		return events::Event(Id(), circuit->GetTeamId(), frame < 0 ? Engine()->Game_getCurrentFrame(Id()) : frame, kind);
	}

	std::string Folder() const
	{
		const char* folderValue = Engine()->SkirmishAI_Info_getValueByKey(Id(), SKIRMISH_AI_PROPERTY_DATA_DIR);
		return folderValue == nullptr ? "." : folderValue;
	}

	const DefFacts& FactsOf(int defId)
	{
		auto found = defFacts.find(defId);
		if (found != defFacts.end()) {
			return found->second;
		}
		const SSkirmishAICallback* engine = Engine();
		DefFacts facts;
		const char* name = engine->UnitDef_getName(Id(), defId);
		facts.name = name == nullptr ? "" : name;
		facts.type = network ? network->TypeIndex(facts.name) : -1;
		facts.unitClass = network ? network->ClassOf(facts.type) : static_cast<int>(EngineUnitClass(Engine(), Id(), defId));
		facts.metal = metalId < 0 ? 0.f : engine->UnitDef_getCost(Id(), defId, metalId);
		facts.moves = engine->UnitDef_getSpeed(Id(), defId) > 0.f;
		facts.critter = facts.name.starts_with("critter_");
		return defFacts.emplace(defId, facts).first->second;
	}

	std::vector<int> EnemyIds() const
	{
		// getEnemyUnits lists the enemy in sight only; the samples have radar blips too
		return EnemyUnitsInRadarAndLos(Engine(), Id(), MAX_UNITS, neutralListed);
	}

	std::vector<int> TeamIds() const
	{
		std::vector<int> ids(MAX_UNITS);
		const int count = std::min(Engine()->getTeamUnits(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		ids.resize(std::max(count, 0));
		return ids;
	}

	/* How far the nearest finished structure of the team that stands is from
	 * (x, z), leaving out `except`; infinite for none. */
	float NearestStructure(float x, float z, int except)
	{
		const int frame = Engine()->Game_getCurrentFrame(Id());
		if (ownStructuresFrame != frame) {
			ownStructuresFrame = frame;
			ownStructures.clear();
			const SSkirmishAICallback* engine = Engine();
			for (int id : TeamIds()) {
				const int defId = engine->Unit_getDef(Id(), id);
				if (defId < 0 || FactsOf(defId).moves || engine->Unit_isBeingBuilt(Id(), id)) {
					continue;
				}
				float position[3];
				engine->Unit_getPos(Id(), id, position);
				ownStructures.push_back({id, position[0], position[2]});
			}
		}
		float best = std::numeric_limits<float>::infinity();
		for (const Structure& structure : ownStructures) {
			if (structure.id == except) {
				continue;
			}
			best = std::min(best, std::hypot(structure.x - x, structure.z - z));
		}
		return best;
	}

	/* The team's start, the samples' base: where its commander is when the game
	 * begins (BARb's start position is not set when the start script places the
	 * teams). */
	void FindBase(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		for (int id : TeamIds()) {
			const int defId = engine->Unit_getDef(Id(), id);
			if (defId >= 0 && FactsOf(defId).unitClass == classes.commander) {
				float position[3];
				engine->Unit_getPos(Id(), id, position);
				baseX = position[0];
				baseZ = position[2];
				baseKnown = true;
				if (answering) {
					Event(events::Kind::army_base, frame).Num("x", baseX).Num("z", baseZ);
				}
				return;
			}
		}
	}

	/* A unit of the team hurt: kept for the inputs, and an event of a threat. */
	void AddHurt(int unitId, int frame, HurtEvent::How how, int except)
	{
		const SSkirmishAICallback* engine = Engine();
		const int defId = engine->Unit_getDef(Id(), unitId);
		if (defId < 0) {
			return;
		}
		const DefFacts& facts = FactsOf(defId);
		float position[3];
		engine->Unit_getPos(Id(), unitId, position);
		HurtEvent event;
		event.frame = frame;
		event.unitId = unitId;
		event.x = position[0];
		event.z = position[2];
		event.unitClass = facts.unitClass;
		event.moves = facts.moves;
		event.how = how;
		hurt.Add(event);
		if (auto* board = news::Subscribers(allyTeam)) {
			news::Hurt told;
			told.team = circuit->GetTeamId();
			told.frame = frame;
			told.x = event.x;
			told.z = event.z;
			told.how = how == HurtEvent::LOST ? news::Hurt::LOST : how == HurtEvent::DAMAGED ? news::Hurt::DAMAGED : news::Hurt::HIT;
			told.defId = defId;
			board->Post(told);
		}
		const int kind = army::HurtKind(classes, facts.unitClass, NearestStructure(event.x, event.z, except));
		if (kind >= 0) {
			AddEvent(kind, frame, event.x, event.z, how == HurtEvent::LOST);
		}
		if (how == HurtEvent::LOST) {
			GroupEvent(unitId, frame, false);  // an answering group lost a unit
		}
	}

	/* An event of a threat; `tellsMore` when it is more than the threat going on (a
	 * unit or structure lost), so that the team decides again
	 * (reason8.context.army.threat_triggers). A sighting always tells more. */
	void AddEvent(int kind, int frame, float x, float z, bool tellsMore = false)
	{
		const auto [threat, began] = threats.Add(kind, frame, x, z);
		if (pinging) {
			ledger.Event(threat->id, kind, frame, x, z);
		}
		if (began || tellsMore || kind == army::SIGHTED) {
			if (frame <= threat->First() + army::OPEN_LONGEST) {
				Happened(frame);
			}
		}
		if (!began) {
			if (threat->StartsAt(frame)) {
				TellEarlierStart(*threat);
			}
			return;
		}
		ThreatState& state = states[threat->id];
		if (auto* board = news::Subscribers(allyTeam)) {
			news::Threat told;
			told.team = circuit->GetTeamId();
			told.frame = threat->First();
			told.x = x;
			told.z = z;
			state.news = board->Next();
			board->Post(told);
		}
		state.kind = kind;
		std::uniform_real_distribution<double> uniform(0.0, 1.0);
		state.reactionAt = threat->First() + reactions.Draw(kind, uniform(random));
		++totals.threats[kind];
		if (!answering) {
			return;  // the army's log is the army model's
		}
		Event(events::Kind::threat_begins)
			.Int("threat", threat->id)
			.Str("threat_kind", army::KIND_NAMES[kind])
			.Int("first_frame", frame)
			.Num("x", x)
			.Num("z", z)
			.Num("reaction_s", (state.reactionAt - threat->First()) / static_cast<double>(army::SECOND));
	}

	/* Tells the team that an event learned late is the threat's first now, so
	 * that its teammates' generals and its own date it as the training does. */
	void TellEarlierStart(const Threat& threat)
	{
		const auto state = states.find(threat.id);
		auto* board = news::Subscribers(allyTeam);
		if (board == nullptr || state == states.end() || state->second.news < 0) {
			return;
		}
		news::Threat told;
		told.team = circuit->GetTeamId();
		told.frame = threat.First();
		told.x = threat.xs.front();
		told.z = threat.zs.front();
		told.opened = state->second.news;
		board->Post(told);
	}

	/* The snapshot at the end of `frame`, as the state export takes it: health
	 * drops of the team's units, where the enemy is, and massing enemy army.
	 * Without `whole`, the export's position line of state format 8 instead:
	 * only where the enemy is. */
	void Snapshot(int frame, bool whole)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<std::pair<int, int>> health;
		std::vector<Valued> ownArmy, enemyArmy;  // for the pings: the army in sight, with its value
		// health drops are found between snapshots only
		const std::vector<int> own = whole ? TeamIds() : std::vector<int>();
		for (int id : own) {
			const int defId = engine->Unit_getDef(Id(), id);
			if (defId < 0 || !FactsOf(defId).moves || engine->Unit_isBeingBuilt(Id(), id)) {
				continue;
			}
			if (pinging && classes.IsArmy(FactsOf(defId).unitClass)) {
				float position[3];
				engine->Unit_getPos(Id(), id, position);
				ownArmy.push_back({position[0], position[2], FactsOf(defId).metal});
			}
			const float maxHealth = engine->Unit_getMaxHealth(Id(), id);
			const float now = engine->Unit_getHealth(Id(), id);
			health.emplace_back(id, maxHealth > 0.f ? static_cast<int>(std::floor(100.f * now / maxHealth)) : 0);
		}
		if (whole) {
			for (const auto& [unitId, dropFrame] : hurt.Snapshot(frame, health)) {
				AddHurt(unitId, dropFrame, HurtEvent::DAMAGED, -1);
			}
		}

		std::unordered_set<int> present;
		std::vector<std::pair<float, float>> armed;
		std::vector<float> armedMetal;
		for (int id : EnemyIds()) {
			present.insert(id);
			float position[3];
			engine->Unit_getPos(Id(), id, position);
			const bool inSight = InSight(engine, Id(), id);
			const int defId = engine->Unit_getDef(Id(), id);
			const DefFacts* facts = defId >= 0 ? &FactsOf(defId) : nullptr;
			if ((facts != nullptr && facts->critter) || IsGaiaInSight(engine, Id(), id)) {
				memory.Forget(id);  // Gaia's: a blip the team now sees as a ruin is no enemy
				continue;
			}
			if (memory.Dying(id, frame)) {
				continue;  // a destroyed unit the engine still lists: no enemy any more
			}
			memory.Seen(id, frame, position[0], position[2], defId, facts == nullptr || facts->moves);
			if (inSight && defId >= 0) {
				memory.SeenUnderWater(id, IsUnderWater(engine, Id(), defId, position[1]));
			}
			radarPlaces[id] = {position[0], position[2]};
			if (inSight && facts != nullptr && classes.IsArmy(facts->unitClass) && facts->unitClass != classes.scout) {
				armed.emplace_back(position[0], position[2]);
				armedMetal.push_back(facts->metal);
			}
			if (pinging && inSight && facts != nullptr && classes.IsArmy(facts->unitClass)) {
				enemyArmy.push_back({position[0], position[2], facts->metal});
			}
		}
		memory.Present(present, frame);
		ForgetFriendly();
		if (!answering) {
			memory.At(frame);  // forgets the mobile units gone for long, as the model's moments do
		}
		std::erase_if(radarPlaces, [&present](const auto& place) { return !present.contains(place.first); });
		if (!whole) {
			return;
		}
		if (eachSecond || general) {
			// a structure gone from a place the team sees again is forgotten (the
			// general's remembered buildings, as the army model of state format 8 has
			// them) at the export's coverage sample, as the tables forget one destroyed
			// out of sight: at the first sample after its death with its square in
			// sight, and here with the ground it stood on in sight too, and in sonar
			// for one under water, which the engine shows only there
			static_assert(SNAPSHOT_FRAMES == general::COVERAGE_FRAMES, "a whole snapshot is a coverage sample");
			ReadSightMap(engine, Id(), sightMap);
			const bool sonarUnderWater = engine->Mod_getRequireSonarUnderWater(Id());
			if (sonarUnderWater) {
				ReadSonarMap(engine, Id(), sonarMap);
			}
			coverage.Sample(frame, SquaresInSight(sightMap, coverage));
			const auto halfOf = [this, engine](int defId) {
				return defId < 0 ? 0.f : FootprintHalf(engine->UnitDef_getXSize(Id(), defId), engine->UnitDef_getZSize(Id(), defId));
			};
			const SightMap* sonar = sonarUnderWater ? &sonarMap : nullptr;
			std::vector<EnemyMemory::Remembered> forgotten;
			ForgetGoneInSight(
				memory,
				coverage,
				[this, &halfOf, sonar](float x, float z, int defId, bool underWater) {
					return GroundSeen(sightMap, sonar, x, z, halfOf(defId), underWater);
				},
				logInputs ? &forgotten : nullptr);
			for (const EnemyMemory::Remembered& gone : forgotten) {
				LogForgotten(gone, halfOf(gone.defId), sonar);
			}
		}
		if (frame % army::MASSING_STEP == 0 && !armed.empty()) {
			double value = 0.0, sumX = 0.0, sumZ = 0.0;
			for (std::size_t index = 0; index < armed.size(); ++index) {
				if (NearestStructure(armed[index].first, armed[index].second, -1) <= army::MASSING_RADIUS) {
					value += armedMetal[index];
					sumX += armedMetal[index] * armed[index].first;
					sumZ += armedMetal[index] * armed[index].second;
				}
			}
			if (value >= army::MASSING_METAL) {
				AddEvent(army::MASSING, frame, static_cast<float>(sumX / value), static_cast<float>(sumZ / value));
			}
		}
		if (pinging) {
			PingSnapshot(frame, ownArmy, enemyArmy);
		}
	}

	/* A unit seen at a snapshot, with its value. */
	struct Valued {
		float x, z, metal;
	};

	/* The army near each fight not yet over at the snapshot `frame`, and the
	 * "Need help" it may make. */
	void PingSnapshot(int frame, const std::vector<Valued>& ownArmy, const std::vector<Valued>& enemyArmy)
	{
		for (Fight& fight : ledger.All()) {
			if (frame < fight.First() || fight.tally.over) {
				continue;
			}
			const int known = std::max(fight.KnownAt(frame), 1);
			const float x = fight.xs[known - 1];
			const float z = fight.zs[known - 1];
			float enemy = 0.f, own = 0.f;
			for (const Valued& unit : enemyArmy) {
				enemy += std::hypot(unit.x - x, unit.z - z) <= army::THREAT_REACH ? unit.metal : 0.f;
			}
			for (const Valued& unit : ownArmy) {
				own += std::hypot(unit.x - x, unit.z - z) <= army::AROUND_THREAT ? unit.metal : 0.f;
			}
			FightLedger::Seen(fight, enemy, own);
			fight.tally.big = fight.tally.big || fight.tally.Involved() >= pings::BIG_VALUE;
			if (!fight.tally.helped && PingRule::NeedsHelp(fight, frame)) {
				Ping(pings::NEED_HELP, fight, frame);
			}
		}
	}

	/* The fights over at `frame`: how they ended, and the ping that may make. */
	void JudgeFights(int frame)
	{
		for (Fight& fight : ledger.All()) {
			FightTally& tally = fight.tally;
			if (tally.over || !PingRule::Over(fight, frame)) {
				continue;
			}
			tally.over = true;
			tally.big = tally.big || tally.Involved() >= pings::BIG_VALUE;
			++pingTotals.fights;
			pingTotals.big += tally.big ? 1 : 0;
			{
				events::Event event = Event(events::Kind::fight_over, frame);
				FightFields(event, fight)
					.Num("seconds", static_cast<double>(fight.Last() - fight.First()) / army::SECOND)
					.Bool("big", tally.big);
				TallyFields(event, tally);
			}
			if (!tally.helped && tally.helpHeldBack != pings::ALLOWED) {
				++pingTotals.heldBack[pings::NEED_HELP];
				events::Event event = Event(events::Kind::ping_held_back, frame);
				event.Str("ping", pings::NAMES[pings::NEED_HELP]).Str("limit", pings::LIMIT_NAMES[tally.helpHeldBack]);
				FightFields(event, fight);
				TallyFields(event, tally);
			}
			const int outcome = PingRule::Outcome(tally);
			if (outcome >= 0) {
				Ping(outcome, fight, frame);
			}
		}
		ledger.Prune(frame);
	}

	/* A ping of `kind` about `fight`, at its latest event, unless a limit holds
	 * it back. */
	void Ping(int kind, Fight& fight, int frame)
	{
		FightTally& tally = fight.tally;
		const int known = std::max(fight.KnownAt(frame), 1);
		news::Point point{.team = circuit->GetTeamId(), .frame = frame,
			.x = fight.xs[known - 1], .z = fight.zs[known - 1], .label = pings::LABELS[kind]};
		if (!point.ClampToMap(Engine()->Map_getWidth(Id()), Engine()->Map_getHeight(Id()))) {
			return;
		}
		const float x = point.x;
		const float z = point.z;
		int limit = pings::ALLOWED;
		if (frame < pings::FIRST_PING) {
			limit = pings::TOO_EARLY;
		} else if (lastPing >= 0 && frame - lastPing < pings::BOT_GAP && !(kind != pings::NEED_HELP && tally.helped)) {
			limit = pings::BOT_LIMIT;  // but how a fight ended is said even soon after asking for help with it
		} else {
			limit = AskBoard(allyTeam, frame, x, z, kind);
		}
		if (limit != pings::ALLOWED) {
			if (kind == pings::NEED_HELP) {
				// tried again at the next snapshot; counted when the fight is over
				tally.helpHeldBack = tally.helpHeldBack == pings::ALLOWED ? limit : tally.helpHeldBack;
				return;
			}
			++pingTotals.heldBack[kind];
			events::Event event = Event(events::Kind::ping_held_back, frame);
			event.Str("ping", pings::NAMES[kind]).Str("limit", pings::LIMIT_NAMES[limit]).Num("x", x).Num("z", z);
			FightFields(event, fight);
			TallyFields(event, tally);
			return;
		}
		lastPing = frame;
		if (kind == pings::NEED_HELP) {
			tally.helped = true;
		}
		float position[3] = {x, 0.f, z};
		SAddPointDrawCommand command = {position, pings::LABELS[kind]};
		Engine()->Engine_handleCommand(Id(), COMMAND_TO_ID_ENGINE, -1, COMMAND_DRAWER_POINT_ADD, &command);
		if (auto* board = news::Subscribers(allyTeam)) {
			board->Sent(std::move(point));
		}
		++pingTotals.pinged[kind];
		events::Event event = Event(events::Kind::ping, frame);
		event.Str("ping", pings::NAMES[kind]).Str("label", pings::LABELS[kind]).Num("x", x).Num("z", z);
		FightFields(event, fight).Num("after_s", static_cast<double>(frame - fight.First()) / army::SECOND);
		TallyFields(event, tally);
	}

	/* An enemy unit the team saw destroyed: its value counts for the fights it
	 * lies in, when the team saw its type. */
	void EnemyLost(int enemyId, int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		int defId = engine->Unit_getDef(Id(), enemyId);
		float x = 0.f, z = 0.f;
		EnemyMemory::Remembered seen;
		if (defId >= 0) {
			float position[3];
			engine->Unit_getPos(Id(), enemyId, position);
			x = position[0];
			z = position[2];
		} else if (memory.Find(enemyId, seen)) {
			defId = seen.defId;
			x = seen.x;
			z = seen.z;
		}
		if (defId < 0 || FactsOf(defId).critter) {
			return;  // a type the team does not know (EnemyMemory): it cannot know its value
		}
		ledger.EnemyLost(frame, x, z, FactsOf(defId).metal);
	}

	/* A fight's fields in an event: its id and its threat. */
	static events::Event& FightFields(events::Event& event, const Fight& fight)
	{
		return event.Int("fight", fight.id).Int("threat", fight.threatId).Str("threat_kind", army::KIND_NAMES[fight.kind]);
	}

	/* What a fight's tally holds, as an object `tally` of an event. */
	static void TallyFields(events::Event& event, const FightTally& tally)
	{
		event.Object("tally")
			.Num("enemy_most", tally.enemyMost)
			.Num("own_at_most", tally.ownAtMost)
			.Num("enemy_now", tally.enemyNow)
			.Num("own_now", tally.ownNow)
			.Num("own_lost", tally.ownLost)
			.Int("structures_lost", tally.structuresLost)
			.Num("enemy_lost", tally.enemyLost)
			.End();
	}

	bool ReportPingState(bool enabled, const std::string& reason) const
	{
		PingLog(reason);
		Event(events::Kind::pings_state).Bool("on", enabled).Str("text", reason);
		return enabled;
	}

	void PingLog(const std::string& text) const
	{
		const std::string line = "Reason8 pings: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	/* The pings' totals, for `reason8 bot check`. */
	void PingTotals() const
	{
		std::string pinged, heldBack;
		for (int kind = 0; kind < pings::KINDS; ++kind) {
			pinged += std::string(kind == 0 ? "" : " ") + pings::NAMES[kind] + "=" + std::to_string(pingTotals.pinged[kind]);
			heldBack += std::string(kind == 0 ? "" : " ") + pings::NAMES[kind] + "=" + std::to_string(pingTotals.heldBack[kind]);
		}
		PingLog("totals: pings " + pinged + "; held back " + heldBack + "; fights over " + std::to_string(pingTotals.fights)
			+ ", big " + std::to_string(pingTotals.big));
		events::Event event = Event(events::Kind::ping_totals);
		event.Object("pings");
		for (int kind = 0; kind < pings::KINDS; ++kind) {
			event.Int(pings::NAMES[kind], pingTotals.pinged[kind]);
		}
		event.End().Object("held_back");
		for (int kind = 0; kind < pings::KINDS; ++kind) {
			event.Int(pings::NAMES[kind], pingTotals.heldBack[kind]);
		}
		event.End().Int("fights", pingTotals.fights).Int("big", pingTotals.big);
	}

	/* A command of the team on its way to the engine, for the army's current orders. */
	void CommandSent(int frame, int topic, const void* data)
	{
		const SSkirmishAICallback* engine = Engine();
		GivenCommand command;
		const auto place = [&command](const float* position) {
			if (position != nullptr) {
				command.hasPlace = true;
				command.placed = true;
				command.x = position[0];
				command.z = position[2];
			}
		};
		const auto target = [&](int unitId) {
			if (unitId >= 0 && engine->Unit_getDef(Id(), unitId) >= 0) {
				float position[3];
				engine->Unit_getPos(Id(), unitId, position);
				command.hasPlace = true;
				command.x = position[0];
				command.z = position[2];
			}
		};
		switch (topic) {
			case COMMAND_UNIT_STOP: command.command = STOP_COMMAND; command.order = 6; break;
			case COMMAND_UNIT_MOVE: {
				command.command = MOVE_COMMAND;
				command.order = 0;
				place(static_cast<const SMoveUnitCommand*>(data)->toPos_posF3);
				break;
			}
			case COMMAND_UNIT_FIGHT: {
				command.command = FIGHT_COMMAND;
				command.order = 1;
				place(static_cast<const SFightUnitCommand*>(data)->toPos_posF3);
				break;
			}
			case COMMAND_UNIT_PATROL: {
				command.command = PATROL_COMMAND;
				command.order = 2;
				place(static_cast<const SPatrolUnitCommand*>(data)->toPos_posF3);
				break;
			}
			case COMMAND_UNIT_ATTACK: {
				command.command = ATTACK_COMMAND;
				command.order = 3;
				target(static_cast<const SAttackUnitCommand*>(data)->toAttackUnitId);
				break;
			}
			case COMMAND_UNIT_ATTACK_AREA: {
				command.command = AREA_ATTACK_COMMAND;
				place(static_cast<const SAttackAreaUnitCommand*>(data)->toAttackPos_posF3);
				break;
			}
			case COMMAND_UNIT_GUARD: {
				command.command = GUARD_COMMAND;
				command.order = 5;
				target(static_cast<const SGuardUnitCommand*>(data)->toGuardUnitId);
				break;
			}
			case COMMAND_UNIT_CUSTOM: {
				const auto* custom = static_cast<const SCustomUnitCommand*>(data);
				command.command = custom->cmdId;
				// the replay names a command by its id, whichever way it was sent
				switch (custom->cmdId) {
					case MOVE_COMMAND: command.order = 0; break;
					case FIGHT_COMMAND: command.order = 1; break;
					case PATROL_COMMAND: command.order = 2; break;
					case ATTACK_COMMAND: command.order = 3; break;
					case SET_TARGET_COMMAND: command.order = 4; break;
					case GUARD_COMMAND: command.order = 5; break;
					case STOP_COMMAND: command.order = 6; break;
					default: break;
				}
				if (custom->params != nullptr && custom->params_size >= 3) {
					command.hasPlace = true;
					command.placed = true;
					command.x = custom->params[0];
					command.z = custom->params[2];
				} else if (custom->params != nullptr && custom->params_size == 1 && custom->cmdId == SET_TARGET_COMMAND) {
					target(static_cast<int>(custom->params[0]));
				}
				break;
			}
			case COMMAND_UNIT_BUILD: case COMMAND_UNIT_WAIT: case COMMAND_UNIT_WAIT_TIME: case COMMAND_UNIT_WAIT_DEATH:
			case COMMAND_UNIT_WAIT_SQUAD: case COMMAND_UNIT_WAIT_GATHER: case COMMAND_UNIT_REPAIR:
			case COMMAND_UNIT_SET_FIRE_STATE: case COMMAND_UNIT_SET_MOVE_STATE: case COMMAND_UNIT_SET_BASE:
			case COMMAND_UNIT_SELF_DESTROY: case COMMAND_UNIT_LOAD_UNITS: case COMMAND_UNIT_LOAD_ONTO:
			case COMMAND_UNIT_SET_ON_OFF: case COMMAND_UNIT_RECLAIM_UNIT: case COMMAND_UNIT_CLOAK: case COMMAND_UNIT_STOCKPILE:
			case COMMAND_UNIT_D_GUN: case COMMAND_UNIT_SET_REPEAT: case COMMAND_UNIT_SET_TRAJECTORY: case COMMAND_UNIT_RESURRECT:
			case COMMAND_UNIT_CAPTURE: case COMMAND_UNIT_SET_AUTO_REPAIR_LEVEL: case COMMAND_UNIT_SET_IDLE_MODE:
			case COMMAND_UNIT_RECLAIM_FEATURE:
				command.command = 1000 + topic;  // another command: the topic tells them apart
				break;
			default:
				return;  // not a unit command
		}
		const auto* common = static_cast<const SStopUnitCommand*>(data);
		command.unitId = common->unitId;
		command.shift = (common->options & UNIT_COMMAND_OPTION_SHIFT_KEY) != 0;
		if (command.unitId < 0) {
			return;
		}
		const int defId = engine->Unit_getDef(Id(), command.unitId);
		const bool isArmy = defId >= 0 && engine->Unit_getTeam(Id(), command.unitId) == circuit->GetTeamId()
			&& classes.IsArmy(FactsOf(defId).unitClass);
		orders.Command(frame, command, isArmy);
	}

	/* The size of a threat at (x, z) among the units read for a moment
	 * (reason8.context.army.threat_size). */
	ThreatSize SizeAt(float x, float z, const std::vector<LiveUnit>& friendly, const std::vector<LiveUnit>& enemies)
	{
		ThreatSize size;
		const int team = circuit->GetTeamId();
		for (const LiveUnit& unit : friendly) {
			if (unit.defId < 0 || !unit.finished || unit.side != policy::OWN || Engine()->Unit_getTeam(Id(), unit.id) != team) {
				continue;
			}
			const DefFacts& facts = FactsOf(unit.defId);
			if (classes.IsArmy(facts.unitClass) && std::hypot(unit.x - x, unit.z - z) <= army::AROUND_THREAT) {
				++size.ownArmyUnits;
				size.ownArmyMetal += facts.metal;
			}
		}
		for (const LiveUnit& unit : enemies) {
			if ((unit.defId >= 0 && FactsOf(unit.defId).critter) || std::hypot(unit.x - x, unit.z - z) > army::THREAT_REACH) {
				continue;
			}
			const DefFacts* facts = unit.inSight && unit.defId >= 0 ? &FactsOf(unit.defId) : nullptr;
			if (!unit.inSight) {
				++size.enemyRadar;
			} else if (facts != nullptr && classes.IsArmy(facts->unitClass)) {
				++size.enemyUnits;
				size.enemyMetal += facts->metal;
			}
		}
		return size;
	}

	/* The entities of a decision point at `stateFrame`, with the units read, and
	 * the threat's size around (x, z) (reason8.context.army.threat_size). */
	void Gather(int stateFrame, float x, float z, ArmyEntities& entities, ThreatSize& size, std::vector<LiveUnit>& friendly,
		std::vector<LiveUnit>& enemies)
	{
		world->ReadUnits(stateFrame, friendly, enemies);
		const int team = circuit->GetTeamId();
		for (const LiveUnit& unit : friendly) {
			if (unit.defId < 0 || !unit.finished) {
				continue;
			}
			const DefFacts& facts = FactsOf(unit.defId);
			if (!classes.IsArmy(facts.unitClass)) {
				continue;
			}
			if (unit.side == policy::OWN && Engine()->Unit_getTeam(Id(), unit.id) == team) {
				ArmyEntities::ArmyUnit own;
				own.id = unit.id;
				own.type = facts.type;
				own.x = unit.x;
				own.z = unit.z;
				own.health = unit.health;
				own.order = orders.Of(unit.id, stateFrame);
				entities.army.push_back(own);
				if (std::hypot(unit.x - x, unit.z - z) <= army::AROUND_THREAT) {
					++size.ownArmyUnits;
					size.ownArmyMetal += facts.metal;
				}
			} else {
				entities.allies.push_back({unit.id, facts.type, unit.x, unit.z, unit.health});
			}
		}
		for (const LiveUnit& unit : enemies) {
			if ((unit.defId >= 0 && FactsOf(unit.defId).critter) || memory.Dying(unit.id, stateFrame)) {
				continue;  // Gaia's, which the samples leave out, and a destroyed unit the engine still lists
			}
			ArmyEntities::Enemy enemy;
			enemy.id = unit.id;
			enemy.x = unit.x;
			enemy.z = unit.z;
			const auto snapshot = radarPlaces.find(unit.id);
			if (!unit.inSight && snapshot != radarPlaces.end()) {
				// on radar only: where the last snapshot saw it, as the export has it
				enemy.x = snapshot->second.first;
				enemy.z = snapshot->second.second;
			}
			// on radar only the team knows neither its health nor whether it moves
			enemy.health = unit.inSight ? unit.health : army::HEALTH_UNKNOWN;
			enemy.inSight = unit.inSight;
			const DefFacts* facts = unit.inSight && unit.defId >= 0 ? &FactsOf(unit.defId) : nullptr;
			enemy.type = facts != nullptr ? facts->type : network->RadarType();
			enemy.moves = facts == nullptr || facts->moves;
			entities.enemies.push_back(enemy);
			if (std::hypot(unit.x - x, unit.z - z) <= army::THREAT_REACH) {
				if (!unit.inSight) {
					++size.enemyRadar;
				} else if (facts != nullptr && classes.IsArmy(facts->unitClass)) {
					++size.enemyUnits;
					size.enemyMetal += facts->metal;
				}
			}
		}
		for (const HurtEvent& event : hurt.Recent(stateFrame)) {
			entities.hurt.push_back({event.unitId, event.unitClass, event.x, event.z, stateFrame - event.frame,
				event.how == HurtEvent::LOST, event.moves});
		}
		for (const EnemyMemory::Remembered& enemy : memory.At(stateFrame)) {
			const int type = enemy.defId >= 0 ? FactsOf(enemy.defId).type : network->RadarType();
			entities.remembered.push_back({enemy.unitId, type, enemy.x, enemy.z, stateFrame - enemy.until, enemy.moves});
		}
	}

	/* The team vector of the builders' last decision, as the samples store it. */
	void SetVector(ArmyInputs& inputs, int stateFrame)
	{
		int vectorFrame = -1;
		const Inputs* vector = world->LastVector(stateFrame, vectorFrame);
		const auto& categorical = network->Categorical();
		inputs.hasVector = vector != nullptr;
		if (!inputs.hasVector) {
			inputs.numeric.assign(network->NumericNames().size(), 0.f);
			inputs.categorical.assign(categorical.size(), ArmyNetwork::NoVectorCode());
			return;
		}
		std::vector<double> numbers;
		for (const std::string& name : network->NumericNames()) {
			const double* number = vector->Number(name);
			numbers.push_back(number == nullptr ? std::numeric_limits<double>::quiet_NaN() : *number);
		}
		inputs.SetNumbers(numbers);
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			const std::string* value = vector->Name(categorical[column].first);
			inputs.categorical.push_back(
				value == nullptr ? static_cast<int>(categorical[column].second.size()) : network->CategoryCode(column, *value));
		}
		inputs.vectorAge = network::ToHalf(static_cast<float>(stateFrame - vectorFrame) / army::SECOND);
	}

	/* The open threats of a moment, joined where their latest events lie within
	 * MERGE_RADIUS, the most recent first (reason8.context.army.moment_rows). */
	std::vector<Joined> JoinThreats(int frame, const std::set<int>& open)
	{
		std::vector<const Threat*> present;
		std::vector<std::pair<float, float>> places;
		for (const Threat& threat : threats.All()) {
			if (!open.contains(threat.id)) {
				continue;
			}
			const int known = std::max(threat.KnownAt(frame), 1);
			present.push_back(&threat);
			places.emplace_back(threat.xs[known - 1], threat.zs[known - 1]);
		}
		const std::vector<int> groups = MergePlaces(places);
		std::vector<Joined> joined(groups.empty() ? 0 : std::ranges::max(groups) + 1);
		for (std::size_t index = 0; index < present.size(); ++index) {
			Joined& group = joined[groups[index]];
			group.members.push_back(present[index]);
			const int known = std::max(present[index]->KnownAt(frame), 1);
			const int latest = present[index]->frames[known - 1];
			if (latest > group.latest || (latest == group.latest && present[index]->id > group.lead)) {
				group.latest = latest;
				group.lead = present[index]->id;
				group.x = places[index].first;
				group.z = places[index].second;
			}
		}
		std::ranges::stable_sort(joined, std::ranges::greater{}, &Joined::latest);
		if (static_cast<int>(joined.size()) > army::MAX_THREATS) {
			joined.resize(army::MAX_THREATS);
		}
		return joined;
	}

	/* The model decides the gestures of the moment `frame` for all the open
	 * threats together (reason8.army.samples): each a drawn answer, then for one
	 * that moves units the most likely threat, units, place and command, until
	 * it answers nothing or has given MAX_GESTURES. */
	void Moment(int frame, const std::set<int>& open, float sinceLastMoment)
	{
		const auto start = std::chrono::steady_clock::now();
		const int stateFrame = frame - 1;
		const std::vector<Joined> joined = JoinThreats(frame, open);
		if (joined.empty()) {
			return;
		}
		const float x = joined[0].x;
		const float z = joined[0].z;
		ArmyEntities entities;
		ThreatSize unused;
		std::vector<LiveUnit> friendly, enemies;
		Gather(stateFrame, x, z, entities, unused, friendly, enemies);
		ArmyInputs inputs;
		inputs.frame = frame;
		inputs.baseDx = network::Offset(static_cast<double>(baseX) - x);
		inputs.baseDz = network::Offset(static_cast<double>(baseZ) - z);
		SetVector(inputs, stateFrame);
		std::vector<std::pair<float, float>> places;
		const int threatCount = static_cast<int>(joined.size());
		inputs.counts[army::GROUP_THREATS] = threatCount;
		for (int slot = 0; slot < threatCount; ++slot) {
			const Joined& group = joined[slot];
			places.emplace_back(group.x, group.z);
			inputs.threatsDx[slot] = OffsetFrom(group.x, x);
			inputs.threatsDz[slot] = OffsetFrom(group.z, z);
			int first = std::numeric_limits<int>::max();
			int known = 0;
			int kinds = 0;
			for (const Threat* member : group.members) {
				first = std::min(first, member->First());
				known += std::max(member->KnownAt(frame), 1);
				kinds |= 1 << member->kind;
			}
			inputs.threatsKinds[slot] = static_cast<std::uint8_t>(kinds);
			const ThreatSize size = SizeAt(group.x, group.z, friendly, enemies);
			const float numbers[army::THREAT_NUMBERS] = {static_cast<float>(group.members.size()),
				static_cast<float>(frame - first) / army::SECOND, static_cast<float>(known),
				static_cast<float>(frame - group.latest) / army::SECOND, size.enemyMetal, static_cast<float>(size.enemyUnits),
				static_cast<float>(size.enemyRadar), static_cast<float>(size.ownArmyUnits), size.ownArmyMetal};
			for (int number = 0; number < army::THREAT_NUMBERS; ++number) {
				inputs.threatsNumbers[slot][number] = network::ToHalf(network::SignedLog(numbers[number]));
			}
		}
		ArmySlots slots;
		FillArmyEntities(inputs, slots, x, z, entities, stateFrame, places);
		// gestures still waiting for the reaction delay: their units are given and
		// their threats answered, so that the moment does not decide them again
		for (const Planned& waiting : pending) {
			for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
				const int id = slots.ids[army::GROUP_ARMY][slot];
				if (std::ranges::find(waiting.units, id) != waiting.units.end()) {
					inputs.armyGiven[slot] = 1;
				}
			}
			for (int slot = 0; slot < threatCount; ++slot) {
				for (const Threat* member : joined[slot].members) {
					if (std::ranges::find(waiting.members, member->id) != waiting.members.end()) {
						inputs.threatsAnswered[slot] = 1;
					}
				}
			}
		}
		std::string ids;
		for (int slot = 0; slot < threatCount; ++slot) {
			for (const Threat* member : joined[slot].members) {
				ids += (ids.empty() ? "" : ",") + std::to_string(member->id) + (joined[slot].members.size() > 1 ? "/" + std::to_string(slot) : "");
			}
		}
		const int openCount = static_cast<int>(open.size());
		++totals.moments;
		for (int position = 0; position < army::MAX_GESTURES; ++position) {
			const auto gestureStart = position == 0 ? start : std::chrono::steady_clock::now();
			inputs.SetMoment(position, threatCount, openCount, sinceLastMoment);
			const ArmyNetwork::Encoded encoded = network->Encode(inputs);
			const std::vector<float> logits = network->What(encoded);
			std::vector<double> probabilities(logits.size());
			const float largest = std::ranges::max(logits);
			double sum = 0.0;
			for (std::size_t index = 0; index < logits.size(); ++index) {
				probabilities[index] = std::exp(static_cast<double>(logits[index] - largest));
				sum += probabilities[index];
			}
			for (double& probability : probabilities) {
				probability /= sum;
			}
			std::discrete_distribution<int> draw(probabilities.begin(), probabilities.end());
			int answer = draw(random);
			const int drawn = answer;  // what chance gave, before a gesture with no unit turns to none
			const bool moves = answer == army::SEND || answer == army::PULL_BACK || answer == army::IN_PLACE;
			Planned planned;
			planned.answer = answer;
			planned.decided = frame;
			int threat = -1;
			std::array<bool, army::MAX_ARMY> chosen{};
			if (moves) {
				std::vector<float> given = network->Given(encoded, answer);
				const std::vector<float> threatLogits = network->Threats(encoded, given, inputs);
				threat = static_cast<int>(std::max_element(threatLogits.begin(), threatLogits.begin() + threatCount) - threatLogits.begin());
				given = network->GivenThreat(encoded, given, threat);
				const std::pair<float, float> threatPlace = ArmyNetwork::ThreatPlace(inputs, threat);
				const std::vector<float> unitLogits = network->Units(encoded, given, inputs, threatPlace);
				// those with more than an even chance; with none the moment ends, as in
				// reason8.army.rollout
				for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
					chosen[slot] = inputs.armyGiven[slot] == 0 && unitLogits[slot] > 0.f;
				}
				for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
					if (chosen[slot]) {
						planned.units.push_back(slots.ids[army::GROUP_ARMY][slot]);
					}
				}
				if (planned.units.empty()) {
					answer = army::NONE;  // no unit the model would send
					planned.answer = answer;
				} else {
					const ArmyNetwork::Placed placed = network->Where(encoded, given, inputs, chosen, threatPlace);
					const int anchor = static_cast<int>(
						std::ranges::max_element(placed.anchorLogits) - placed.anchorLogits.begin());
					const std::vector<float> cells = network->Cells(placed, anchor);
					const int cell = static_cast<int>(std::ranges::max_element(cells) - cells.begin());
					const std::pair<float, float> offset = army::CellOffset(cell);
					planned.x = x + placed.anchorPlaces[anchor].first + offset.first;
					planned.z = z + placed.anchorPlaces[anchor].second + offset.second;
					const std::vector<float> command = network->Command(placed);
					planned.command = command[army::ATTACK_MOVE] > command[army::MOVE] ? army::ATTACK_MOVE : army::MOVE;
					planned.threatId = joined[threat].lead;
					for (const Threat* member : joined[threat].members) {
						planned.members.push_back(member->id);
					}
				}
			}
			const double milliseconds
				= std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gestureStart).count();
			Timed(milliseconds);
			++totals.decided[answer];
			{
				events::Event event = Event(events::Kind::gesture, frame);
				event.Int("open", openCount).Array("threats");
				for (int slot = 0; slot < threatCount; ++slot) {
					for (const Threat* member : joined[slot].members) {
						event.Array(nullptr).Item(member->id).Item(slot).End();
					}
				}
				event.End().Int("position", position).Str("answer", ANSWER_NAMES[answer]);
				event.Str("drawn", ANSWER_NAMES[drawn]).Object("probabilities");
				for (int index = 0; index < army::ANSWERS; ++index) {
					event.Num(ANSWER_NAMES[index], probabilities[index]);
				}
				event.End();
				if (planned.units.empty()) {
					event.Null("threat");
				} else {
					event.Int("threat", planned.threatId);
				}
				event.Num("ms", milliseconds);
			}
			if (position == 0 && logInputs) {
				LogInputs(frame, inputs, slots);
			}
			if (planned.units.empty()) {
				return;  // nothing more this moment
			}
			for (int member : planned.members) {
				++states[member].decisions;
			}
			// the reaction: a joined threat none of whose members was answered yet waits
			bool answeredBefore = false;
			int reactionAt = std::numeric_limits<int>::max();
			for (int member : planned.members) {
				answeredBefore = answeredBefore || states[member].answeredOnce;
				reactionAt = std::min(reactionAt, states[member].reactionAt);
			}
			planned.at = answeredBefore ? frame : std::max(frame, reactionAt);
			if (planned.at > frame) {
				Event(events::Kind::answer_waits, frame)
					.Int("threat", planned.threatId)
					.Str("answer", ANSWER_NAMES[answer])
					.Int("until", planned.at);
				pending.push_back(planned);
			} else {
				Give(planned, frame);
			}
			// the next gesture sees these units given their order and the threat answered
			for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
				if (!chosen[slot]) {
					continue;
				}
				inputs.armyGiven[slot] = 1;
				inputs.armyOrder[slot] = static_cast<std::int8_t>(planned.command == army::ATTACK_MOVE ? 1 : 0);
				inputs.armyOrderDx[slot] = OffsetFrom(planned.x, x);
				inputs.armyOrderDz[slot] = OffsetFrom(planned.z, z);
				inputs.armyOrderAge[slot] = 0;
			}
			inputs.threatsAnswered[threat] = 1;
		}
	}

	/* Takes the gesture's units from BARb's manager (or another answer) into
	 * the task of its threat and gives them the command in this frame: one
	 * action. */
	void Give(const Planned& planned, int frame)
	{
		Threat* threat = threats.Find(planned.threatId);
		auto found = states.find(planned.threatId);
		if (threat == nullptr || found == states.end()) {
			return;
		}
		ThreatState& state = found->second;
		circuit::CMilitaryManager* military = circuit->GetMilitaryManager();
		if (state.task == nullptr) {
			state.task = new AnswerTask(military, this, threat->id);  // its first reference is ours
		}
		std::vector<CCircuitUnit*> given;
		int skipped = 0, moved = 0;
		for (int unitId : planned.units) {
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || unit->IsDead() || unit->GetTask() == nullptr) {
				++skipped;
				continue;
			}
			IUnitTask* task = unit->GetTask();
			if (task != state.task) {
				const auto other = unitThreat.find(unitId);
				const bool ours = other != unitThreat.end() && states.contains(other->second)
					&& states[other->second].task == task;
				const IUnitTask::Type type = task->GetType();
				if (unit->GetManager() != military
					|| (!ours && type != IUnitTask::Type::FIGHTER && type != IUnitTask::Type::IDLE)) {
					++skipped;  // being built, retreating to repair, or not the army's
					continue;
				}
				if (ours) {
					states[other->second].units.erase(unitId);  // the latest answer has it
					// a unit of another member of the joined threat stays in the same answer
					if (std::ranges::find(planned.members, other->second) == planned.members.end()) {
						++moved;
						++totals.passed;
					}
				} else {
					++totals.taken;  // from BARb's manager
				}
				military->AssignTask(unit, state.task);  // out of its task, into ours
				state.units.insert(unitId);
				unitThreat[unitId] = threat->id;
			}
			given.push_back(unit);
		}
		if (given.empty()) {
			Event(events::Kind::answer_not_given, frame)
				.Int("threat", threat->id)
				.Str("answer", ANSWER_NAMES[planned.answer])
				.Int("skipped", skipped);
			ReleaseIfEmpty(state);
			return;
		}
		if (state.taken < 0) {
			state.taken = frame;
		}
		++state.answers;
		for (int member : planned.members) {
			auto memberState = states.find(member);
			if (memberState != states.end()) {
				memberState->second.answeredOnce = true;  // its next answers wait for nothing
			}
		}
		springai::AIFloat3 place(planned.x, 0.f, planned.z);
		circuit::CTerrainManager::CorrectPosition(place);
		place.y = circuit->GetMap()->GetElevationAt(place.x, place.z);
		int unreachable = 0;
		std::string ids;
		for (CCircuitUnit* unit : given) {
			springai::AIFloat3 to = place;
			terrain::SArea* area = unit->GetArea();
			if (area != nullptr && !circuit->GetTerrainManager()->CanMoveToPos(area, place)) {
				to = circuit->GetTerrainManager()->GetMovePosition(area, place);  // the nearest it can reach
				circuit::CTerrainManager::CorrectPosition(to);
				++unreachable;
			}
			TRY_UNIT(circuit, unit,
				if (planned.command == army::ATTACK_MOVE) {
					unit->CmdFightTo(to, 0, INT_MAX);
				} else {
					unit->CmdMoveTo(to, 0, INT_MAX);
				}
			)
			ids += (ids.empty() ? "" : ",") + std::to_string(unit->GetId());
		}
		std::string members;
		for (int member : planned.members) {
			if (member != threat->id) {
				members += (members.empty() ? "" : ",") + std::to_string(member);
			}
		}
		AnsweringGroup group;
		group.given = frame;
		for (CCircuitUnit* unit : given) {
			group.units.insert(unit->GetId());
		}
		groups.push_back(group);
		while (!groups.empty() && frame - groups.front().given > GROUP_EVENTS_WITHIN) {
			groups.pop_front();
		}
		events::Event event = Event(events::Kind::answer_given, frame);
		event.Int("threat", threat->id).Str("threat_kind", army::KIND_NAMES[threat->kind]).Array("members").Item(threat->id);
		for (int member : planned.members) {
			if (member != threat->id) {
				event.Item(member);
			}
		}
		event.End().Str("answer", ANSWER_NAMES[planned.answer]).Array("units");
		for (CCircuitUnit* unit : given) {
			event.Item(unit->GetId());
		}
		event.End()
			.Num("x", place.x)
			.Num("z", place.z)
			.Str("command", planned.command == army::ATTACK_MOVE ? "attack_move" : "move")
			.Int("decided_frame", planned.decided)
			.Int("after_frames", frame - threat->First())
			.Int("unreachable", unreachable)
			.Int("skipped", skipped)
			.Int("moved", moved);
	}

	/* Something happened at `frame` that makes the team decide again. */
	void Happened(int frame)
	{
		// an event known late (a health drop, seen at the next snapshot) may have
		// happened before the last moment: it still makes the team decide again,
		// as soon as it can, and must not hide the events known since
		frame = std::max(frame, lastMoment + 1);
		happenedAt = happenedAt < 0 ? frame : std::min(happenedAt, frame);
	}

	/* A unit of an answering group went idle (only its group's first) or was lost
	 * at `frame` (reason8.context.army.group_frames). */
	void GroupEvent(int unitId, int frame, bool idle)
	{
		for (AnsweringGroup& group : groups) {
			if (frame <= group.given || frame > group.given + GROUP_EVENTS_WITHIN || !group.units.contains(unitId)) {
				continue;
			}
			if (idle && group.idled) {
				continue;
			}
			group.idled = group.idled || idle;
			++totals.groupEvents;
			Happened(frame);
		}
	}

public:
	/* A unit in an answer went idle, as units do when they arrive. */
	void UnitIdle(int unitId) { GroupEvent(unitId, Engine()->Game_getCurrentFrame(Id()), true); }

private:

	/* The units of an answer go back to BARb's manager's idle units, which give
	 * them BARb's next task. */
	void HandBack(const Threat& threat, ThreatState& state, const std::string& why)
	{
		if (state.task == nullptr) {
			return;
		}
		int returned = 0, gone = 0, elsewhere = 0;
		for (int unitId : state.units) {
			const auto owner = unitThreat.find(unitId);
			if (owner != unitThreat.end() && owner->second == threat.id) {
				unitThreat.erase(owner);  // another answer may have it now
			}
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || unit->IsDead()) {
				++gone;
				continue;
			}
			if (unit->GetTask() != state.task) {
				++elsewhere;  // BARb took it back already
				continue;
			}
			state.task->RemoveAssignee(unit);
			++returned;
		}
		totals.handedBack += returned;
		totals.gone += gone;
		totals.takenByBarb += elsewhere;
		state.units.clear();
		Event(events::Kind::hand_back)
			.Int("threat", threat.id)
			.Str("threat_kind", army::KIND_NAMES[state.kind])
			.Int("units", returned)
			.Str("why", why)
			.Int("gone", gone)
			.Int("with_barb", elsewhere);
		released.push_back(state.task);  // released next frame, not from within an event of it
		state.task = nullptr;
		state.taken = -1;
	}

	/* When a threat closes while open ones are joined with it (as a moment
	 * joins threats, JoinThreats: the same enemy presence), its units stay in
	 * the answer, now that of the joined member with the latest event; whether
	 * it found one. */
	bool HandOver(const Threat& threat, ThreatState& state, int frame)
	{
		ReleaseIfEmpty(state);
		if (state.task == nullptr) {
			return true;  // nothing to hand back
		}
		std::vector<const Threat*> present = {&threat};
		std::vector<std::pair<float, float>> places;
		const int known = std::max(threat.KnownAt(frame), 1);
		places.emplace_back(threat.xs[known - 1], threat.zs[known - 1]);
		for (const Threat& other : threats.All()) {
			if (other.id == threat.id || !other.OpenAt(frame) || !states.contains(other.id)) {
				continue;
			}
			const int otherKnown = std::max(other.KnownAt(frame), 1);
			present.push_back(&other);
			places.emplace_back(other.xs[otherKnown - 1], other.zs[otherKnown - 1]);
		}
		const std::vector<int> groups = MergePlaces(places);
		const Threat* heirThreat = nullptr;
		int latest = -1;
		for (std::size_t index = 1; index < present.size(); ++index) {
			if (groups[index] != groups[0]) {
				continue;
			}
			const int otherKnown = std::max(present[index]->KnownAt(frame), 1);
			const int last = present[index]->frames[otherKnown - 1];
			if (heirThreat == nullptr || last > latest || (last == latest && present[index]->id > heirThreat->id)) {
				heirThreat = present[index];
				latest = last;
			}
		}
		if (heirThreat == nullptr) {
			return false;
		}
		ThreatState& heir = states[heirThreat->id];
		circuit::CMilitaryManager* military = circuit->GetMilitaryManager();
		if (heir.task == nullptr) {
			heir.task = new AnswerTask(military, this, heirThreat->id);
		}
		// the units go back ANSWER_LONGEST after they were first taken, whichever answer has them
		heir.taken = heir.taken < 0 ? state.taken : std::min(heir.taken, state.taken);
		int kept = 0;
		for (int unitId : state.units) {
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || unit->IsDead() || unit->GetTask() != state.task) {
				const auto owner = unitThreat.find(unitId);
				if (owner != unitThreat.end() && owner->second == threat.id) {
					unitThreat.erase(owner);
				}
				continue;
			}
			military->AssignTask(unit, heir.task);
			heir.units.insert(unitId);
			unitThreat[unitId] = heirThreat->id;
			++kept;
		}
		totals.handedOver += kept;
		Event(events::Kind::hand_over, frame)
			.Int("threat", threat.id)
			.Str("threat_kind", army::KIND_NAMES[state.kind])
			.Int("units", kept)
			.Int("to", heirThreat->id);
		state.units.clear();
		released.push_back(state.task);
		state.task = nullptr;
		state.taken = -1;
		ReleaseIfEmpty(heir);
		return true;
	}

	void ReleaseIfEmpty(ThreatState& state)
	{
		if (state.task != nullptr && state.units.empty()) {
			released.push_back(state.task);
			state.task = nullptr;
			state.taken = -1;
		}
	}

	void Timed(double milliseconds)
	{
		totalMilliseconds += milliseconds;
		slowest = std::max(slowest, milliseconds);
		++timedDecisions;
		if (timedDecisions % TIMES_LOGGED_EVERY == 0) {
			Event(events::Kind::army_times)
				.Num("mean_ms", MeanMilliseconds())
				.Num("max_ms", slowest)
				.Int("decisions", timedDecisions);
		}
	}

	double MeanMilliseconds() const { return timedDecisions > 0 ? totalMilliseconds / timedDecisions : 0.0; }

	/* One line with a moment's inputs as the network got them at its first
	 * gesture, for `reason8 bot check` to compare with the army table built from
	 * the state export. */
	void LogInputs(int frame, const ArmyInputs& inputs, const ArmySlots& slots) const
	{
		events::Event event = Event(events::Kind::army_inputs, frame);
		if (!event.On()) {
			return;
		}
		event.Array("centre").Item(slots.centreX).Item(slots.centreZ).End().Items("moment", inputs.threat).Array("threats");
		for (int slot = 0; slot < inputs.counts[army::GROUP_THREATS]; ++slot) {
			event.Array(nullptr).Item(inputs.threatsDx[slot]).Item(inputs.threatsDz[slot]).Item(int(inputs.threatsKinds[slot]));
			for (float value : inputs.threatsNumbers[slot]) {
				event.Item(value);
			}
			event.End();
		}
		event.End()
			.Array("base")
			.Item(inputs.baseDx)
			.Item(inputs.baseDz)
			.End()
			.Bool("has_vector", inputs.hasVector)
			.Num("vector_age", inputs.vectorAge)
			.Items("numeric", inputs.numeric)
			.Items("categorical", inputs.categorical)
			.Array("army");
		for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
			event.Array(nullptr)
				.Item(slots.ids[army::GROUP_ARMY][slot])
				.Item(inputs.armyType[slot])
				.Item(inputs.armyDx[slot])
				.Item(inputs.armyDz[slot])
				.Item(int(inputs.armyHealth[slot]))
				.Item(int(inputs.armyOrder[slot]))
				.Item(inputs.armyOrderDx[slot])
				.Item(inputs.armyOrderDz[slot])
				.Item(int(inputs.armyOrderAge[slot]))
				.Item(int(inputs.armyGroup[slot]))
				.End();
		}
		event.End().Array("enemies");
		for (int slot = 0; slot < inputs.counts[army::GROUP_ENEMIES]; ++slot) {
			event.Array(nullptr)
				.Item(slots.ids[army::GROUP_ENEMIES][slot])
				.Item(inputs.enemiesType[slot])
				.Item(inputs.enemiesDx[slot])
				.Item(inputs.enemiesDz[slot])
				.Item(int(inputs.enemiesHealth[slot]))
				.Item(int(inputs.enemiesFlags[slot]))
				.End();
		}
		event.End().Array("hurt");
		for (int slot = 0; slot < inputs.counts[army::GROUP_HURT]; ++slot) {
			event.Array(nullptr)
				.Item(slots.ids[army::GROUP_HURT][slot])
				.Item(int(inputs.hurtClass[slot]))
				.Item(inputs.hurtDx[slot])
				.Item(inputs.hurtDz[slot])
				.Item(int(inputs.hurtAge[slot]))
				.Item(int(inputs.hurtFlags[slot]))
				.End();
		}
		event.End().Array("remembered");
		for (int slot = 0; slot < inputs.counts[army::GROUP_REMEMBERED]; ++slot) {
			event.Array(nullptr)
				.Item(slots.ids[army::GROUP_REMEMBERED][slot])
				.Item(inputs.rememberedType[slot])
				.Item(inputs.rememberedDx[slot])
				.Item(inputs.rememberedDz[slot])
				.Item(int(inputs.rememberedAge[slot]))
				.Item(int(inputs.rememberedFlags[slot]))
				.End();
		}
		event.End().Array("allies");
		for (int slot = 0; slot < inputs.counts[army::GROUP_ALLIES]; ++slot) {
			event.Array(nullptr)
				.Item(slots.ids[army::GROUP_ALLIES][slot])
				.Item(inputs.alliesType[slot])
				.Item(inputs.alliesDx[slot])
				.Item(inputs.alliesDz[slot])
				.Item(int(inputs.alliesHealth[slot]))
				.End();
		}
		event.End();
	}

	struct Structure {
		int id;
		float x, z;
	};

	CCircuitAI* circuit;
	ArmyWorld* world;
	std::mt19937 random;
	bool tracking = false;   // follows the threats to the team
	bool answering = false;  // the army model answers them
	bool eachSecond = false;  // it reads the entities of state format 8 (LiveEntities.h)
	bool pinging = false;    // pings the team about big fights
	bool general = false;    // the army's general has the army (army_control=general)
	bool neutralListed = false;  // the enemy's neutral units too (AlliancesAreMutual)
	int allyTeam = -1;
	FightLedger ledger;
	int lastPing = -1;  // the frame of the bot's last ping
	struct {
		std::array<long, pings::KINDS> pinged{};
		std::array<long, pings::KINDS> heldBack{};  // wanted by the rule, held back by the limits
		long fights = 0;  // threats over
		long big = 0;
	} pingTotals;
	std::shared_ptr<const ArmyNetwork> network;
	army::Classes classes;
	ThreatReactions reactions;
	int metalId = -1;
	bool logInputs = false;  // the AI option log_inputs: the inputs lines `reason8 bot check` compares
	float baseX = 0.f, baseZ = 0.f;  // the team's start
	bool baseKnown = false;
	std::unordered_map<int, DefFacts> defFacts;
	ThreatBook threats;
	HurtLog hurt;
	std::unordered_set<int> explosions;  // ListExplosions
	OrderLog orders;
	EnemyMemory memory;
	bool enemyLeft = false;
	std::unordered_map<int, std::pair<float, float>> radarPlaces;  // the enemy at the last snapshot
	general::Coverage coverage;  // the team's sight on the export's grid, at the last whole snapshot
	SightMap sightMap;           // the engine's, at the last whole snapshot
	SightMap sonarMap;           // the engine's sonar, at the last whole snapshot
	std::map<int, ThreatState> states;      // by threat
	int lastMoment = -1;                    // the frame of the last moment
	int happenedAt = -1;                    // the first event since that makes the team decide again
	/* The units of a gesture, whose events make the team decide again. */
	struct AnsweringGroup {
		int given = 0;
		std::set<int> units;
		bool idled = false;
	};
	std::deque<AnsweringGroup> groups;
	std::set<int> wasOpen;                  // the threats open at the last frame
	std::vector<Planned> pending;           // gestures waiting for the reaction delay
	std::unordered_map<int, int> unitThreat;  // a unit taken: the threat whose answer has it
	std::vector<IUnitTask*> released;       // tasks given back, released next frame
	std::vector<Structure> ownStructures;
	int ownStructuresFrame = -1;
	double totalMilliseconds = 0.0;
	double slowest = 0.0;
	long timedDecisions = 0;
	struct {
		std::array<long, army::THREAT_KINDS> threats{};
		std::array<long, army::ANSWERS> decided{};
		long moments = 0;
		long momentsByEvent = 0;  // sooner than DECISION_STEP after the last, for an event
		long groupEvents = 0;     // answering groups' units going idle or lost
		long passed = 0;  // units a gesture took from another threat's answer
		long handedOver = 0;  // units kept for a threat joined with theirs when it closed
		long taken = 0;
		long handedBack = 0;
		long gone = 0;
		long takenByBarb = 0;
		long heldAtEnd = 0;
	} totals;
};

void AnswerTask::OnUnitIdle(CCircuitUnit* unit)
{
	answers->UnitIdle(unit->GetId());
}

void AnswerTask::OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*)
{
	answers->UnitGone(unit->GetId(), threatId);
	RemoveAssignee(unit);
}

std::unordered_map<int, std::unique_ptr<ArmyAnswers>> armies;

/* The pings of each ally team, shared by the bots of the process. */
std::mutex boardsMutex;
std::map<int, TeamBoard> boards;

int AskBoard(int allyTeam, int frame, float x, float z, int kind)
{
	const std::lock_guard<std::mutex> lock(boardsMutex);
	return boards[allyTeam].Ask(frame, x, z, kind);
}

ArmyAnswers* Find(int skirmishAIId)
{
	const auto found = armies.find(skirmishAIId);
	// nothing once BARb's managers are gone (it resigned) or before they exist
	return found == armies.end() || !found->second->Tracking() || !found->second->Ready() ? nullptr : found->second.get();
}

}  // namespace

void StartArmy(CCircuitAI* circuit, ArmyWorld* world)
{
	StartArmyControl(circuit);
	StartGeneralController(circuit);
	armies[circuit->GetSkirmishAIId()] = std::make_unique<ArmyAnswers>(circuit, world);
}

void ArmyMarker(int skirmishAIId, const char* message)
{
	const auto* engine = EngineCallback(skirmishAIId);
	if (!engine || !message) {
		return;
	}
	if (auto* board = news::Subscribers(engine->Game_getMyAllyTeam(skirmishAIId))) {
		board->Receive(*engine, skirmishAIId, message);
	}
}

void ArmyUpdate(int skirmishAIId, int frame)
{
	// the snapshot posts the threats of the frame before; the controller reads them
	// after, in time for a decision due on that frame
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->Update(frame);
	}
	ArmyControlUpdate(skirmishAIId, frame);
}

void ArmyUnitDamaged(int skirmishAIId, const SUnitDamagedEvent* event)
{
	ArmyControlUnitDamaged(skirmishAIId,
		{event->unit, event->attacker, event->damage, event->weaponDefId, event->paralyzer});
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->UnitDamaged(event);
	}
}

void ArmyUnitDestroyed(int skirmishAIId, const SUnitDestroyedEvent* event)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->UnitDestroyed(event);
	}
}

void ArmyEnemySeen(int skirmishAIId, int enemyId, bool inSight)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->EnemySeen(enemyId, inSight);
	}
}

void ArmyEnemyLeft(int skirmishAIId, int)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->EnemyLeft();
	}
}

std::vector<EnemyMemory::Remembered> ArmyRemembered(
	int skirmishAIId, int frame, int stateFrame, std::span<const int> friendly)
{
	ArmyAnswers* answers = Find(skirmishAIId);
	return answers == nullptr ? std::vector<EnemyMemory::Remembered>() : answers->Remembered(frame, stateFrame, friendly);
}

void ArmyForgetEnemy(int skirmishAIId, int unitId)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->Forget(unitId);
	}
}

void ArmyEnemyDestroyed(int skirmishAIId, int enemyId)
{
	ArmyControlEnemySight(skirmishAIId, enemyId, false);  // the engine tells no leaving sight for a unit that dies in it
	ArmyControlEnemyDestroyed(skirmishAIId, enemyId);
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->EnemyDestroyed(enemyId);
	}
}

void ArmyUnitCreated(int skirmishAIId, int unitId)
{
	ArmyControlUnitCreated(skirmishAIId, unitId);
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->UnitCreated(unitId);
	}
}

void ReleaseArmy(int skirmishAIId)
{
	ReleaseArmyControl(skirmishAIId);
	const auto found = armies.find(skirmishAIId);
	if (found == armies.end()) {
		return;
	}
	found->second->World()->Released();  // the builders' totals of the game
	found->second->Release();
	SetCommandObserver(skirmishAIId, nullptr);
	armies.erase(found);
	if (armies.empty()) {
		const std::lock_guard<std::mutex> lock(boardsMutex);
		boards.clear();  // the next game's pings start afresh
		news::Clear();
	}
}

}  // namespace reason8
