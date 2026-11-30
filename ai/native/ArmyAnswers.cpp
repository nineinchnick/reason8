/* Reason8 army answers; see ArmyAnswers.h. GPL-2.0-or-later. */

#include "ArmyAnswers.h"

#include "ArmyModel.h"
#include "ArmyState.h"
#include "Governor.h"
#include "LiveEntities.h"
#include "Model.h"

#include "CircuitAI.h"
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
#include <fstream>
#include <iterator>
#include <memory>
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
/* Whether the army model answers threats when the AI option army_model is not
 * given. */
constexpr bool ARMY_DEFAULT_ON = false;
/* Units taken for an answer go back to BARb's manager at the latest this long
 * after they were first taken, whether or not the threat is still open. */
constexpr int ANSWER_LONGEST = 150 * army::SECOND;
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

/* The task of the units of one answer: BARb's player-controlled type, so that
 * BARb's managers leave the units alone (no reevaluation, no retreat) until it
 * hands them back. */
class AnswerTask final : public IUnitTask {
public:
	AnswerTask(circuit::ITaskModule* manager, ArmyAnswers* answers, int threatId)
		: IUnitTask(manager, Priority::HIGH, Type::PLAYER, -1), answers(answers), threatId(threatId) {}

	void Start(CCircuitUnit*) override {}
	void Update() override {}
	void OnUnitIdle(CCircuitUnit*) override {}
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
		const SSkirmishAICallback* engine = Engine();
		const char* option = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "army_model");
		const bool wanted = option == nullptr || *option == '\0' ? ARMY_DEFAULT_ON : std::strcmp(option, "off") != 0;
		const std::string path = Folder() + "/" + ARMY_FILE;
		if (!wanted) {
			Log("off (the AI option army_model): BARb's military manager keeps the army");
			return;
		}
		if (!std::ifstream(path).is_open()) {
			Log(std::string("no army model in ") + ARMY_FILE + ": BARb's military manager keeps the army");
			return;
		}
		std::string error;
		bool loaded = false;
		const auto start = std::chrono::steady_clock::now();
		network = ArmyNetwork::Shared(path, error, loaded);
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		if (!network) {
			Log(std::string("cannot read ") + ARMY_FILE + ": " + error + "; BARb's military manager keeps the army");
			return;
		}
		classes = army::Classes::From(network->Classes());
		const double skill = world->Skill();
		const char* delays = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "reaction_delays");
		if (delays != nullptr && std::strcmp(delays, "off") == 0) {
			Log("no reaction delays (the AI option reaction_delays): the first answer to a threat waits for nothing");
		} else {
			std::ifstream reactionsFile(Folder() + "/" + REACTIONS_FILE);
			const bool hasReactions = reactionsFile.is_open();
			std::string reactionsText((std::istreambuf_iterator<char>(reactionsFile)), std::istreambuf_iterator<char>());
			std::string reactionsError;
			if (!hasReactions || !reactions.Read(reactionsText, skill, reactionsError)) {
				Log(std::string("no reaction delays (") + (hasReactions ? reactionsError : std::string(REACTIONS_FILE) + " missing")
					+ "): the first answer to a threat waits for nothing");
			}
		}
		metalId = engine->getResourceByName(Id(), "Metal");
		on = true;
		SetCommandObserver(Id(), [this](int frame, int topic, const void* data) { CommandSent(frame, topic, data); });
		Log("model " + network->Name() + " (the army model) from " + ARMY_FILE + ": " + std::to_string(network->Weights())
			+ " weights, " + (loaded ? "read in " + Number(seconds) + " s, " + Number(network->Bytes() / 1e6) + " MB"
			                         : "shared with an AI of this process")
			+ "; reaction delays of the band " + (reactions.Band().empty() ? "none" : reactions.Band()));
	}

	bool On() const { return on; }
	bool Ready() const { return circuit->IsInitialized(); }

	void Update(int frame)
	{
		if (!on) {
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
		if (enemyLeft) {
			enemyLeft = false;
			std::unordered_set<int> present;
			for (int id : EnemyIds()) {
				present.insert(id);
			}
			memory.Present(present, frame - 1);
		}
		const int stateFrame = frame - 1;
		if (stateFrame >= 0 && stateFrame % SNAPSHOT_FRAMES == 0) {
			Snapshot(stateFrame);
		}
		std::vector<int> threatIds;
		for (const Threat& threat : threats.All()) {
			threatIds.push_back(threat.id);
		}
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
				if (state.task != nullptr) {
					HandBack(*threat, state, "the threat closed");
				}
				state.pending.reset();
				continue;
			}
			if (state.pending && frame >= state.pending->at) {
				Give(*threat, state, *state.pending, frame);
				state.pending.reset();
			}
			// a threat that began after this frame's update decides one frame late, at
			// its first point, as the table's first point is its first event's frame
			const int point = threat->NextPoint(std::max(state.lastPoint + 1, threat->First()));
			if (point <= frame && frame - point <= 1 && !state.pending) {
				state.lastPoint = point;
				Decide(*threat, state, point);
			} else if (point < frame) {
				state.lastPoint = threat->NextPoint(frame) - army::DECISION_STEP;  // points missed: from the next one
			}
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
			Log("frame " + std::to_string(frame) + ": threat " + std::to_string(threatId) + " " + army::KIND_NAMES[state.kind]
				+ " over: " + std::to_string(state.decisions) + " decisions, " + std::to_string(state.answers) + " answers");
			states.erase(found);
		}
	}

	void UnitDamaged(const SUnitDamagedEvent* event)
	{
		if (!on) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		int attackerTeam = -1;
		if (event->attacker >= 0) {
			if (engine->Unit_getAllyTeam(Id(), event->attacker) == engine->Game_getMyAllyTeam(Id())) {
				return;  // our own or an ally's
			}
			attackerTeam = engine->Unit_getTeam(Id(), event->attacker);
		} else if (event->weaponDefId < 0) {
			return;  // no unit behind it
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		hurt.TeamDamaged(frame);
		if (hurt.FirstHit(event->unit, attackerTeam)) {
			AddHurt(event->unit, frame, HurtEvent::HIT, -1);
		}
	}

	void UnitDestroyed(const SUnitDestroyedEvent* event)
	{
		if (!on) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		bool byEnemy = false;
		if (event->attacker >= 0) {
			byEnemy = engine->Unit_getAllyTeam(Id(), event->attacker) != engine->Game_getMyAllyTeam(Id());
		} else {
			byEnemy = event->weaponDefID >= 0;  // a weapon whose unit the team cannot see
		}
		if (byEnemy) {
			AddHurt(event->unit, engine->Game_getCurrentFrame(Id()), HurtEvent::LOST, event->unit);
		}
		hurt.Forget(event->unit);
		orders.Forget(event->unit);
	}

	void EnemySeen(int enemyId, bool inSight)
	{
		if (!on) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const int frame = engine->Game_getCurrentFrame(Id());
		float position[3];
		engine->Unit_getPos(Id(), enemyId, position);
		const int defId = engine->Unit_getDef(Id(), enemyId);
		const DefFacts* facts = defId >= 0 ? &FactsOf(defId) : nullptr;
		if (facts != nullptr && facts->critter) {
			return;
		}
		const bool sighted = engine->Unit_getHealth(Id(), enemyId) >= 0.f;
		memory.Seen(enemyId, frame, position[0], position[2], sighted, defId, facts == nullptr || facts->moves);
		// a sighting: enemy army entering sight or radar near the team's structures,
		// when the team knows what it is
		if (facts != nullptr && army::SightingClass(classes, facts->unitClass)
			&& NearestStructure(position[0], position[2], -1) <= army::NEAR_BASE) {
			AddEvent(army::SIGHTED, frame, position[0], position[2]);
		}
		(void)inSight;
	}

	void EnemyLeft() { enemyLeft = true; }

	void EnemyDestroyed(int enemyId)
	{
		if (on) {
			memory.Destroyed(enemyId, Engine()->Game_getCurrentFrame(Id()));
		}
	}

	void UnitCreated(int unitId)
	{
		if (on) {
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
		if (!on) {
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
		Log("totals: threats " + kinds + "; decisions " + answered + "; units taken " + std::to_string(totals.taken)
			+ ", handed back " + std::to_string(totals.handedBack) + ", gone " + std::to_string(totals.gone)
			+ ", taken back by BARb " + std::to_string(totals.takenByBarb) + ", held at the end "
			+ std::to_string(totals.heldAtEnd) + "; decisions took " + Number(MeanMilliseconds()) + " ms on average, "
			+ Number(slowest) + " ms at most; " + std::to_string(orders.Steps()) + " army steps");
		on = false;
	}

private:
	/* An answer decided and waiting for the reaction delay, or given now. */
	struct Planned {
		int answer = army::NONE;
		std::vector<int> units;
		float x = 0.f;
		float z = 0.f;
		int command = army::MOVE;
		int at = 0;  // the frame it is given
		int decided = 0;
	};

	struct ThreatState {
		int kind = -1;
		int reactionAt = 0;  // its first answer is given no sooner
		bool answeredOnce = false;
		int lastPoint = -1;
		std::unique_ptr<Planned> pending;
		AnswerTask* task = nullptr;
		std::set<int> units;  // in the task
		int taken = -1;       // when units were first taken
		int decisions = 0;
		int answers = 0;
	};

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }
	int Id() const { return circuit->GetSkirmishAIId(); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 army: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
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
		facts.type = network->TypeIndex(facts.name);
		facts.unitClass = network->ClassOf(facts.type);
		facts.metal = metalId < 0 ? 0.f : engine->UnitDef_getCost(Id(), defId, metalId);
		facts.moves = engine->UnitDef_getSpeed(Id(), defId) > 0.f;
		facts.critter = facts.name.rfind("critter_", 0) == 0;
		return defFacts.emplace(defId, facts).first->second;
	}

	std::vector<int> EnemyIds() const
	{
		std::vector<int> ids(MAX_UNITS);
		// getEnemyUnits lists the enemy in sight only; the samples have radar blips too
		const int count = std::min(Engine()->getEnemyUnitsInRadarAndLos(Id(), ids.data(), MAX_UNITS), MAX_UNITS);
		ids.resize(std::max(count, 0));
		return ids;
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
				Log("frame " + std::to_string(frame) + ": the base is where the commander starts, at " + Number(baseX) + " "
					+ Number(baseZ));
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
		const int kind = army::HurtKind(classes, facts.unitClass, NearestStructure(event.x, event.z, except));
		if (kind >= 0) {
			AddEvent(kind, frame, event.x, event.z);
		}
	}

	void AddEvent(int kind, int frame, float x, float z)
	{
		const auto [threat, began] = threats.Add(kind, frame, x, z);
		if (!began) {
			return;
		}
		ThreatState& state = states[threat->id];
		state.kind = kind;
		std::uniform_real_distribution<double> uniform(0.0, 1.0);
		state.reactionAt = threat->First() + reactions.Draw(kind, uniform(random));
		++totals.threats[kind];
		Log("frame " + std::to_string(Engine()->Game_getCurrentFrame(Id())) + ": threat " + std::to_string(threat->id) + " "
			+ army::KIND_NAMES[kind] + " begins at frame " + std::to_string(frame) + " at " + Number(x) + " " + Number(z)
			+ "; reaction " + Number((state.reactionAt - threat->First()) / static_cast<double>(army::SECOND)) + " s");
	}

	/* The snapshot at the end of `frame`, as the state export takes it: health
	 * drops of the team's units, where the enemy is, and massing enemy army. */
	void Snapshot(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<std::pair<int, int>> health;
		for (int id : TeamIds()) {
			const int defId = engine->Unit_getDef(Id(), id);
			if (defId < 0 || !FactsOf(defId).moves || engine->Unit_isBeingBuilt(Id(), id)) {
				continue;
			}
			const float maxHealth = engine->Unit_getMaxHealth(Id(), id);
			const float now = engine->Unit_getHealth(Id(), id);
			health.emplace_back(id, maxHealth > 0.f ? static_cast<int>(std::floor(100.f * now / maxHealth)) : 0);
		}
		for (const auto& [unitId, dropFrame] : hurt.Snapshot(frame, health)) {
			AddHurt(unitId, dropFrame, HurtEvent::DAMAGED, -1);
		}

		std::unordered_set<int> present;
		std::vector<std::pair<float, float>> armed;
		std::vector<float> armedMetal;
		for (int id : EnemyIds()) {
			present.insert(id);
			float position[3];
			engine->Unit_getPos(Id(), id, position);
			const bool inSight = engine->Unit_getHealth(Id(), id) >= 0.f;
			const int defId = engine->Unit_getDef(Id(), id);
			const DefFacts* facts = defId >= 0 ? &FactsOf(defId) : nullptr;
			if (facts != nullptr && facts->critter) {
				continue;
			}
			memory.Seen(id, frame, position[0], position[2], inSight, defId, facts == nullptr || facts->moves);
			radarPlaces[id] = {position[0], position[2]};
			if (inSight && facts != nullptr && classes.IsArmy(facts->unitClass) && facts->unitClass != classes.scout) {
				armed.emplace_back(position[0], position[2]);
				armedMetal.push_back(facts->metal);
			}
		}
		memory.Present(present, frame);
		for (auto place = radarPlaces.begin(); place != radarPlaces.end();) {
			place = present.count(place->first) > 0 ? std::next(place) : radarPlaces.erase(place);
		}
		if (frame % army::MASSING_STEP != 0 || armed.empty()) {
			return;
		}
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

	/* The entities of a decision point at `stateFrame`, and the threat's size
	 * around (x, z) (reason8.context.army.threat_size). */
	void Gather(int stateFrame, float x, float z, ArmyEntities& entities, ThreatSize& size)
	{
		std::vector<LiveUnit> friendly, enemies;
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
			if (unit.defId >= 0 && FactsOf(unit.defId).critter) {
				continue;  // Gaia's, which the samples leave out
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

	/* The model decides at the decision point `frame` of an open threat. */
	void Decide(const Threat& threat, ThreatState& state, int frame)
	{
		const auto start = std::chrono::steady_clock::now();
		const int stateFrame = frame - 1;
		const int known = std::max(threat.KnownAt(frame), 1);
		const float x = threat.xs[known - 1];
		const float z = threat.zs[known - 1];
		ArmyEntities entities;
		ThreatSize size;
		Gather(stateFrame, x, z, entities, size);
		ArmyInputs inputs;
		inputs.SetThreat(ThreatFeatures(threat, frame, size));
		inputs.frame = frame;
		inputs.baseDx = network::Offset(static_cast<double>(baseX) - x);
		inputs.baseDz = network::Offset(static_cast<double>(baseZ) - z);
		SetVector(inputs, stateFrame);
		ArmySlots slots;
		FillArmyEntities(inputs, slots, x, z, entities, stateFrame);

		const ArmyNetwork::Encoded encoded = network->Encode(inputs);
		const std::vector<float> logits = network->What(encoded);
		std::vector<double> probabilities(logits.size());
		const float largest = *std::max_element(logits.begin(), logits.end());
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
		const bool moves = answer == army::SEND || answer == army::PULL_BACK || answer == army::IN_PLACE;
		Planned planned;
		planned.answer = answer;
		planned.decided = frame;
		if (moves && inputs.counts[army::GROUP_ARMY] > 0) {
			const std::vector<float> given = network->Given(encoded, answer);
			const std::vector<float> unitLogits = network->Units(encoded, given, inputs);
			std::array<bool, army::MAX_ARMY> chosen{};
			int best = 0;
			for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
				chosen[slot] = unitLogits[slot] > 0.f;  // more than an even chance
				if (unitLogits[slot] > unitLogits[best]) {
					best = slot;
				}
			}
			if (std::none_of(chosen.begin(), chosen.end(), [](bool yes) { return yes; })) {
				chosen[best] = true;  // a move needs a unit: the most likely one
			}
			for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
				if (chosen[slot]) {
					planned.units.push_back(slots.ids[army::GROUP_ARMY][slot]);
				}
			}
			const ArmyNetwork::Placed placed = network->Where(encoded, given, inputs, chosen);
			const int anchor = static_cast<int>(
				std::max_element(placed.anchorLogits.begin(), placed.anchorLogits.end()) - placed.anchorLogits.begin());
			const std::vector<float> cells = network->Cells(placed, anchor);
			const int cell = static_cast<int>(std::max_element(cells.begin(), cells.end()) - cells.begin());
			const std::pair<float, float> offset = army::CellOffset(cell);
			planned.x = x + placed.anchorPlaces[anchor].first + offset.first;
			planned.z = z + placed.anchorPlaces[anchor].second + offset.second;
			const std::vector<float> command = network->Command(placed);
			planned.command = command[army::ATTACK_MOVE] > command[army::MOVE] ? army::ATTACK_MOVE : army::MOVE;
		} else if (moves) {
			answer = army::NONE;  // no army to move
			planned.answer = answer;
		}
		const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		Timed(milliseconds);
		++state.decisions;
		++totals.decided[answer];
		std::string line = "frame " + std::to_string(frame) + ": threat " + std::to_string(threat.id) + " "
			+ army::KIND_NAMES[threat.kind] + ": decided " + ANSWER_NAMES[answer] + " (";
		for (int index = 0; index < army::ANSWERS; ++index) {
			line += std::string(index == 0 ? "" : " ") + ANSWER_NAMES[index] + " " + Number(probabilities[index]);
		}
		line += ") in " + Number(milliseconds) + " ms";
		Log(line);
		LogInputs(threat, frame, inputs, slots);
		if (planned.units.empty()) {
			return;
		}
		planned.at = state.answeredOnce ? frame : std::max(frame, state.reactionAt);
		if (planned.at > frame) {
			Log("frame " + std::to_string(frame) + ": threat " + std::to_string(threat.id) + ": " + ANSWER_NAMES[answer]
				+ " waits for the reaction until frame " + std::to_string(planned.at));
			state.pending = std::make_unique<Planned>(planned);
			return;
		}
		Give(threat, state, planned, frame);
	}

	/* Takes the answer's units from BARb's manager (or another answer) and gives
	 * them the command in this frame: one action. */
	void Give(const Threat& threat, ThreatState& state, const Planned& planned, int frame)
	{
		state.answeredOnce = true;
		circuit::CMilitaryManager* military = circuit->GetMilitaryManager();
		if (state.task == nullptr) {
			state.task = new AnswerTask(military, this, threat.id);  // its first reference is ours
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
				const bool ours = other != unitThreat.end() && states.count(other->second) > 0
					&& states[other->second].task == task;
				const IUnitTask::Type type = task->GetType();
				if (unit->GetManager() != military
					|| (!ours && type != IUnitTask::Type::FIGHTER && type != IUnitTask::Type::IDLE)) {
					++skipped;  // being built, retreating to repair, or not the army's
					continue;
				}
				if (ours) {
					states[other->second].units.erase(unitId);  // the latest answer has it
					++moved;
				} else {
					++totals.taken;  // from BARb's manager
				}
				military->AssignTask(unit, state.task);  // out of its task, into ours
				state.units.insert(unitId);
				unitThreat[unitId] = threat.id;
			}
			given.push_back(unit);
		}
		if (given.empty()) {
			Log("frame " + std::to_string(frame) + ": threat " + std::to_string(threat.id) + ": " + ANSWER_NAMES[planned.answer]
				+ " given to no unit: " + std::to_string(skipped) + " could not be taken");
			ReleaseIfEmpty(state);
			return;
		}
		if (state.taken < 0) {
			state.taken = frame;
		}
		++state.answers;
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
		const char* verbs[] = {"sends", "pulls back", "moves in place"};
		Log("frame " + std::to_string(frame) + ": threat " + std::to_string(threat.id) + " " + army::KIND_NAMES[threat.kind]
			+ ": " + verbs[planned.answer] + " " + std::to_string(given.size()) + " units (" + ids + ") to " + Number(place.x)
			+ " " + Number(place.z) + " by " + (planned.command == army::ATTACK_MOVE ? "attack-move" : "move") + ", decided at frame "
			+ std::to_string(planned.decided) + ", " + std::to_string(frame - threat.First()) + " frames after the threat began"
			+ (unreachable > 0 ? "; " + std::to_string(unreachable) + " to the nearest place they reach" : "")
			+ (skipped > 0 ? "; " + std::to_string(skipped) + " not taken" : "")
			+ (moved > 0 ? "; " + std::to_string(moved) + " from another answer" : ""));
	}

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
		Log("frame " + std::to_string(Engine()->Game_getCurrentFrame(Id())) + ": threat " + std::to_string(threat.id) + " "
			+ army::KIND_NAMES[state.kind] + ": hands back " + std::to_string(returned) + " units (" + why + ")"
			+ (gone > 0 ? "; " + std::to_string(gone) + " gone" : "")
			+ (elsewhere > 0 ? "; " + std::to_string(elsewhere) + " already with BARb" : ""));
		released.push_back(state.task);  // released next frame, not from within an event of it
		state.task = nullptr;
		state.taken = -1;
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
			Log("decisions take " + Number(MeanMilliseconds()) + " ms on average, " + Number(slowest) + " ms at most, of "
				+ std::to_string(timedDecisions));
		}
	}

	double MeanMilliseconds() const { return timedDecisions > 0 ? totalMilliseconds / timedDecisions : 0.0; }

	/* One line with a decision's inputs as the network got them, for `reason8 bot
	 * check` to compare with the army table built from the state export. */
	void LogInputs(const Threat& threat, int frame, const ArmyInputs& inputs, const ArmySlots& slots) const
	{
		std::ostringstream line;
		char centre[64];
		std::snprintf(centre, sizeof(centre), "%.2f %.2f", slots.centreX, slots.centreZ);
		line << "frame " << frame << ": threat " << threat.id << " " << army::KIND_NAMES[threat.kind] << ": inputs at "
			 << centre << "; threat";
		for (float value : inputs.threat) {
			line << " " << Number(value);
		}
		line << "; base " << inputs.baseDx << " " << inputs.baseDz << "; vector " << (inputs.hasVector ? 1 : 0) << " "
			 << Number(inputs.vectorAge);
		for (int code : inputs.categorical) {
			line << " " << code;
		}
		line << "; army";
		for (int slot = 0; slot < inputs.counts[army::GROUP_ARMY]; ++slot) {
			line << " " << slots.ids[army::GROUP_ARMY][slot] << ":" << inputs.armyType[slot] << ":" << inputs.armyDx[slot] << ":"
				 << inputs.armyDz[slot] << ":" << int(inputs.armyHealth[slot]) << ":" << int(inputs.armyOrder[slot]) << ":"
				 << inputs.armyOrderDx[slot] << ":" << inputs.armyOrderDz[slot] << ":" << int(inputs.armyOrderAge[slot]) << ":"
				 << int(inputs.armyGroup[slot]);
		}
		line << "; enemies";
		for (int slot = 0; slot < inputs.counts[army::GROUP_ENEMIES]; ++slot) {
			line << " " << slots.ids[army::GROUP_ENEMIES][slot] << ":" << inputs.enemiesType[slot] << ":" << inputs.enemiesDx[slot]
				 << ":" << inputs.enemiesDz[slot] << ":" << int(inputs.enemiesHealth[slot]) << ":" << int(inputs.enemiesFlags[slot]);
		}
		line << "; hurt";
		for (int slot = 0; slot < inputs.counts[army::GROUP_HURT]; ++slot) {
			line << " " << slots.ids[army::GROUP_HURT][slot] << ":" << int(inputs.hurtClass[slot]) << ":" << inputs.hurtDx[slot]
				 << ":" << inputs.hurtDz[slot] << ":" << int(inputs.hurtAge[slot]) << ":" << int(inputs.hurtFlags[slot]);
		}
		line << "; remembered";
		for (int slot = 0; slot < inputs.counts[army::GROUP_REMEMBERED]; ++slot) {
			line << " " << slots.ids[army::GROUP_REMEMBERED][slot] << ":" << inputs.rememberedType[slot] << ":"
				 << inputs.rememberedDx[slot] << ":" << inputs.rememberedDz[slot] << ":" << int(inputs.rememberedAge[slot]) << ":"
				 << int(inputs.rememberedFlags[slot]);
		}
		line << "; allies";
		for (int slot = 0; slot < inputs.counts[army::GROUP_ALLIES]; ++slot) {
			line << " " << slots.ids[army::GROUP_ALLIES][slot] << ":" << inputs.alliesType[slot] << ":" << inputs.alliesDx[slot]
				 << ":" << inputs.alliesDz[slot] << ":" << int(inputs.alliesHealth[slot]);
		}
		Log(line.str());
	}

	struct Structure {
		int id;
		float x, z;
	};

	CCircuitAI* circuit;
	ArmyWorld* world;
	std::mt19937 random;
	bool on = false;
	std::shared_ptr<const ArmyNetwork> network;
	army::Classes classes;
	ThreatReactions reactions;
	int metalId = -1;
	float baseX = 0.f, baseZ = 0.f;  // the team's start
	bool baseKnown = false;
	std::unordered_map<int, DefFacts> defFacts;
	ThreatBook threats;
	HurtLog hurt;
	OrderLog orders;
	EnemyMemory memory;
	bool enemyLeft = false;
	std::unordered_map<int, std::pair<float, float>> radarPlaces;  // the enemy at the last snapshot
	std::map<int, ThreatState> states;      // by threat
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
		long taken = 0;
		long handedBack = 0;
		long gone = 0;
		long takenByBarb = 0;
		long heldAtEnd = 0;
	} totals;
};

void AnswerTask::OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*)
{
	answers->UnitGone(unit->GetId(), threatId);
	RemoveAssignee(unit);
}

std::unordered_map<int, std::unique_ptr<ArmyAnswers>> armies;

ArmyAnswers* Find(int skirmishAIId)
{
	const auto found = armies.find(skirmishAIId);
	// nothing once BARb's managers are gone (it resigned) or before they exist
	return found == armies.end() || !found->second->On() || !found->second->Ready() ? nullptr : found->second.get();
}

}  // namespace

bool StartArmy(CCircuitAI* circuit, ArmyWorld* world)
{
	auto& answers = armies[circuit->GetSkirmishAIId()];
	answers = std::make_unique<ArmyAnswers>(circuit, world);
	return answers->On();
}

void ArmyUpdate(int skirmishAIId, int frame)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->Update(frame);
	}
}

void ArmyUnitDamaged(int skirmishAIId, const SUnitDamagedEvent* event)
{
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

void ArmyEnemyDestroyed(int skirmishAIId, int enemyId)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->EnemyDestroyed(enemyId);
	}
}

void ArmyUnitCreated(int skirmishAIId, int unitId)
{
	if (ArmyAnswers* answers = Find(skirmishAIId)) {
		answers->UnitCreated(unitId);
	}
}

void ReleaseArmy(int skirmishAIId)
{
	const auto found = armies.find(skirmishAIId);
	if (found == armies.end()) {
		return;
	}
	found->second->Release();
	SetCommandObserver(skirmishAIId, nullptr);
	armies.erase(found);
}

}  // namespace reason8
