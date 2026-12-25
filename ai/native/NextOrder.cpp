/* Reason8 next order; see NextOrder.h. GPL-2.0-or-later. */

#include "NextOrder.h"

#include "ArmyAnswers.h"
#include "Choice.h"
#include "Events.h"
#include "FactoryCounts.h"
#include "FactoryExit.h"
#include "FactoryHelp.h"
#include "FactoryLooks.h"
#include "FriendlyFrames.h"
#include "Governor.h"
#include "LiveEntities.h"
#include "Model.h"
#include "ModelInputs.h"
#include "OrderBook.h"
#include "OwnOrders.h"
#include "PlacesAndTargets.h"
#include "Policy.h"
#include "Sha256.h"
#include "SharingLive.h"
#include "SiteSearch.h"
#include "Timing.h"
#include "UnitClasses.h"

#include "CircuitAI.h"
#include "map/InfluenceMap.h"
#include "map/MapManager.h"
#include "module/BuilderManager.h"
#include "module/EconomyManager.h"
#include "module/FactoryManager.h"
#include "resource/EnergyManager.h"
#include "resource/MetalManager.h"
#include "setup/SetupManager.h"
#include "spring/SpringCallback.h"
#include "spring/SpringMap.h"
#include "task/RetreatTask.h"
#include "task/UnitTask.h"
#include "task/builder/BuilderTask.h"
#include "module/TaskModule.h"
#include "terrain/TerrainData.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"
#include "unit/action/DGunAction.h"
#include "util/Utils.h"
#include "util/math/Geometry.h"

#include "Feature.h"
#include "FeatureDef.h"
#include "MoveData.h"
#include "Pathing.h"
#include "Unit.h"
#include "WrappFeature.h"
#include "WrappUnit.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"
#include "angelscript/include/angelscript.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <tuple>
#include <unordered_set>
#include <iterator>
#include <utility>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using circuit::CCircuitDef;
using circuit::CCircuitUnit;
using circuit::IBuilderTask;
using circuit::IUnitTask;

/* The neural policy in the AI's folder (ONNX Runtime bundle reason8/policy.r8onnx),
 * copied there by `reason8 bot build`: it decides when it is there (ADR 0006, ADR 0008). */
const char* const POLICY_FILE = "reason8/policy.r8onnx";
/* How many units a player's factory order makes, by unit type and phase, written
 * by `reason8 bot build` (FactoryCounts.h); without it a factory order makes one. */
const char* const FACTORY_COUNTS_FILE = "reason8/factory_counts.txt";
/* Answers listed in a decision's event. */
constexpr std::size_t LOGGED_ANSWERS = 5;
/* The inputs of every this many decisions of a team are logged, from the first,
 * for `reason8 bot check` to compare with the state export. */
constexpr int INPUTS_LOGGED_EVERY = 4;
/* The state export writes the resources every this many frames, at the end of
 * the frame; the table takes the last line before the order's frame. */
constexpr int ECONOMY_FRAMES = 30;
/* The quantile of skill in training the bot plays with when the AI option skill
 * is not set (ADR 0007: high, but inside the range seen in training). */
const char* const DEFAULT_SKILL_QUANTILE = "0.9";
/* When the table model decides (no neural policy), a builder helps build a
 * structure of the type it was ordered when the team is building one this
 * close to it: the distance within which BARb's builders assist a factory
 * (CEconomyManager::CheckMobileAssistRequired). Any factory under
 * construction is helped, wherever it is. */
constexpr float HELP_DISTANCE = 600.f;
/* The most answers one decision tries before falling back. */
constexpr int MAX_DRAWS = 10;
/* When no answer the decision drew can be given, this many of the most likely
 * answers that can be given at all are tried, at 5% or not, before the
 * builder waits. */
constexpr int FALLBACK_TRIES = 5;
/* A usual metal spot is the game's metal spot this close to it. */
constexpr float USUAL_SPOT_RADIUS = 200.f;
/* How far the centre moves from the builder when a site is chosen again
 * after the engine refused one. */
constexpr float SITE_SHIFT = 256.f;
/* A builder that can move looks for the target of a job this far around it:
 * about 40 s of a construction bot's travel, within BARb's 20 to 60 s. */
constexpr float JOB_RADIUS = 1500.f;
/* A builder is at a job when it is within its build distance plus the
 * target's radius plus this slack for elevation, turning, and pathing. */
constexpr float REACH_MARGIN = 64.f;
/* How far the middle of a builder's model, which the engine tells, can be from
 * the base it measures the build range from: one of its squares. */
constexpr float BUILD_RANGE_SLACK = 8.f;
/* The most waypoints read of one such path: more than its straight line has
 * squares. The engine repeats the last one for ever. */
constexpr int WAYPOINTS_READ = 200;
/* How many of a unit's commands are read to see whether its order's command
 * is with it: the engine may put a command of its own before it (a feature
 * to reclaim on the site, a move out of another builder's way). */
constexpr int FOLLOWED_COMMANDS = 8;
/* The reason logged for an order that ended within a second. */
const char* const AT_ONCE_REASON = "its order ended at once";
/* The policy's entities of every this many decisions of a team are logged,
 * from the first, for `reason8 bot check` to compare with the state export. */
constexpr int ENTITIES_LOGGED_EVERY = 32;
/* The most orders of one batch the bot gives unless the AI option batch_cap
 * says otherwise (the policy was trained on at most 16): later orders follow
 * from the policy's own earlier ones, whose mistakes carry on, and the
 * builder is not decided for again until the batch is done. */
constexpr int BATCH_CAP = 16;
/* A structure's place: the cells around the policy's most likely anchors are
 * tried in the order of their joint probability, at most this many of each. */
constexpr int ANCHORS_TRIED = 3;
constexpr int PLACES_TRIED = 64;
/* SiteSearchBudget limits one decision (including redraws and batch
 * orders) or one order placed again, and all searches in a frame. A
 * failed search of POLICY_SITE_RADIUS or more around a place (a square of
 * UNPLACEABLE_CELL) holds back that type for the same mobility class for
 * UNPLACEABLE_FRAMES: 10 s, two decisions of a builder that waits. A builder
 * whose order was refused for the budget
 * waits SEARCH_REFUSED_WAIT_FRAMES, not NOTHING_WAIT_FRAMES: the site may be
 * free to search next frame. */
constexpr std::int64_t SEARCH_PLACES_PER_DECISION = 60000;
constexpr std::int64_t SEARCH_PLACES_PER_FRAME = 80000;
/* A search remembered as finding nothing stands for searches from within this
 * of its centre: four squares of BARb's blocking map. */
constexpr float UNPLACEABLE_NEAR = 64.f;
/* An order whose placing again the search budget refused is placed again the
 * next frame, at most this many times (1 s), without using a place attempt. */
constexpr int SEARCH_RETRIES = 30;
constexpr int SEARCH_REFUSED_WAIT_FRAMES = 30;
constexpr float UNPLACEABLE_CELL = 512.f;
constexpr int UNPLACEABLE_FRAMES = 10 * 30;
/* Most features a team can see, for the buffer of getFeatures. */
constexpr int MAX_FEATURES_SEEN = 30000;
/* Why an order cannot be given when the budget refused a site search for it:
 * not that there is no site, which no search said. */
const char* const SEARCH_REFUSED_REASON = "the site search budget of this decision or frame is used up";
/* Why an assist cannot be given when the only targets were factories that
 * are not the bottleneck (FactoryHelp.h). */
const char* const NO_FACTORY_NEEDS_HELP = "no factory needs help and nothing is under construction";
/* The engine's command ids a builder's work is read from (the state export's
 * work lines read the engine's worker task). */
constexpr int CMD_GUARD_ID = 25;
constexpr int CMD_REPAIR_ID = 40;
constexpr int CMD_RECLAIM_ID = 90;
constexpr int CMD_RESTORE_ID = 110;
constexpr int CMD_RESURRECT_ID = 125;
constexpr int CMD_CAPTURE_ID = 130;
/* The state of a factory's repeat switch. */
constexpr int CMD_REPEAT_ID = 115;
/* The time decisions take is logged every this many decisions of a team:
 * the whole decision, from the idle builder to the orders given, batch and
 * places included, and the time all decisions of one frame take. */
constexpr int TIMES_LOGGED_EVERY = 512;
/* A decision that takes this long writes where its time went (slow_decision):
 * a hitch a player would see. */
constexpr double SLOW_DECISION_MS = 50.0;
/* Sentinel frame for uninitialized or invalidated per-frame caches (frame -1
 * can occur during AI initialization before frame 0). */
constexpr int NO_CACHED_FRAME = std::numeric_limits<int>::min();
/* The option of a command queued after the unit's others (shift). */
constexpr short SHIFT_OPTION = 32;

std::string Rounded(float probability)
{
	char text[16];
	std::snprintf(text, sizeof(text), "%.2f", probability);
	return text;
}

std::string Number(double value)
{
	char text[32];
	std::snprintf(text, sizeof(text), "%.9g", value);
	return text;
}

float Probability(float logit) { return 1.f / (1.f + std::exp(-logit)); }

std::optional<float> Probability(const std::optional<float>& logit)
{
	return logit ? std::optional(Probability(*logit)) : std::nullopt;
}

/* The neural policy behind the model interface (ADR 0006): the answers of
 * the first order of a batch, and those of each later one, from the inputs
 * the library gathers from the game (NextOrders::GatherPolicy); then, once an
 * answer is chosen, the heads that point at its target, spot or place, and
 * the stop answer. */
class PolicyModel final : public AnswerModel {
public:
	using Gather = std::function<void(const IdleBuilder&, Inputs&, PolicyInputs&, EntitySlots&)>;

	/* The heads of one order given its answer. */
	struct Heads {
		int answer = -1;
		std::vector<float> given;
		float stop = 0.f;  // the probability that this is the last order of the batch
		std::vector<float> facing, targets, spots, anchors;
		// when this is the last order of a look at a factory, the probabilities that the
		// look takes the place of its queue and that it leaves the factory on repeat;
		// nothing for a policy without these answers
		std::optional<float> replace, repeat;
	};

	/* One decision: its inputs, and the order of the batch it is at. */
	struct Decision {
		IdleBuilder builder;
		Inputs vector;
		PolicyInputs inputs;
		EntitySlots slots;
		PolicyNetwork::Encoded encoded;
		int position = 0;
		PreviousOrder previous;
		float previousX = 0.f;  // the previous order's place, on the map
		float previousZ = 0.f;
		std::vector<float> state;
		std::vector<Heads> heads;  // of the answers tried for this order
	};

	PolicyModel(std::shared_ptr<const PolicyNetwork> network, Gather gather)
		: network(std::move(network)), gather(std::move(gather)) {}

	std::string Name() const override { return network->Name(); }

	Answers Predict(const IdleBuilder& builder) override
	{
		Encode(builder);
		return First();
	}

	/* Reads the situation of the builder: what every answer of the decision
	 * is worked out from. */
	void Encode(const IdleBuilder& builder)
	{
		const auto start = std::chrono::steady_clock::now();
		decision = Decision();
		decision.builder = builder;
		gather(builder, decision.vector, decision.inputs, decision.slots);
		const auto gathered = std::chrono::steady_clock::now();
		decision.encoded = network->Encode(decision.inputs);
		gatherSeconds += std::chrono::duration<double>(gathered - start).count();
		networkSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - gathered).count();
		++decisions;
	}

	/* The probability that the player changes the queue of the running factory
	 * read last; nothing for a policy without this answer. */
	std::optional<float> Change() const { return Probability(decision.encoded.change); }

	/* The answers of the first order for the builder read last. */
	Answers First()
	{
		const auto start = std::chrono::steady_clock::now();
		Answers answers = Next(0, PreviousOrder(), decision.builder.x, decision.builder.z);
		networkSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		return answers;
	}

	/* The answers of order `position` of the batch, after `previous`, which is
	 * at (x, z) on the map. */
	Answers Next(int position, const PreviousOrder& previous, float x, float z)
	{
		decision.position = position;
		decision.previous = previous;
		decision.previousX = x;
		decision.previousZ = z;
		PolicyNetwork::OrderEvaluation order = network->EvaluateOrder(decision.encoded, position, previous);
		decision.state = std::move(order.state);
		decision.heads.clear();
		const std::vector<float>& logits = order.what;
		if (logits.empty() || logits.size() != network->Answers().size()) {
			return {};
		}
		const float largest = std::ranges::max(logits);
		Answers answers;
		answers.reserve(logits.size());
		double total = 0.0;
		for (float logit : logits) {
			total += std::exp(static_cast<double>(logit - largest));
		}
		const std::vector<std::string>& names = network->Answers();
		for (std::size_t index = 0; index < logits.size(); ++index) {
			const double probability = std::exp(static_cast<double>(logits[index] - largest)) / total;
			answers.push_back({names[index], static_cast<float>(probability)});
		}
		return answers;
	}

	/* The heads of the current order given `answer`; null for an answer the policy does not have. */
	const Heads* HeadsFor(const std::string& answer)
	{
		const int index = network->AnswerIndex(answer);
		if (index < 0) {
			return nullptr;
		}
		for (const Heads& heads : decision.heads) {
			if (heads.answer == index) {
				return &heads;
			}
		}
		PolicyNetwork::HeadsEvaluation evaluated = network->EvaluateHeads(decision.encoded, decision.state, index, decision.previous);
		if (evaluated.given.empty() || evaluated.facing.size() < 4 || evaluated.targets.size() != policy::TARGETS
			|| evaluated.spots.size() != policy::MAX_SPOTS || evaluated.anchors.size() != policy::ANCHORS) {
			return nullptr;
		}
		Heads heads;
		heads.answer = index;
		heads.given = std::move(evaluated.given);
		heads.stop = Probability(evaluated.stop);
		heads.replace = Probability(evaluated.replace);
		heads.repeat = Probability(evaluated.repeat);
		heads.facing = std::move(evaluated.facing);
		heads.targets = std::move(evaluated.targets);
		heads.spots = std::move(evaluated.spots);
		heads.anchors = std::move(evaluated.anchors);
		decision.heads.push_back(std::move(heads));
		return &decision.heads.back();
	}

	std::vector<float> Cells(const Heads& heads, int anchor) const
	{
		return network->Cells(decision.encoded, heads.given, anchor);
	}

	const Decision& Current() const { return decision; }
	const PolicyNetwork& Network() const { return *network; }

	/* Mean milliseconds of a decision: gathering its inputs, and the network. */
	double GatherMilliseconds() const { return decisions == 0 ? 0.0 : 1000.0 * gatherSeconds / decisions; }
	double NetworkMilliseconds() const { return decisions == 0 ? 0.0 : 1000.0 * networkSeconds / decisions; }
	int Decisions() const { return decisions; }

private:
	std::shared_ptr<const PolicyNetwork> network;
	Gather gather;
	Decision decision;
	double gatherSeconds = 0.0;
	double networkSeconds = 0.0;
	int decisions = 0;
};

/* What the library knows of a unit type for the inputs. */
struct UnitFacts {
	std::string name;
	std::string kind;  // a builder kind of Model.h
	bool moves = false;
	bool canFly = false;
	bool isArmed = false;
	bool isStrikeAir = false;  // a bomber or gunship (IsStrikeAir)
	float buildPower = 0.f;
	float metalCost = 0.f;
	int policyType = -1;      // its index among the policy's unit types
	bool isExtractor = false;  // among the policy's extractors
};

/* A feature that does not move: read once, and again when the id has another
 * type or place (the engine gives a freed id to a new feature once the others
 * run out). */
struct FeatureFacts {
	float x = 0.f;
	float z = 0.f;
	int defId = -1;
	int wreck = -1;  // the policy's type index of what it is resurrected as, -1 for none
};

/* A place for a structure and its facing; the place is invalid when there is none. */
using Site = FacedSite<springai::AIFloat3>;

/* What a look at a factory does with its queue besides its orders. */
struct QueueChange {
	bool replaces = false;       // its units are taken out before the new ones go in
	std::optional<bool> repeat;  // the repeat it leaves, nothing for a policy that does not say
};

class NextOrders final : public ArmyWorld {
public:
	explicit NextOrders(CCircuitAI* circuit) : circuit(circuit), random(std::random_device()())
	{
		// the model decides whenever the AI's folder has the policy and it can be
		// read; `reason8 bot build --limits-only` installs none, and BARb decides
		std::string why = std::string("no ") + POLICY_FILE + " in the AI's folder";
		on = HasFile(POLICY_FILE) && LoadModel(why);  // at the start, while the game loads
		if (on) {
			for (CCircuitDef& def : circuit->GetCircuitDefs()) {
				if (def.IsRoleComm()) {
					// BARb's hard behaviour.json sets commander retreat to 0.6; raise
					// it here so BARb's own RetreatTask, WaitTask and IdleTask agree
					// with COMMANDER_RETREAT_HEALTH and do not abort retreats early.
					def.SetRetreat(EffectiveRetreatThreshold(true, def.GetRetreat()));
				}
			}
			sharer = StartSharing(circuit, [this](const std::string& position, const std::string& role) {
				SetStart(position, role);  // the tech seat's, as the model's inputs have a player's who sits there
			});
		} else {
			const std::string text = why + ": BARb decides every order";
			Log(text);
			Event(events::Kind::notice).Str("code", "no_model").Str("text", text);
		}
	}

	/* Called on every frame before the AI handles it: the economy of whole seconds,
	 * as the state export writes it, and the model's orders whose task has lasted
	 * long enough to be carried out. */
	void Update(int frame)
	{
		leaving = -1;  // a unit given away that had no task of ours
		if (!on) {
			return;
		}
		InvalidateEntityCaches();
		FollowCommands(frame);
		Watch(frame);
		if (sharer != nullptr) {
			sharer->Update(frame);
		}
		for (const OrderBook::Order& order : book.Due(frame)) {
			CarriedOut(order, frame);
		}
		for (auto unit = idle.begin(); unit != idle.end();) {  // busy since before this frame, or gone
			const bool busy = unit->second.busyFrom >= 0 && unit->second.busyFrom < frame;
			unit = busy || circuit->GetTeamUnit(unit->first) == nullptr ? idle.erase(unit) : std::next(unit);
		}
		std::vector<int> retried;  // placing again the budget refused, due now
		for (auto retry = placeRetries.begin(); retry != placeRetries.end();) {
			if (frame < retry->second) {
				++retry;
				continue;
			}
			retried.push_back(retry->first);
			retry = placeRetries.erase(retry);
		}
		for (int unitId : retried) {  // may be refused again, and enter placeRetries again
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			const auto found = orders.find(unitId);
			if (unit != nullptr && found != orders.end() && unit->GetTask() == found->second.task) {
				OrderOver(unit, found->second.task);
			}
		}
		if (frame % ECONOMY_FRAMES == 1) {
			// what the AI reads at the start of a frame is the state at the end of the
			// frame before, the one the export writes a resource line for
			lastSecond = ReadEconomy(frame - 1);
		}
		if (policyModel != nullptr || snapshots) {
			// likewise, the export's snapshot of the frame before, or its position line
			if (frame % SNAPSHOT_FRAMES == 1) {
				Snapshot(frame - 1, true);
			} else if (frame % POSITION_FRAMES == 1 && EachSecond()) {
				Snapshot(frame - 1, false);
			}
		}
	}

	/* The engine finished a command of `unitId`, told by its topic among the
	 * AI's commands (the event has no other id): when it is of the unit's order,
	 * the order's command was with the unit, however briefly (a job with nothing
	 * to do, a place the engine refuses at once), so the idle event that follows
	 * is the order's. */
	void CommandFinished(int unitId, int topic)
	{
		const auto found = orders.find(unitId);
		if (found != orders.end()) {
			Given& given = found->second;
			if (topic == COMMAND_UNIT_D_GUN || topic == COMMAND_UNIT_D_GUN_POS) {
				given.dGunShot.Finished(Engine()->Game_getCurrentFrame(Id()));
				return;
			}
			reason8::CommandFinished(given.order, given.batch, CommandIdOfTopic(topic));
			if (given.queue.remaining == 0 || given.queue.interrupted) {
				return;
			}
			// Recoil has popped the command and can finish the next one
			// before Update. Refresh the sites now so a natural Shift waypoint
			// has no builds left to cancel, even if it expires immediately.
			if (topic == COMMAND_UNIT_BUILD) {
				FollowConstruction(given, Engine()->Game_getCurrentFrame(Id()), GovernorHolds(Id(), unitId));
			} else if (topic == COMMAND_UNIT_MOVE && !GovernorHolds(Id(), unitId)
				&& Engine()->Unit_getCurrentCommands(Id(), unitId) == 0) {
				Interrupted(given, given.queue.ReplacedByMove(), Engine()->Game_getCurrentFrame(Id()));
			}
		}
	}

	/* An idle event of one of the team's units: it is idle until it gets an order. */
	void UnitIdle(int unitId)
	{
		if (!on) {
			return;
		}
		friendlyCache.frame = NO_CACHED_FRAME;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		idle[unitId] = {frame, -1};
		if ((policyModel != nullptr || snapshots) && circuit->IsInitialized()) {
			// the export writes an idle line, with the unit's place, for builders and
			// factories only
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId >= 0 && FactsOf(defId).buildPower > 0.f) {
				SeenLine(unitId, frame);
			}
		}
	}

	bool IsOn() { return on; }

	/* See NextOrderFriendlyFrames. */
	std::span<const int> ReadFramesForBarb()
	{
		return framesForBarb.Read(Engine(), Id(), on, circuit->GetLastFrame(), dyingUnits);
	}

	/* See NextOrderAddedFrame. */
	bool AddedFrame(int unitId) const { return framesForBarb.Has(unitId); }

	/* The army answers read the units as the state export has them: its
	 * snapshots are kept from now on while the policy decides, and its
	 * position lines too for an army model of state format 8 (`eachSecond`). */
	void KeepSnapshots(bool eachSecond) override
	{
		snapshots = on;
		armyEachSecond = on && eachSecond;
	}

	// ArmyWorld
	const Inputs* LastVector(int atOrBefore, int& stateFrame) const override
	{
		// a decision of this very frame is after the army's state: the one before it
		const bool last = lastVectorFrame >= 0 && lastVectorFrame <= atOrBefore;
		stateFrame = last ? lastVectorFrame : previousVectorFrame;
		if (last) {
			return &lastVector;
		}
		return previousVectorFrame >= 0 && previousVectorFrame <= atOrBefore ? &previousVector : nullptr;
	}
	double Skill() const override { return skill; }
	void ReadUnits(int stateFrame, std::vector<LiveUnit>& friendly, std::vector<LiveUnit>& enemies) override
	{
		std::vector<Extractor> extractors;
		ReadFriendly(friendly, extractors, stateFrame, armyEachSecond);
		ReadEnemies(enemies, extractors, stateFrame, armyEachSecond, true);
	}

	std::string Decide(CCircuitUnit* unit)
	{
		if (!on || unit == nullptr || !model) {  // `on` only once the policy is read
			return "";
		}
		const IdleBuilder builder = BuilderOf(unit);
		if (const std::optional<OrderBook::Order> previous = book.TakePending(builder.unitId)) {
			CarriedOut(*previous, builder.frame);  // its task did not end at once, and it is idle again
		}

		last = {builder, model->Predict(builder)};
		const std::string chosen = Choose(unit->GetCircuitDef(), "");
		LogDecision(builder);
		return chosen;
	}

	IdleBuilder BuilderOf(CCircuitUnit* unit) const
	{
		CCircuitDef* def = unit->GetCircuitDef();
		IdleBuilder builder;
		builder.skirmishAIId = Id();
		builder.teamId = circuit->GetTeamId();
		builder.unitId = unit->GetId();
		builder.unit = def->GetDef()->GetName();
		builder.kind = Kind(def);
		builder.buildPower = def->GetWorkerTime();
		builder.frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(builder.frame);
		builder.x = position.x;
		builder.z = position.z;
		return builder;
	}

	/* What the policy read for a decision, of every few decisions. */
	void LogDecision(const IdleBuilder& builder)
	{
		if (logInputs && policyModel != nullptr && decisions % INPUTS_LOGGED_EVERY == 0) {
			LogInputs(builder, policyModel->Current().vector);
		}
		entitiesLogged = logInputs && policyModel != nullptr && decisions % ENTITIES_LOGGED_EVERY == 0;
		if (entitiesLogged) {
			LogEntities(builder);
		}
		if (policyModel != nullptr && policyModel->Decisions() % (ENTITIES_LOGGED_EVERY * 8) == 1) {
			Event(events::Kind::policy_times)
				.Num("gather_ms", policyModel->GatherMilliseconds())
				.Num("network_ms", policyModel->NetworkMilliseconds())
				.Int("decisions", policyModel->Decisions());
		}
		++decisions;
	}

	/* How many units count towards the reaction delay (reaction.as): only
	 * finished sites for interrupted construction, 1 for a BARb task. Asked while
	 * the task ends, after the order is gone. */
	int OrderUnits(IUnitTask* task) const
	{
		return task != nullptr && task == endedTask ? endedUnits : 1;
	}

	/* The order `order` that Decide chose for the unit cannot be given (`reason`):
	 * when the site-search budget refused it, we did not learn that no site
	 * exists, so it is not held back and nothing else is drawn in this
	 * exhausted decision: the unit waits for a fresh budget. Otherwise it is
	 * held back as an order not carried out is, and the choice is drawn again
	 * in the same decision, from the same answers without it and without the
	 * others held back, rescaled, as if the mask had removed it (ADR 0007).
	 * Returns the order drawn, or "" when none is left or the unit waits. */
	std::string DecideWithout(CCircuitUnit* unit, const std::string& order, const std::string& reason)
	{
		if (!on || unit == nullptr) {
			return "";
		}
		const int frame = circuit->GetLastFrame();
		const bool isSameDecision = last.builder.unitId == unit->GetId() && last.builder.frame == frame;
		const FailureAction action = DecisionFailure(isSameDecision, reason == SEARCH_REFUSED_REASON);
		Fail(unit->GetId(), order, reason, action.then, action.holdFrames);
		return action.continueDecision ? Choose(unit->GetCircuitDef(), "drawn again: ") : "";
	}

	/* BARb gave `task` to a unit the model did not decide for: an order of the bot
	 * all the same, for the order history. */
	void BarbOrdered(CCircuitUnit* unit, IUnitTask* task)
	{
		if (!on || unit == nullptr) {
			return;
		}
		const std::string answer = AnswerOf(task);
		if (answer.empty() || KeepsTask(unit, task)) {
			return;
		}
		const int frame = circuit->GetLastFrame();
		history.Record(unit->GetId(), answer, frame);
		Busy(unit->GetId(), frame);
		IdleBuilder builder;
		builder.unitId = unit->GetId();
		builder.unit = unit->GetCircuitDef()->GetDef()->GetName();
		builder.kind = Kind(unit->GetCircuitDef());
		builder.frame = frame;
		Unit(Event(events::Kind::barb_ordered), builder).Str("answer", answer);
	}

	/* The start position and its role, found by the script from the usual metal spots
	 * of the map (next_order.as); empty when it has none. */
	void SetStart(const std::string& position, const std::string& role)
	{
		startPosition = position;
		startRole = role;
	}

	/* A start position of the AI's map and its role, from the script's table
	 * (next_order.as): the seats of the team, for the sharing (SharingLive.h). */
	void Seat(const std::string& position, float x, float z, const std::string& role)
	{
		if (sharer != nullptr) {
			sharer->Seat(position, x, z, role);
		}
	}

	/* A usual metal spot of the AI's map and position, in the order players take
	 * them, from the script (next_order.as): the nearest-candidate rule takes them
	 * first. */
	void UsualSpot(float x, float z) { usualSpots.push_back({x, z}); }

	/* The start position the script chose (next_order.as), as an event: the
	 * AI's start, the position's usual metal spots, how far the nearest
	 * position's start is and how far from it the spots used may be. */
	void LogStart(float x, float z, int spots, int distance, int reach)
	{
		Event(events::Kind::start_position)
			.Str("map", circuit->GetMap()->GetName())
			.Num("x", x)
			.Num("z", z)
			.Str("position", startPosition)
			.Str("role", startRole)
			.Int("usual_spots", spots)
			.Int("distance", distance)
			.Int("reach", reach);
		if (sharer != nullptr) {
			sharer->Started(x, z);
		}
	}

	/* The AI ends: the decisions' times of the whole game in the events, and
	 * one summary line in the engine log. */
	void Released() override
	{
		sharer.reset();  // leaves its side's board before another game of the process joins it
		if (!on) {
			return;
		}
		LogTimes(true);
		const auto outcome = [this](Outcome which) { return std::to_string(outcomes[static_cast<int>(which)]); };
		if (decisionTimes.Count() > 0) {
			Log("mean decision ms " + Number(decisionMilliseconds / decisionTimes.Count())
				+ ", site search ms per decision: mean " + Number(decisionSearchMilliseconds / decisionTimes.Count())
				+ ", p99 " + Number(decisionSearchTimes.Quantile(0.99)) + ", max " + Number(decisionSearchTimes.Largest()));
		}
		Log("summary: " + std::to_string(decisionTimes.Count()) + " decisions (the model chose " + outcome(Outcome::CHOSEN)
			+ ", below threshold " + outcome(Outcome::BELOW_THRESHOLD) + ", nothing possible "
			+ outcome(Outcome::NOTHING_POSSIBLE) + ", no answers " + outcome(Outcome::NO_ANSWERS) + "), "
			+ std::to_string(ordersGiven) + " orders given, " + std::to_string(ordersCarried) + " carried out, "
			+ std::to_string(waitsGiven)
			+ " waits; a decision takes " + Number(decisionTimes.Quantile(0.5)) + " ms, at most "
			+ Number(decisionTimes.Largest()) + " ms" + (events::On() ? "; the rest is in the event file" : ""));
	}

	/* Decides the next order for an idle builder or factory and gives it: the
	 * model chooses what (Decide), PlacesAndTargets where or on what among the
	 * candidates the game allows, and the task returned sends the commands when it
	 * starts. An order that cannot be given is drawn again without it (ADR 0007);
	 * when the model chooses nothing the builder waits NOTHING_WAIT_FRAMES on a task
	 * of ours, and is decided for again. Returns null only when the model has no
	 * answers for the unit, or BARb is reevaluating one of its own tasks: then BARb
	 * decides. */
	IUnitTask* GiveOrder(CCircuitUnit* unit)
	{
		if (!on || unit == nullptr) {
			return nullptr;
		}
		IUnitTask* task = nullptr;
		TimeDecision(unit, [&] { task = DecideAndGive(unit); });
		return task;
	}

	/* Runs one decision for `unit` and keeps the time it took. */
	template <typename Decision>
	void TimeDecision(CCircuitUnit* unit, Decision decide)
	{
		const auto start = std::chrono::steady_clock::now();
		phases = Phases();
		phases.start = start;
		phases.searchMilliseconds = searchMilliseconds;
		phases.searchPlaces = siteSearches.Charged();
		phases.writeMilliseconds = events::WriteMilliseconds();
		decide();
		const double milliseconds
			= std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		Timed(milliseconds);
		if (milliseconds >= SLOW_DECISION_MS) {
			SlowDecision(unit, milliseconds);
		}
	}

	/* Where the time of one decision went, by its steps, for a slow one. */
	struct Phases {
		std::chrono::steady_clock::time_point start;
		double ended = 0.0;     // the order it was on, ended
		double decided = 0.0;   // the model's answers and the choice
		double prepared = 0.0;  // places and targets, the choices drawn again
		double fellBack = 0.0;
		double batched = 0.0;   // the later orders of a batch
		double searchMilliseconds = 0.0;  // the site searches' total before it
		std::int64_t searchPlaces = 0;
		double writeMilliseconds = 0.0;  // writing the event file, before it
		int draws = 0;
		std::string answer;
	};

	double Since(const Phases& at) const
	{
		return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at.start).count();
	}

	/* A decision that took SLOW_DECISION_MS or more: where its time went. */
	void SlowDecision(CCircuitUnit* unit, double milliseconds)
	{
		UnitOf(Event(events::Kind::slow_decision), unit->GetId())
			.Num("ms", milliseconds)
			.Num("ended_ms", phases.ended)
			.Num("decided_ms", phases.decided - phases.ended)
			.Num("prepared_ms", phases.prepared - phases.decided)
			.Num("fell_back_ms", phases.fellBack - phases.prepared)
			.Num("batched_ms", phases.batched - phases.fellBack)
			.Num("given_ms", milliseconds - phases.batched)
			.Num("search_ms", searchMilliseconds - phases.searchMilliseconds)
			.Int("search_places", siteSearches.Charged() - phases.searchPlaces)
			.Num("write_ms", events::WriteMilliseconds() - phases.writeMilliseconds)
			.Int("draws", phases.draws)
			.Str("answer", phases.answer);
	}

	/* What GiveOrder does, untimed. */
	IUnitTask* DecideAndGive(CCircuitUnit* unit)
	{
		siteSearches.NewDecision(circuit->GetLastFrame());
		decisionSearchRefused = false;
		IUnitTask* current = unit->GetTask();
		if (current != nullptr
			&& (current->GetType() == IUnitTask::Type::BUILDER || current->GetType() == IUnitTask::Type::FACTORY)) {
			return nullptr;  // a unit BARb decides for, whose task BARb reevaluates
		}
		const auto previous = orders.find(unit->GetId());
		if (previous != orders.end()) {  // idle again without our task hearing of it
			const Construction progress = Progress(previous->second);
			if (progress.planned > 0) {
				EndOrder(unit, progress.Outcome(previous->second.queue.interrupted), progress.finished);
			} else {
				EndOrder(unit, previous->second.order.startedUnit >= 0 ? End::UNFINISHED : End::NOTHING_STARTED);
			}
		}
		if (Kind(unit->GetCircuitDef()) == TOWER) {
			// as players play them, left alone to find its own work; the model does not decide for it
			OwnOrder fight = NewOrder(unit, "fight");
			fight.command = Command::FIGHT;
			std::tie(fight.x, fight.z) = TurretFightPlace(fight.x, fight.z,
				circuit::CTerrainManager::GetTerrainWidth(), circuit::CTerrainManager::GetTerrainHeight());
			fight.place = "next to its own place";
			Busy(fight.unitId, fight.givenFrame);  // not idle build power from now on
			return Give(unit, fight);
		}
		if (!WorkAreaOf(unit).isKnown) {
			// whether it is walled in shows once the next frames' paths are found; an order
			// given before that could send it to the wall again
			OwnOrder wait = NewOrder(unit, "");
			wait.command = Command::WAIT;
			wait.untilFrame = wait.givenFrame + SEARCH_REFUSED_WAIT_FRAMES;
			return Give(unit, wait);
		}
		phases.ended = Since(phases);
		std::optional<OwnOrder> order = FirstThatCanBeGiven(unit, Decide(unit));
		if (!order) {
			if (lastOutcome == Outcome::NO_ANSWERS) {
				return nullptr;
			}
			OwnOrder wait = NewOrder(unit, "");
			wait.command = Command::WAIT;
			// a search the budget refused: the site may be searched for next frame
			int frames = decisionSearchRefused ? SEARCH_REFUSED_WAIT_FRAMES : NOTHING_WAIT_FRAMES;
			if (!decisionSearchRefused && IsRezbot(unit->GetCircuitDef())) {
				RezbotWait& waiting = rezbotWaits[unit->GetId()];
				frames = RezbotWaitFrames(++waiting.times);
				waiting.inReach = TargetsInReach(unit);
				waiting.checked = circuit->GetLastFrame();
			}
			wait.untilFrame = wait.givenFrame + frames;
			order = wait;
		} else {
			rezbotWaits.erase(unit->GetId());  // given work
		}
		std::vector<OwnOrder> batch;
		if (policyModel != nullptr && order->command != Command::WAIT) {
			batch = Batch(unit, *order);
		}
		phases.batched = Since(phases);
		batchTaken = BatchTaken();
		return Give(unit, *order, batch, DrawQueueChange(unit, *order, batch));
	}

	/* Looks at the running factories that are due. One that builds its queue over
	 * and over has no idle event to decide at, so the player comes back to it as
	 * players do. */
	void LookAtFactories(int frame)
	{
		if (!on || !looksAtFactories) {
			return;
		}
		factoryLooks.Follow(frame, [this](int factoryId) { return GovernorHolds(Id(), factoryId); });
		for (int factoryId : factoryLooks.Due(frame)) {
			CCircuitUnit* unit = circuit->GetTeamUnit(factoryId);
			const auto found = orders.find(factoryId);
			if (unit == nullptr || found == orders.end() || unit->GetTask() != found->second.task
				|| !IsOnRepeat(factoryId) || QueuedUnits(factoryId).empty()) {
				factoryLooks.Forget(factoryId);  // looked at again once it has new orders
				continue;
			}
			TimeDecision(unit, [&] { LookAtFactory(unit); });
		}
	}

	/* One look at a running factory: the player leaves it alone, or gives it
	 * orders that go behind its queue or take the queue's place. */
	void LookAtFactory(CCircuitUnit* unit)
	{
		const IdleBuilder builder = BuilderOf(unit);
		siteSearches.NewDecision(builder.frame);
		decisionSearchRefused = false;
		if (const std::optional<OrderBook::Order> previous = book.TakePending(builder.unitId)) {
			CarriedOut(*previous, builder.frame);
		}
		policyModel->Encode(builder);
		const std::optional<float> change = policyModel->Change();
		const bool changes = change && Drawn(*change);
		Unit(Event(events::Kind::factory_check, builder.frame), builder)
			.Num("x", builder.x)
			.Num("z", builder.z)
			.Num("p", change.value_or(0.f))
			.Bool("changes", changes);
		LogDecision(builder);
		phases.decided = phases.prepared = phases.fellBack = phases.batched = Since(phases);
		if (!changes) {
			return;
		}
		// whether to change the queue is decided: staying idle is no answer any more
		isLookingAtRunning = true;
		last = {builder, policyModel->First()};
		const std::optional<OwnOrder> order = FirstThatCanBeGiven(unit, Choose(unit->GetCircuitDef(), ""));
		const std::vector<OwnOrder> batch = order ? Batch(unit, *order) : std::vector<OwnOrder>();
		isLookingAtRunning = false;
		if (!order) {
			return;  // it can make nothing the policy wants: its queue stays
		}
		phases.batched = Since(phases);
		batchTaken = BatchTaken();
		Given& given = orders.at(builder.unitId);
		OrderEnded(given.order, End::LOOKED_AGAIN);
		given = {.order = *order, .task = given.task, .batch = batch,
			.queueChange = DrawQueueChange(unit, *order, batch)};
		Record(*order, batch);
		SendOrders(unit, given);
	}

	/* The order of `answer`, the decision's choice, or else of another of its
	 * answers: drawn again while an order cannot be given, and at last the most
	 * likely ones in turn (FallBack). None when nothing can be given. */
	std::optional<OwnOrder> FirstThatCanBeGiven(CCircuitUnit* unit, std::string answer)
	{
		phases.decided = Since(phases);
		phases.answer = answer;
		std::optional<OwnOrder> order;
		for (int drawn = 0; !answer.empty() && drawn < MAX_DRAWS; ++drawn) {
			std::string reason;
			++phases.draws;
			order = Prepare(unit, answer, reason);
			if (order) {
				break;
			}
			answer = DecideWithout(unit, answer, reason);
		}
		phases.prepared = Since(phases);
		if (!order && !answer.empty()) {
			// drawn but never tried: not held back, so the fallback can still try it
			if (book.Dropped(unit->GetId(), answer)) {
				const auto idleUnit = idle.find(unit->GetId());
				if (idleUnit != idle.end() && idleUnit->second.busyFrom == circuit->GetLastFrame()) {
					idleUnit->second.busyFrom = -1;
				}
			}
			Event(events::Kind::not_tried).Int("unit", unit->GetId()).Str("answer", answer).Int("draws", MAX_DRAWS);
		}
		if (!order && !decisionSearchRefused && lastOutcome != Outcome::NO_ANSWERS) {
			order = FallBack(unit);
		}
		phases.fellBack = phases.batched = Since(phases);
		return order;
	}

	/* The targets of every job a rezbot can do that are in its reach now, as
	 * (job, target id). */
	std::set<std::pair<int, int>> TargetsInReach(CCircuitUnit* unit)
	{
		std::set<std::pair<int, int>> found;
		CCircuitDef* def = unit->GetCircuitDef();
		const std::vector<std::string>& jobs = Jobs();
		for (std::size_t job = 0; job < jobs.size(); ++job) {
			if (!CanGive(def, Kind(def), jobs[job])) {
				continue;
			}
			std::vector<Candidate> candidates;
			std::vector<Command> commands;
			JobTargets(unit, jobs[job], candidates, commands);
			for (std::size_t index = 0; index < candidates.size(); ++index) {
				// a factory comes and goes as it is the bottleneck or not between two units:
				// not something that entered the reach
				if (commands[index] != Command::GUARD && commands[index] != Command::RECLAIM_UNIT) {
					found.insert({static_cast<int>(job), candidates[index].id});
				}
			}
		}
		return found;
	}

	/* A rezbot that waits is decided for again at once when a target it did
	 * not have when it began to wait enters its reach. */
	bool Woken(CCircuitUnit* unit, int frame)
	{
		const auto waiting = rezbotWaits.find(unit->GetId());
		if (waiting == rezbotWaits.end() || frame - waiting->second.checked < REACH_CHECK_FRAMES) {
			return false;
		}
		waiting->second.checked = frame;
		if (!WorkAreaOf(unit).isKnown) {
			return false;
		}
		const std::set<std::pair<int, int>> now = TargetsInReach(unit);
		if (!EnteredReach(waiting->second.inReach, now)) {
			return false;
		}
		// a job held back for want of a target has one now; the count of waits in a row
		// goes on until the rezbot is given work, so that a busy place does not wake it
		// more often than once per target
		for (const auto& target : now) {
			if (!waiting->second.inReach.contains(target)) {
				book.Release(unit->GetId(), Jobs()[target.first]);
			}
		}
		waiting->second.inReach = now;
		UnitOf(Event(events::Kind::rezbot_woken), unit->GetId());
		return true;
	}

	/* One decision took `milliseconds`: kept with the frame's, and the
	 * distribution logged every TIMES_LOGGED_EVERY decisions. */
	void Timed(double milliseconds)
	{
		const int frame = circuit->GetLastFrame();
		decisionTimes.Add(milliseconds);
		decisionMilliseconds += milliseconds;
		const double search = searchMilliseconds - phases.searchMilliseconds;
		decisionSearchTimes.Add(search);
		decisionSearchMilliseconds += search;
		decisionFrameTimes.Add(frame, milliseconds);
		if (decisionTimes.Count() % TIMES_LOGGED_EVERY != 0) {
			return;
		}
		LogTimes(false);
	}

	/* The distribution of the decisions' times so far: every TIMES_LOGGED_EVERY
	 * decisions, and at the end of the game (`final`), in the events only. */
	void LogTimes(bool final)
	{
		const TimeHistogram frameTimes = decisionFrameTimes.Snapshot();
		Event(events::Kind::decision_times)
			.Bool("final", final)
			.Int("decisions", decisionTimes.Count())
			.Num("median_ms", decisionTimes.Quantile(0.5))
			.Num("p99_ms", decisionTimes.Quantile(0.99))
			.Num("max_ms", decisionTimes.Largest())
			.Int("frames", frameTimes.Count())
			.Num("frame_median_ms", frameTimes.Quantile(0.5))
			.Num("frame_p99_ms", frameTimes.Quantile(0.99))
			.Num("frame_max_ms", frameTimes.Largest())
			.Int("search_places", siteSearches.Charged())
			.Num("search_ms", searchMilliseconds)
			.Int("empty_ring_places", emptyRingPlaces)
			.Num("empty_ring_ms", emptyRingMilliseconds)
			.Int("search_refused", siteSearches.Refused())
			.Int("searches_skipped", searchesRemembered);
	}

	/* When nothing the decision drew can be given: the most likely of the
	 * decision's answers that can be given, over all the answers the mask
	 * leaves, below the 5% threshold too, at most FALLBACK_TRIES tried. A
	 * player whose first idea does not work does the next best thing that does
	 * instead of nothing. None when no answer tried can be given. */
	std::optional<OwnOrder> FallBack(CCircuitUnit* unit)
	{
		const IdleBuilder builder = last.builder;
		if (builder.unitId != unit->GetId()) {
			return std::nullopt;
		}
		CCircuitDef* def = unit->GetCircuitDef();
		const Answers possible = Mask(last.answers, [&](const std::string& answer) {
			return answer != RECLAIM_UNIT_ANSWER && CanGive(def, builder.kind, answer)
				&& !book.HeldBack(builder.unitId, answer, builder.frame);
		});
		int tried = 0;
		for (const Answer& answer : possible) {
			if (tried == FALLBACK_TRIES) {
				break;
			}
			++tried;
			std::string reason;
			std::optional<OwnOrder> order = Prepare(unit, answer.name, reason);
			if (!order) {
				const FailureAction action = FallbackFailure(reason == SEARCH_REFUSED_REASON);
				Fail(unit->GetId(), answer.name, reason, action.then, action.holdFrames);
				if (!action.continueDecision) {
					return std::nullopt;
				}
				continue;
			}
			Unit(Event(events::Kind::fell_back, builder.frame), builder)
				.Str("answer", answer.name)
				.Num("p", answer.probability)
				.Int("tried", tried)
				.Int("possible", possible.size());
			if (answer.name != STAY_IDLE_ANSWER) {
				book.Chosen(builder.unitId, answer.name, builder.frame);
				Busy(builder.unitId, builder.frame);
			}
			return order;
		}
		return std::nullopt;
	}

	/* The orders of the batch after `first`, decided one after the other until
	 * the stop answer, drawn with the policy's probability that the order before
	 * is the last (as the answer is drawn: a threshold of one half would almost
	 * never end a drag, whose every order the policy finds about one in seven to
	 * be the last), BATCH_CAP orders in all, an order that cannot be given, or
	 * a guard (EndsBatch): none follows a guard, and a later one ends the batch
	 * before it. */
	std::vector<OwnOrder> Batch(CCircuitUnit* unit, const OwnOrder& first)
	{
		std::vector<OwnOrder> batch;
		CCircuitDef* def = unit->GetCircuitDef();
		OwnOrder before = first;
		ReadQueueAnswers(def, before);
		for (int position = 1; position < batchCap && !EndsBatch(before); ++position) {
			const PolicyModel::Heads* heads = policyModel->HeadsFor(before.answer);
			const PreviousOrder previous = PreviousOf(unit, before);
			const bool ends = heads == nullptr || std::uniform_real_distribution<float>(0.f, 1.f)(random) < heads->stop;
			if (heads != nullptr && entitiesLogged) {
				// what the next order is decided from, for `reason8 bot check` to compute again
				Event(events::Kind::batch_follows)
					.Int("unit", unit->GetId())
					.Int("position", position + 1)
					.Str("follows", before.answer)
					.Int("dx", previous.dx)
					.Int("dz", previous.dz)
					.Bool("placed", previous.hasPlace)
					.Num("stop", heads->stop)
					.Bool("ends", ends);
			}
			if (ends) {
				break;
			}
			TakeForBatch(unit, before);  // what it took, no later order of the batch takes
			last.answers = policyModel->Next(position, previous, before.x, before.z);
			const std::string answer = Choose(def, "", position + 1);
			if (answer.empty()) {
				break;
			}
			std::string reason;
			std::optional<OwnOrder> following = Prepare(unit, answer, reason);
			if (!following) {
				Event(events::Kind::batch_ended)
					.Int("unit", unit->GetId())
					.Int("position", position + 1)
					.Str("answer", answer)
					.Str("why", "not_given")
					.Str("reason", reason);
				break;
			}
			if (!BatchTakes(*following)) {
				const char* why = following->command == Command::WAIT ? "wait"
					: (following->command == Command::RECLAIM_UNIT ? "reclaim_unit" : "guard");
				Event(events::Kind::batch_ended)
					.Int("unit", unit->GetId())
					.Int("position", position + 1)
					.Str("answer", answer)
					.Str("why", why);
				break;
			}
			batch.push_back(*following);
			before = *following;
			ReadQueueAnswers(def, before);
		}
		return batch;
	}

	/* What the policy answers about a factory's queue, if `order` is the last of
	 * its look. */
	void ReadQueueAnswers(const CCircuitDef* def, const OwnOrder& order)
	{
		queueAnswers = {};
		const PolicyNetwork& network = policyModel->Network();
		if (Kind(def) != FACTORY || !(network.AnswersReplace() || network.AnswersRepeat())) {
			return;
		}
		if (const PolicyModel::Heads* heads = policyModel->HeadsFor(order.answer)) {
			queueAnswers = {.replace = heads->replace, .repeat = heads->repeat};
		}
	}

	/* What the look that gives `first` and `batch` does with the factory's queue
	 * besides: drawn as every answer is. Nothing for a builder, for a factory left
	 * idle and for a policy without these answers. */
	QueueChange DrawQueueChange(CCircuitUnit* unit, const OwnOrder& first, const std::vector<OwnOrder>& batch)
	{
		const QueueAnswers read = std::exchange(queueAnswers, {});
		if (first.command != Command::BUILD || (!read.replace && !read.repeat)) {
			return {};
		}
		int queued = 0;
		for (const auto& [defId, units] : QueuedUnits(unit->GetId())) {
			queued += units;
		}
		QueueChange change;
		change.replaces = queued > 0 && read.replace && Drawn(*read.replace);  // else there is none to replace
		if (read.repeat) {
			change.repeat = Drawn(*read.repeat);
		}
		std::vector<std::string> answers = {first.answer};
		std::ranges::transform(batch, std::back_inserter(answers), &OwnOrder::answer);
		events::Event event(Id(), circuit->GetTeamId(), circuit->GetLastFrame(), events::Kind::factory_queue);
		UnitOf(event, unit->GetId()).Bool("running", queued > 0).Items("answers", answers);
		if (read.replace) {
			event.Num("p_replace", *read.replace)
				.Bool("replaces", change.replaces)
				.Int("taken_out", change.replaces ? queued : 0);
		}
		if (read.repeat) {
			event.Num("p_repeat", *read.repeat)
				.Bool("repeat", *change.repeat)
				.Bool("was_repeat", IsOnRepeat(unit->GetId()));
		}
		return change;
	}

	bool Drawn(float probability) { return std::uniform_real_distribution<float>(0.f, 1.f)(random) < probability; }

	/* `order` as the order before the next one of its batch, as the samples hold
	 * it: its answer, and its place or target from the builder. */
	PreviousOrder PreviousOf(CCircuitUnit* unit, const OwnOrder& order) const
	{
		PreviousOrder previous;
		previous.answer = policyModel->Network().AnswerIndex(order.answer);
		const EntitySlots& slots = policyModel->Current().slots;
		previous.hasPlace = !(order.command == Command::BUILD && Kind(unit->GetCircuitDef()) == FACTORY);
		if (previous.hasPlace) {
			previous.dx = policy::Offset(order.x - slots.centreX);
			previous.dz = policy::Offset(order.z - slots.centreZ);
		}
		return previous;
	}

	/* The task of an order starts: its commands go to the engine, through the
	 * governor. */
	void Start(CCircuitUnit* unit, IUnitTask* task)
	{
		const auto found = orders.find(unit->GetId());
		if (found != orders.end() && found->second.task == task) {
			SendOrders(unit, found->second);
		}
	}

	/* The orders of the batch, queued after the first in the same frame: one
	 * action for each kind of order, as a player's drag (Budget.h). An order
	 * whose target went away is left out. */
	void SendBatch(CCircuitUnit* unit, std::vector<OwnOrder>& batch, int priority)
	{
		const bool factory = Kind(unit->GetCircuitDef()) == FACTORY;  // a factory queues without shift
		int index = 0;
		for (auto queued = batch.begin(); queued != batch.end(); ++index) {
			if (Send(unit, *queued, factory ? 0 : SHIFT_OPTION, index == priority)) {
				++queued;
				continue;
			}
			Event(events::Kind::queued_left_out).Int("unit", unit->GetId()).Str("answer", queued->answer);
			ForgetQueued(unit->GetId(), queued->answer);  // never given: not for the history
			queued = batch.erase(queued);
		}
	}

	/* An idle event of the unit of an order. Before the order's command was seen
	 * with the unit it is from before the command (the governor still holds it,
	 * or it is on its way to the engine): not the order's end. Watch finds a
	 * unit whose command never shows. */
	void OrderIdle(CCircuitUnit* unit, IUnitTask* task)
	{
		const auto found = orders.find(unit->GetId());
		if (found != orders.end() && found->second.task == task && found->second.order.arrived
			&& !found->second.dGunShot.ClearedQueue()
			&& !found->second.queue.Pending(circuit->GetLastFrame(), GovernorHolds(Id(), unit->GetId()))) {
			OrderOver(unit, task);
		}
	}

	/* The unit of an order has nothing left to do: the order is done, or the
	 * engine refused or dropped it. A build that started nothing is placed
	 * again, up to PLACE_ATTEMPTS times. */
	void OrderOver(CCircuitUnit* unit, IUnitTask* task)
	{
		const auto found = orders.find(unit->GetId());
		if (found == orders.end() || found->second.task != task || found->second.order.command == Command::WAIT) {
			return;
		}
		OwnOrder& order = found->second.order;
		const Construction progress = Progress(found->second);
		if (progress.planned > 0) {
			const End end = progress.Outcome(found->second.queue.interrupted);
			if (end != End::NOTHING_STARTED || !order.IsStructure()) {
				EndOrder(unit, end, progress.finished);
				return;
			}
		} else if (!order.IsBuild()) {
			EndOrder(unit, End::DONE);
			return;
		}
		if (order.startedUnit < 0) {
			found->second.batch.clear();  // the builder has nothing queued: the batch is gone with it
			found->second.queue = {};
			queuedAnswers.Drop(unit->GetId());  // and does not enter the history unless it already has
			WithdrawShot(found->second);  // following it would take the new command for the shot
			if (order.attempts < PLACE_ATTEMPTS) {
				const Placed placed = PlaceAgain(unit, order);
				if (placed == Placed::AGAIN) {
					return;
				}
				if (placed == Placed::REFUSED && order.searchRetries < SEARCH_RETRIES) {
					// the budget refused the search, not the site: the order stays and is placed
					// again next frame, with its attempt kept
					++order.searchRetries;
					placeRetries[unit->GetId()] = circuit->GetLastFrame() + 1;
					return;
				}
			}
			EndOrder(unit, End::NOTHING_STARTED);
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const bool exists = engine->Unit_getDef(Id(), order.startedUnit) >= 0;
		EndOrder(unit, exists && engine->Unit_isBeingBuilt(Id(), order.startedUnit) ? End::UNFINISHED : End::DONE);
	}

	/* How an extractor's order placed on an ally's ended, when the team was told
	 * of no unit it started: done, or unfinished, when the ally's new extractor
	 * stands where the order put it (BuiltForAnAlly); nothing otherwise. */
	std::optional<End> EndForAnAlly(const OwnOrder& order)
	{
		if (!order.forAlly || order.startedUnit >= 0 || order.spot < 0) {
			return std::nullopt;
		}
		CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
		if (built == nullptr) {
			return std::nullopt;
		}
		const std::vector<StandingExtractor>& extractors = FriendlyExtractors();
		const StandingExtractor* made = BuiltForAnAlly(order.x, order.z, built->GetExtractsM(), extractors);
		if (made == nullptr) {
			return std::nullopt;
		}
		return made->finished ? End::DONE : End::UNFINISHED;
	}

	/* Whether `unit` should proactively hand off to BARb's retreat task
	 * instead of waiting or continuing an order, matching CRetreatTask's
	 * recovery guards so BARb will not immediately recover it again. */
	bool ShouldRetreat(CCircuitUnit* unit) const
	{
		if (!on || unit == nullptr || circuit == nullptr || !circuit->IsInitialized()) {
			return false;
		}
		circuit::CCircuitDef* def = unit->GetCircuitDef();
		if (def == nullptr) {
			return false;
		}
		const int frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(frame);
		const circuit::CInfluenceMap* influenceMap = circuit->GetInflMap();
		const bool inEnemyInfluence = influenceMap != nullptr && influenceMap->GetEnemyInflAt(position) >= INFL_EPS;
		bool atHavenWithFewWorkers = false;
		circuit::CBuilderManager* builderManager = circuit->GetBuilderManager();
		circuit::CFactoryManager* factoryManager = circuit->GetFactoryManager();
		if (builderManager != nullptr && builderManager->GetWorkerCount() <= 2 && factoryManager != nullptr) {
			springai::AIFloat3 haven = factoryManager->GetClosestHaven(unit);
			if (!geom::is_valid(haven) && circuit->GetSetupManager() != nullptr) {
				haven = circuit->GetSetupManager()->GetBasePos();
			}
			const float maxDistance = factoryManager->GetAssistRange();
			if (geom::is_valid(haven) && position.SqDistance2D(haven) <= maxDistance * maxDistance) {
				atHavenWithFewWorkers = true;
			}
		}
		return ShouldProactivelyRetreat(def->IsMobile(), unit->GetHealthPercent(), def->GetRetreat(),
			unit->IsDisarmed(frame), def->IsRoleComm(), inEnemyInfluence, atHavenWithFewWorkers);
	}

	/* End `unit`'s own order cleanly and hand it off to BARb's retreat task. */
	void TryRetreat(CCircuitUnit* unit, IUnitTask* task)
	{
		if (unit == nullptr || task == nullptr) {
			return;
		}
		circuit::ITaskModule* manager = task->GetManager();
		if (manager == nullptr) {
			return;
		}
		circuit::CRetreatTask* retreat = manager->EnqueueRetreat();
		if (retreat == nullptr) {
			return;
		}
		EndOrder(unit, End::RETREATED);
		manager->AssignTask(unit, retreat);
	}

	/* The unit of an order took damage: if a mobile builder or commander drops
	 * below its retreat threshold (or is disarmed), end its own order cleanly
	 * and hand it off to BARb's retreat task so it does not keep building or
	 * waiting under fire until destroyed. */
	void Damaged(CCircuitUnit* unit, IUnitTask* task)
	{
		if (!on || unit == nullptr || task == nullptr || circuit == nullptr || !circuit->IsInitialized()) {
			return;
		}
		const auto found = orders.find(unit->GetId());
		if (found == orders.end() || found->second.task != task) {
			return;
		}
		circuit::CCircuitDef* def = unit->GetCircuitDef();
		if (def == nullptr) {
			return;
		}
		if (!ShouldRetreatOnDamage(def->IsMobile(), unit->GetHealthPercent(), def->GetRetreat(),
				unit->IsDisarmed(circuit->GetLastFrame()), def->IsRoleComm())) {
			return;
		}
		TryRetreat(unit, task);
	}

	/* The unit of an order is gone: destroyed, or given to another team,
	 * which BARb reports to the unit's task as destroyed. */
	void Destroyed(CCircuitUnit* unit, IUnitTask* task)
	{
		const bool given = unit->GetId() == leaving;
		leaving = -1;
		const auto found = orders.find(unit->GetId());
		if (found != orders.end() && found->second.task == task) {
			EndOrder(unit, given ? End::GIVEN : End::DESTROYED);
		}
	}

	/* The engine is moving `unitId` to another team: given away (the tech
	 * seat's second-tier builders, Sharing.h) or captured. BARb's handling of
	 * the event, which follows at once, ends the unit's task as destroyed. */
	void UnitLeaving(int unitId)
	{
		if (sharer != nullptr) {
			sharer->UnitLost(unitId);
		}
		leaving = unitId;
		factoryLooks.Forget(unitId);
		stuckBuilders.Forget(unitId);  // it may come back, from elsewhere
		friendlyCache.frame = NO_CACHED_FRAME;
		cachedFriendlyExtractorsFrame = NO_CACHED_FRAME;
	}

	/* The engine destroyed one of the team's units: it keeps listing it in
	 * getTeamUnits and getFriendlyUnits until its death script finishes. */
	void UnitDestroyed(int unitId)
	{
		if (sharer != nullptr) {
			sharer->UnitLost(unitId);
		}
		if (!on) {
			return;
		}
		InvalidateEntityCaches();
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		dyingUnits.Destroyed(unitId, frame);
		factoryLooks.Forget(unitId);
		startedBy.erase(unitId);
		seen.Forget(unitId);
		idle.erase(unitId);
		stuckBuilders.Forget(unitId);
	}

	/* The engine destroyed an enemy in sight or on radar: it keeps listing it
	 * until its death script finishes. */
	void EnemyDestroyed(int enemyId)
	{
		if (!on) {
			return;
		}
		enemyCache.frame = NO_CACHED_FRAME;
		cachedFeaturesFrame = NO_CACHED_FRAME;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		dyingUnits.Destroyed(enemyId, frame);
		seen.Forget(enemyId);
		strikeAirEntries.Forget(enemyId);
		enemyExtractors.Forget(enemyId);
	}

	/* An enemy entered the ally team's sight: remember extractors even when no
	 * builder happens to decide while they are visible, and where a bomber or
	 * gunship came from. */
	void EnemyEnterLOS(int enemyId)
	{
		if (!on || !circuit->IsInitialized()) {
			return;
		}
		enemyCache.frame = NO_CACHED_FRAME;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		const float health = engine->Unit_getHealth(Id(), enemyId);
		if (!IsAliveEnemy(enemyId, frame, health, dyingUnits)) {
			return;
		}
		const int defId = engine->Unit_getDef(Id(), enemyId);
		if (defId < 0) {
			return;
		}
		float position[3];
		if (FactsOf(defId).isExtractor) {
			engine->Unit_getPos(Id(), enemyId, position);
			enemyExtractors.Seen(enemyId, position[0], position[2]);
		} else {
			enemyExtractors.Forget(enemyId);
		}
		if (FactsOf(defId).isStrikeAir) {
			engine->Unit_getPos(Id(), enemyId, position);
			strikeAirEntries.Enter(enemyId, frame, position[0], position[2]);
		}
	}

	/* An enemy left the ally team's sight: remembered extractors stay on their
	 * spots until destroyed or seen empty in sight again. */
	void EnemyLeaveLOS(int enemyId)
	{
		if (!on || !circuit->IsInitialized()) {
			return;
		}
		enemyCache.frame = NO_CACHED_FRAME;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		enemyExtractors.LeftSight(enemyId, engine->Game_getCurrentFrame(Id()));
		strikeAirEntries.Forget(enemyId);
	}

	/* The engine created `unitId`, started by `builderId`: what a build order started. */
	void UnitCreated(int unitId, int builderId)
	{
		InvalidateEntityCaches();
		if (sharer != nullptr) {
			sharer->UnitCreated(unitId, builderId);
		}
		// a new unit: nothing known of a gone one whose id it got
		dyingUnits.Forget(unitId);
		enemyExtractors.Forget(unitId);
		seen.Forget(unitId);
		strikeAirEntries.Forget(unitId);
		worked.erase(unitId);
		rezbotWaits.erase(unitId);
		stuckBuilders.Forget(unitId);
		lastStarted.erase(unitId);
		for (auto& [builder, started] : lastStarted) {
			if (started == unitId) {
				started = -1;  // the id of a unit it started is another unit's now
			}
		}
		factoryRests.erase(unitId);
		factoryLooks.Forget(unitId);
		if (policyModel != nullptr || snapshots) {
			SeenLine(unitId, circuit->GetLastFrame());  // the export's created line has its place
		}
		if (builderId >= 0) {
			lastStarted[builderId] = unitId;  // a factory's: what it builds (FactoryBuildee)
		}
		startedBy.erase(unitId);  // the engine can reuse an id
		const auto found = orders.find(builderId);
		if (found == orders.end()) {
			return;
		}
		Given& given = found->second;
		if (given.order.IsBuild() && !given.order.IsStructure()) {
			if (given.order.startedUnit < 0) {
				given.order.startedUnit = unitId;  // a factory builds at its own position
			}
			return;
		}
		float position[3];
		Engine()->Unit_getPos(Id(), unitId, position);
		const SiteCommand created{-Engine()->Unit_getDef(Id(), unitId), position[0], position[2]};
		float commandParameters[3];
		const bool building = created.id < 0 && Engine()->Unit_getCurrentCommands(Id(), builderId) > 0
			&& Engine()->Unit_CurrentCommand_getId(Id(), builderId, 0) == created.id
			&& Engine()->Unit_CurrentCommand_getParams(Id(), builderId, 0, commandParameters, 3) == 3;
		SiteCommand active = created;
		if (building) {
			active.x = commandParameters[0];
			active.z = commandParameters[2];
		}
		if (OwnOrder* site = StartedSite(given.order, given.batch, created, building ? &active : nullptr)) {
			// BuilderManager marks the real structure next. Its footprint shares
			// a single entry with the plan, so removing the plan later erases it.
			if (auto plan = plannedSites.Start(builderId, circuit->GetCircuitDef(-created.id), site->siteX, site->siteZ)) {
				UnmarkPlan(*plan);
			}
			given.recovery.tag = 0;  // the builder reached the site
			site->startedUnit = unitId;
			const std::size_t position = site == &given.order ? 0 : 1 + (site - given.batch.data());
			startedBy[unitId] = {builderId, position};
		}
	}

	void UnitFinished(int unitId)
	{
		const auto started = startedBy.find(unitId);
		if (started == startedBy.end()) {
			return;
		}
		const StartedConstruction site = started->second;
		const auto found = orders.find(site.builderId);
		startedBy.erase(started);
		if (found != orders.end()) {
			Given& given = found->second;
			site.Finish(given.order, given.batch, unitId);
		}
	}

	bool RecoverBuild(int unitId, float x, float y, float z, int deadline)
	{
		const auto found = orders.find(unitId);
		if (found == orders.end() || PriorityOrder(found->second.order, found->second.batch) < 0) {
			return false;
		}
		// A temporary move, an order in transit or a different task must
		// never fall through to BARb's unshifted MOVE and erase the batch.
		Given& given = found->second;
		CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
		const auto* engine = Engine();
		if (!unit || unit->GetTask() != given.task || given.queue.interrupted || given.queue.playerMove
			|| engine->Unit_getCurrentCommands(Id(), unitId) <= 0) {
			return true;
		}
		const int tag = engine->Unit_CurrentCommand_getTag(Id(), unitId, 0);
		const int command = engine->Unit_CurrentCommand_getId(Id(), unitId, 0);
		if (tag <= 0 || given.recovery.Covers(tag)) {
			return true;
		}
		float commandParameters[3];
		const int count = engine->Unit_CurrentCommand_getParams(Id(), unitId, 0, commandParameters, 3);
		const int unitLimit = engine->Unit_getMax(Id());
		const auto blocked = [&](const OwnOrder& order) {
			return RecoveryMatches(order, command, commandParameters, count, unitLimit);
		};
		if (blocked(given.order) || std::ranges::any_of(given.batch, blocked)) {
			given.recovery = {tag, deadline, x, y, z, command};
			given.recovery.TrySend(Id(), unitId);
		}
		return true;
	}

	void PlayerMove(int unitId)
	{
		const auto found = orders.find(unitId);
		if (found != orders.end()) {
			found->second.queue.playerMove = true;
		}
	}

private:
	/* What the policy answers about a factory's queue: the probabilities that the
	 * look replaces it and that it leaves the factory on repeat. */
	struct QueueAnswers {
		std::optional<float> replace, repeat;
	};

	/* An order of ours with the task that carries it. */
	struct Given {
		OwnOrder order;
		IUnitTask* task = nullptr;
		int endAt = -1;  // a frame at which it ends at once: its commands could not be sent
		std::vector<OwnOrder> batch;  // the orders queued after it, in their order
		int notNeeded = 0;  // a guard's checks in a row that found its factory no bottleneck
		ConstructionQueue queue;
		BuildRecovery recovery;
		DGunShot dGunShot;
		DGunReach dGunReach = DGunReach::SIGHT;
		std::unique_ptr<circuit::CDGunAction> dGun;  // looks within dGunReach, made when first needed
		QueueChange queueChange;
	};

	Construction Progress(const Given& given)
	{
		Construction result;
		result.Count(given.order, EndForAnAlly(given.order));
		for (const OwnOrder& order : given.batch) {
			result.Count(order, EndForAnAlly(order));
		}
		return result;
	}

	/* What the orders of a batch decided so far took: no later order of the
	 * batch takes it again. */
	struct BatchTaken {
		std::set<std::tuple<Pick, int, bool>> ids;  // pick, id, isFeature
		std::vector<std::pair<std::pair<float, float>, float>> sites;  // place, radius

		bool Has(Pick pick, int id, bool isFeature = false) const { return ids.contains({pick, id, isFeature}); }
		bool Overlaps(float x, float z, float radius) const
		{
			for (const auto& [place, other] : sites) {
				const float dx = place.first - x;
				const float dz = place.second - z;
				if (dx * dx + dz * dz < (radius + other) * (radius + other)) {
					return true;
				}
			}
			return false;
		}
	};

	/* The task of one of our orders: BARb's player-controlled type, so that BARb's
	 * managers leave the unit alone (no reevaluation, no actions of BARb's, its
	 * idle and damage events to us). A commander's D-gun is an action as well:
	 * Watch runs it (LookForDGunTarget). */
	class OwnOrderTask final : public IUnitTask {
	public:
		OwnOrderTask(circuit::ITaskModule* manager, NextOrders* orders)
			: IUnitTask(manager, Priority::NORMAL, Type::PLAYER, -1), orders(orders) {}

		void Start(CCircuitUnit* unit) override { orders->Start(unit, this); }
		void Update() override {}
		void OnUnitIdle(CCircuitUnit* unit) override { orders->OrderIdle(unit, this); }
		void OnUnitDamaged(CCircuitUnit* unit, circuit::CEnemyInfo*) override { orders->Damaged(unit, this); }
		void OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*) override
		{
			orders->Destroyed(unit, this);
			RemoveAssignee(unit);
		}

	private:
		NextOrders* orders;
	};

	void SendOrders(CCircuitUnit* unit, Given& given)
	{
		if (given.queueChange.replaces) {
			TakeOutOfQueue(unit);
		}
		OwnOrder& order = given.order;
		const int priority = PriorityOrder(order, given.batch);
		if (order.command != Command::WAIT && !Send(unit, order, 0, priority == 0)) {
			given.endAt = circuit->GetLastFrame();  // its target went away since it was chosen
			return;
		}
		SendBatch(unit, given.batch, priority - 1);
		CommandsOnTheirWay(order, given.batch, QueuedCommands(unit->GetId()), looksAtFactories && IsOnRepeat(unit->GetId()));
		const std::optional<bool> repeat = given.queueChange.repeat;
		if (repeat && *repeat != IsOnRepeat(order.unitId)) {
			unit->GetUnit()->SetRepeat(*repeat, 0, INT_MAX);
		}
		if (looksAtFactories && order.command == Command::BUILD && Kind(unit->GetCircuitDef()) == FACTORY) {
			factoryLooks.Visited(order.unitId, circuit->GetLastFrame());
		}
	}

	/* Takes every unit out of a factory's queue as a player does, with right
	 * clicks on its unit types. */
	void TakeOutOfQueue(CCircuitUnit* unit)
	{
		const springai::AIFloat3 place = unit->GetPos(circuit->GetLastFrame());
		for (const auto& [defId, units] : QueuedUnits(unit->GetId())) {
			for (int click = 0; click < ClicksToTakeOut(units); ++click) {
				unit->GetUnit()->Build(circuit->GetCircuitDef(defId)->GetDef(), place, -1, FACTORY_TAKE_HUNDRED, INT_MAX);
			}
		}
	}

	/* The units in a factory's queue, by unit def. */
	std::map<int, int> QueuedUnits(int factoryId) const
	{
		const SSkirmishAICallback* engine = Engine();
		std::map<int, int> queued;
		const int commands = engine->Unit_getCurrentCommands(Id(), factoryId);
		for (int index = 0; index < commands; ++index) {
			const int command = engine->Unit_CurrentCommand_getId(Id(), factoryId, index);
			if (command < 0) {
				++queued[-command];
			}
		}
		return queued;
	}

	/* The state of a factory's repeat switch in the engine. */
	bool IsOnRepeat(int factoryId) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int commands = engine->Unit_getSupportedCommands(Id(), factoryId);
		for (int index = 0; index < commands; ++index) {
			if (engine->Unit_SupportedCommand_getId(Id(), factoryId, index) != CMD_REPEAT_ID) {
				continue;
			}
			const char* state = nullptr;  // the state comes before the names of the states
			return engine->Unit_SupportedCommand_getParams(Id(), factoryId, index, &state, 1) == 1
				&& state != nullptr && std::string(state) == "1";
		}
		return false;
	}

	OwnOrder NewOrder(CCircuitUnit* unit, const std::string& answer) const
	{
		OwnOrder order;
		order.unitId = unit->GetId();
		order.answer = answer;
		order.givenFrame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(order.givenFrame);
		order.x = position.x;
		order.z = position.z;
		order.lastX = position.x;
		order.lastZ = position.z;
		order.progressFrame = order.givenFrame;
		return order;
	}

	PlaceRequest RequestFor(CCircuitUnit* unit, const std::string& answer) const
	{
		PlaceRequest request;
		request.answer = answer;
		request.builder = unit->GetCircuitDef()->GetDef()->GetName();
		request.kind = Kind(unit->GetCircuitDef());
		request.frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(request.frame);
		request.x = position.x;
		request.z = position.z;
		return request;
	}

	/* Takes the chosen candidate into the order; false when none was chosen. */
	bool Take(OwnOrder& order, const PlaceRequest& request, Pick pick, const std::vector<Candidate>& candidates,
		std::string& reason, const char* none)
	{
		std::string how;
		int chosen = -1;
		order.placed = PlaceFacts();
		if (!candidates.empty() && policyModel != nullptr && !placingAgain) {
			chosen = PolicyChoice(order, request, pick, candidates, how);
		} else if (!candidates.empty() && request.answer != RECLAIM_UNIT_ANSWER) {
			chosen = places->Choose(request, pick, candidates);
			how = "the " + places->Name() + " of " + std::to_string(candidates.size()) + " " + PickName(pick)
				+ (candidates.size() == 1 ? "" : "s");
		}
		if (chosen < 0 || chosen >= static_cast<int>(candidates.size())) {
			reason = none;
			return false;
		}
		const Candidate& candidate = candidates[chosen];
		order.pick = pick;
		order.x = candidate.x;
		order.z = candidate.z;
		order.targetId = candidate.id;
		order.forAlly = candidate.forAlly;
		if (pick == Pick::SPOT) {
			order.spot = candidate.id;
			order.targetId = -1;
		}
		order.place = candidate.what + " at " + std::to_string(static_cast<int>(candidate.x)) + " "
			+ std::to_string(static_cast<int>(candidate.z)) + ", " + how;
		order.placed.what = candidate.kind;
		order.placed.usualRank = candidate.usualRank;
		if (order.placed.by.empty()) {
			order.placed.by = events::Code(places->Name());
			order.placed.candidates = static_cast<int>(candidates.size());
		}
		return true;
	}

	/* The candidate the policy finds most likely for the current order (its
	 * target or metal spot, a geothermal vent nearest its place), with how it
	 * was chosen in `how`; the nearest when the policy sees none of them. The
	 * metal spots the order was ranked on keep their scores for placing it
	 * again. */
	int PolicyChoice(OwnOrder& order, const PlaceRequest& request, Pick pick, const std::vector<Candidate>& candidates,
		std::string& how)
	{
		const std::string count = std::to_string(candidates.size()) + " " + PickName(pick)
			+ (candidates.size() == 1 ? "" : "s");
		const PolicyModel::Heads* heads = policyModel->HeadsFor(request.answer);
		const EntitySlots& slots = policyModel->Current().slots;
		if (heads != nullptr && pick != Pick::SITE) {
			const bool spot = pick == Pick::SPOT;
			int chosen = -1;
			int seen = 0;
			int rank = 0;
			float best = 0.f;
			if (spot) {
				const std::vector<float> logProbabilities = LogSoftmax(heads->spots);
				for (std::size_t index = 0; index < candidates.size(); ++index) {
					const int slot = slots.SpotSlot(candidates[index].id);
					if (slot < 0 || !std::isfinite(logProbabilities[slot])) {
						continue;
					}
					++seen;
					if (chosen < 0 || logProbabilities[slot] > best) {
						chosen = static_cast<int>(index);
						best = logProbabilities[slot];
					}
				}
				order.ranked.clear();
				for (int slot = 0; slot < slots.spots; ++slot) {
					if (std::isfinite(logProbabilities[slot])) {
						RankedPlace place;
						place.spot = slots.spotIndices[slot];
						place.x = slots.spotPlaces[2 * slot];
						place.z = slots.spotPlaces[2 * slot + 1];
						place.logProbability = logProbabilities[slot];
						order.ranked.push_back(place);
					}
				}
				std::ranges::stable_sort(order.ranked, std::ranges::greater{}, &RankedPlace::logProbability);
				if (chosen >= 0) {
					rank = 1;
					for (float other : logProbabilities) {
						rank += std::isfinite(other) && other > best ? 1 : 0;
					}
				}
			} else {
				std::vector<int> candidateIds;
				std::vector<bool> candidateIsFeature;
				candidateIds.reserve(candidates.size());
				candidateIsFeature.reserve(candidates.size());
				for (const Candidate& candidate : candidates) {
					candidateIds.push_back(candidate.id);
					candidateIsFeature.push_back(candidate.IsFeature());
				}
				const TargetChoice picked =
					ScorePolicyTargets(request.answer, heads->targets, slots, candidateIds, candidateIsFeature);
				chosen = picked.chosen;
				seen = picked.seen;
				rank = picked.rank;
				best = picked.bestLogProbability;
			}
			if (chosen >= 0) {
				how = "the policy's choice " + std::to_string(rank) + ", p " + Rounded(std::exp(best)) + ", of "
					+ std::to_string(seen) + " it sees of " + count;
				order.placed.by = "policy";
				order.placed.rank = rank;
				order.placed.probability = std::exp(best);
				order.placed.seen = seen;
				order.placed.candidates = static_cast<int>(candidates.size());
				return chosen;
			}
			if (request.answer == RECLAIM_UNIT_ANSWER) {
				order.placed.by = "nearest_unseen";
				order.placed.seen = 0;
				order.placed.candidates = static_cast<int>(candidates.size());
				return -1;  // never blindly reclaim an unseen own structure
			}
			how = "the nearest of " + count + ", none of which the policy sees";
			order.placed.by = "nearest_unseen";
			order.placed.seen = 0;
			order.placed.candidates = static_cast<int>(candidates.size());
		} else if (heads != nullptr) {
			const std::vector<RankedPlace> ranked = RankPlaces(*heads);
			if (!ranked.empty()) {
				PlaceRequest atPlace = request;
				atPlace.x = ranked.front().x;
				atPlace.z = ranked.front().z;
				how = "the nearest to the policy's place of " + count;
				order.placed.by = "nearest_to_policy_place";
				order.placed.candidates = static_cast<int>(candidates.size());
				return NearestCandidate().Choose(atPlace, pick, candidates);
			}
			how = "the nearest of " + count;
			order.placed.by = "nearest";
		} else {
			if (request.answer == RECLAIM_UNIT_ANSWER) {
				order.placed.by = "nearest_no_policy_answer";
				order.placed.candidates = static_cast<int>(candidates.size());
				return -1;
			}
			how = "the nearest of " + count + ", an answer the policy does not have";
			order.placed.by = "nearest_no_policy_answer";
		}
		order.placed.candidates = static_cast<int>(candidates.size());
		return NearestCandidate().Choose(request, Pick::TARGET, candidates);  // the nearest, without usual spots
	}

	/* The places of a structure the policy scores, most likely first: the cells
	 * around each of its ANCHORS_TRIED most likely anchors, by the joint
	 * probability of anchor and cell. */
	std::vector<RankedPlace> RankPlaces(const PolicyModel::Heads& heads) const
	{
		const PolicyModel::Decision& decision = policyModel->Current();
		const EntitySlots& slots = decision.slots;
		const std::vector<float> anchors = LogSoftmax(heads.anchors);
		std::vector<int> order(anchors.size());
		std::iota(order.begin(), order.end(), 0);
		std::ranges::stable_sort(order, [&](int a, int b) { return anchors[a] > anchors[b]; });
		std::vector<RankedPlace> ranked;
		for (int tried = 0; tried < ANCHORS_TRIED && tried < static_cast<int>(order.size()); ++tried) {
			const int anchor = order[tried];
			if (!std::isfinite(anchors[anchor])) {
				break;
			}
			float x = slots.centreX, z = slots.centreZ;
			std::string what = "the builder";
			if (anchor == policy::ANCHOR_PREVIOUS) {
				x = decision.previousX;
				z = decision.previousZ;
				what = "the order before";
			} else if (anchor >= policy::ANCHOR_SPOTS) {
				const int slot = anchor - policy::ANCHOR_SPOTS;
				x = slots.spotPlaces[2 * slot];
				z = slots.spotPlaces[2 * slot + 1];
				what = "metal spot " + std::to_string(slots.spotIndices[slot]);
			} else if (anchor >= policy::ANCHOR_UNITS) {
				const int slot = anchor - policy::ANCHOR_UNITS;
				x = slots.unitPlaces[2 * slot];
				z = slots.unitPlaces[2 * slot + 1];
				what = "unit " + std::to_string(slots.unitIds[slot]);
			}
			const std::vector<float> cells = LogSoftmax(policyModel->Cells(heads, anchor));
			if (cells.size() != policy::CELLS) {
				continue;
			}
			for (int cell = 0; cell < policy::CELLS; ++cell) {
				const auto [dx, dz] = policy::CellCentre(cell);
				RankedPlace place;
				place.x = x + dx;
				place.z = z + dz;
				place.logProbability = anchors[anchor] + cells[cell];
				place.what = what;
				ranked.push_back(place);
			}
		}
		std::ranges::stable_sort(ranked, std::ranges::greater{}, &RankedPlace::logProbability);
		if (static_cast<int>(ranked.size()) > PLACES_TRIED * ANCHORS_TRIED) {
			ranked.resize(PLACES_TRIED * ANCHORS_TRIED);
		}
		return ranked;
	}

	/* What an order of the batch took, for the orders after it. */
	void TakeForBatch(CCircuitUnit* unit, const OwnOrder& order)
	{
		if (order.spot >= 0) {
			batchTaken.ids.insert({Pick::SPOT, order.spot, false});
		} else if (order.IsStructure() && order.targetId >= 0) {
			batchTaken.ids.insert({Pick::SITE, order.targetId, false});
		} else if (order.IsStructure()) {
			CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
			batchTaken.sites.push_back({{order.x, order.z}, built == nullptr ? 0.f : built->GetRadius()});
			TakeSite(order, built);  // its gap holds for the batch's later orders too
		} else if (order.targetId >= 0 && order.command != Command::BUILD) {
			const bool isFeature = order.command == Command::RECLAIM || order.command == Command::RESURRECT;
			batchTaken.ids.insert({Pick::TARGET, order.targetId, isFeature});
		}
		(void)unit;
	}

	/* The order that carries out `answer` for the unit, with its place or target;
	 * none, with the reason, when it cannot be given now. */
	std::optional<OwnOrder> Prepare(CCircuitUnit* unit, const std::string& answer, std::string& reason)
	{
		searchRefused = false;
		std::optional<OwnOrder> prepared = PrepareOrder(unit, answer, reason);
		if (!prepared && searchRefused) {
			reason = SEARCH_REFUSED_REASON;  // not "no site": no search ran to say so
			decisionSearchRefused = true;
		}
		return prepared;
	}

	std::optional<OwnOrder> PrepareOrder(CCircuitUnit* unit, const std::string& answer, std::string& reason)
	{
		OwnOrder order = NewOrder(unit, answer);
		const PlaceRequest request = RequestFor(unit, answer);
		CCircuitDef* def = unit->GetCircuitDef();
		if (answer == STAY_IDLE_ANSWER) {
			if (Kind(def) != FACTORY) {
				reason = "only factories can stay idle";
				return std::nullopt;
			}
			order.command = Command::WAIT;
			order.untilFrame = order.givenFrame + STAY_IDLE_WAIT_FRAMES;
			order.place = "stay idle for 30 s";
			return order;
		}
		if (IsJob(answer)) {
			std::vector<Candidate> candidates;
			std::vector<Command> commands;
			JobTargets(unit, answer, candidates, commands);
			// a factory is there, but guarding it would not help: say so, it is no missing target
			const std::string none = answer == "assist" && candidates.empty() && factoriesWithoutNeed > 0
				? NO_FACTORY_NEEDS_HELP : "no target for " + answer;
			if (!Take(order, request, Pick::TARGET, candidates, reason, none.c_str())) {
				return std::nullopt;
			}
			for (std::size_t index = 0; index < candidates.size(); ++index) {
				if (candidates[index].id == order.targetId) {
					order.command = commands[index];
				}
			}
			if (order.command == Command::GUARD) {
				order.untilFrame = order.givenFrame + GUARD_FRAMES;
			}
			order.targetRadius = TargetRadius(order);
			return order;
		}
		CCircuitDef* built = circuit->GetCircuitDef(answer.c_str());
		if (built == nullptr) {
			reason = "not in the game";
			return std::nullopt;
		}
		order.command = Command::BUILD;
		order.built = answer;
		order.targetRadius = std::max(0.f, built->GetRadius());
		if (Kind(def) == FACTORY) {
			order.pick = Pick::TARGET;  // made in the factory: no place to choose
			const double mean = factoryCounts.Mean(answer, order.givenFrame / static_cast<double>(FRAMES_PER_SEC));
			order.units = DrawUnits(mean, std::uniform_real_distribution<double>(0.0, 1.0)(random));
			order.place = "in the factory, " + std::to_string(order.units) + (order.units == 1 ? " unit" : " units")
				+ " (players' orders of it make " + Number(mean) + ")";
			order.placed = PlaceFacts();
			order.placed.what = "factory";
			order.placed.by = "factory_counts";
			order.placed.mean = mean;
			return order;
		}
		// for the table model, help build a structure of this type the team is
		// already building; the neural policy places its own structures (including
		// factories) and uses assist when it wants to help build
		std::vector<Candidate> helped =
			policyModel == nullptr ? UnderConstruction(unit, built) : std::vector<Candidate>();
		if (!helped.empty()) {
			order.command = Command::HELP_BUILD;
			Take(order, request, Pick::TARGET, helped, reason, "");
			order.place = "helps build " + order.place;
			return order;
		}
		if (!unit->GetCircuitDef()->IsMobile()) {
			reason = "a builder that cannot move builds no structure";
			return std::nullopt;
		}
		if (!PlaceStructure(unit, built, order, request, reason)) {
			return std::nullopt;
		}
		return order;
	}

	/* The place of a structure: a metal spot for an extractor, a vent for a
	 * geothermal plant, else a site near the builder. */
	bool PlaceStructure(CCircuitUnit* unit, CCircuitDef* built, OwnOrder& order, const PlaceRequest& request,
		std::string& reason)
	{
		if (built->IsMex()) {
			return Take(order, request, Pick::SPOT, FreeSpots(unit, built), reason, "no free metal spot for it");
		}
		if (built->GetDef()->IsNeedGeo()) {
			return Take(order, request, Pick::SITE, FreeVents(unit, built), reason, "no free geothermal vent for it");
		}
		if (policyModel != nullptr && !placingAgain) {
			return PolicyPlace(unit, built, order, reason);
		}
		springai::AIFloat3 center = unit->GetPos(circuit->GetLastFrame());
		if (order.attempts > 1) {  // placed again: search from elsewhere near the builder
			const float angle = std::uniform_real_distribution<float>(0.f, 6.2831853f)(random);
			center.x += SITE_SHIFT * std::cos(angle);
			center.z += SITE_SHIFT * std::sin(angle);
			circuit::CTerrainManager::CorrectPosition(center);
		}
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float radius = built->GetRadius();
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		const WorkArea& area = WorkAreaOf(unit);
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId)
				&& area.Allows({position.x, position.z}, radius);
		};
		// its predicate is the same for every builder of this mobility class near here: remembered,
		// unless the builder got stuck
		const bool shared = !area.IsLimited();
		std::string what = "a free site";
		const Site site = SiteWhereItCanStand(built, mobileId, center, FacingsFrom(Facing(center)), predicate, what, shared);
		std::vector<Candidate> sites;
		if (geom::is_valid(site.position)) {
			Candidate candidate;
			candidate.x = site.position.x;
			candidate.z = site.position.z;
			candidate.what = what;
			candidate.kind = "site";
			sites.push_back(candidate);
		}
		if (!Take(order, request, Pick::SITE, sites, reason, "no site to build it near the builder")) {
			return false;
		}
		order.facing = site.facing;
		return true;
	}

	/* Where a structure `built` facing the first of `facings` (SiteSearch)
	 * goes in the cell around `place` for the builder: the site BARb's site
	 * finder gives within CELL_SITE_RADIUS of it, inside the map, free for BARb
	 * and the engine with the gap BARb's block masks keep around it (sites
	 * planned by the bot's orders included),
	 * not overlapping a site another order of the bot or an earlier order of the
	 * batch plans, not refused lately for this order, reachable safely, and
	 * where the builder can be given work if it got stuck (WorkAreaOf).
	 * Invalid when there is none. */
	Site SiteInCell(CCircuitUnit* unit, CCircuitDef* built, const OwnOrder& order,
		const springai::AIFloat3& place, const Facings& facings)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float radius = built->GetRadius();
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		const WorkArea& area = WorkAreaOf(unit);
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return AllowsSite(order, area, {position.x, position.z}, radius)
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId)
				&& !batchTaken.Overlaps(position.x, position.z, radius)
				&& terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance());
		};
		return SiteSearch(built, mobileId, place, CELL_SITE_RADIUS, facings, predicate, false);
	}

	/* The place of a structure the policy decides: its facing, then the cells it
	 * finds most likely around its most likely anchors, the first that can be
	 * built on; when none can, the site BARb's site finder gives near the most
	 * likely one. The places stay with the order, to place it again. */
	bool PolicyPlace(CCircuitUnit* unit, CCircuitDef* built, OwnOrder& order, std::string& reason)
	{
		const PolicyModel::Heads* heads = policyModel->HeadsFor(order.answer);
		if (heads == nullptr) {
			reason = "an answer the policy does not have";
			return false;
		}
		order.facings = RankedFacings(std::span(heads->facing).first<FACINGS>());
		order.ranked = RankPlaces(*heads);
		return PlaceRanked(unit, built, order, reason);
	}

	/* The first of the order's ranked places that can be built on, or a site
	 * near the first; false when there is none. */
	bool PlaceRanked(CCircuitUnit* unit, CCircuitDef* built, OwnOrder& order, std::string& reason)
	{
		if (order.ranked.empty()) {
			reason = "the policy has no place for it";
			return false;
		}
		const WorkArea& area = WorkAreaOf(unit);
		const float radius = built->GetRadius();
		Site inCell;
		const auto findSite = [&](const RankedPlace& place) {
			inCell = SiteInCell(unit, built, order, springai::AIFloat3(place.x, 0.f, place.z), order.facings);
			return geom::is_valid(inCell.position);
		};
		const CellSearch cells = SearchRankedCells(order, area, radius, PLACES_TRIED, findSite);
		if (cells.found.has_value()) {
			const std::size_t rank = *cells.found;
			const RankedPlace& place = order.ranked[rank];
			order.pick = Pick::SITE;
			order.x = inCell.position.x;
			order.z = inCell.position.z;
			order.facing = inCell.facing;
			order.place = "a cell near " + place.what + " at " + std::to_string(static_cast<int>(place.x)) + " "
				+ std::to_string(static_cast<int>(place.z)) + ", the policy's place " + std::to_string(rank + 1)
				+ ", p " + Rounded(std::exp(place.logProbability));
			order.placed = PlaceFacts();
			order.placed.what = "site";
			order.placed.by = "policy_cell";
			order.placed.rank = static_cast<int>(rank) + 1;
			order.placed.probability = std::exp(place.logProbability);
			order.placed.cells = cells.failed;
			return true;
		}
		if (area.IsWalledIn()) {  // the search below would go through places out of its reach
			reason = "none of the policy's places is in reach of the builder, which is walled in";
			return false;
		}
		const RankedPlace& best = order.ranked.front();
		if (!std::isfinite(best.x) || !std::isfinite(best.z)) {
			reason = "the policy's place is not finite";
			return false;
		}
		springai::AIFloat3 center(best.x, 0.f, best.z);
		circuit::CTerrainManager::CorrectPosition(center);
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId)
				&& !batchTaken.Overlaps(position.x, position.z, radius)
				&& AllowsSite(order, area, {position.x, position.z}, radius);
		};
		// places refused for this order or its builder and sites its batch took make the result its own
		const bool shared = order.refused.empty() && batchTaken.sites.empty() && batchTaken.ids.empty()
			&& !area.IsLimited();
		std::string where = "near the policy's place";
		const Site site = SiteWhereItCanStand(built, mobileId, center, order.facings, predicate, where, shared);
		if (!geom::is_valid(site.position)) {
			reason = "no site to build it near the policy's place (" + std::to_string(cells.failed) + " cells tried)";
			return false;
		}
		order.pick = Pick::SITE;
		order.x = site.position.x;
		order.z = site.position.z;
		order.facing = site.facing;
		order.place = "a free site at " + std::to_string(static_cast<int>(site.position.x)) + " "
			+ std::to_string(static_cast<int>(site.position.z)) + " " + where + ", after " + std::to_string(cells.failed)
			+ " cells that cannot be built on";
		order.placed = PlaceFacts();
		order.placed.what = "site";
		order.placed.by = where == "near the policy's place" ? "site_near_policy" : "site_where_it_stands";
		order.placed.cells = cells.failed;
		return true;
	}

	/* Keep one dense search per draw. For a shipyard on land, centre it
	 * on the nearest water sector so sparse probes cannot skip a narrow
	 * shore. When distance + POLICY_SITE_RADIUS <= SITE_SEARCH_RADIUS,
	 * widen from there as on crowded ground around the policy's place.
	 * Farther away only search the sector's surroundings. */
	Site SiteWhereItCanStand(CCircuitDef* built, int mobileId, const springai::AIFloat3& place, const Facings& facings,
		circuit::CTerrainManager::TerrainPredicate& predicate, std::string& what, bool shared)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const Site none{-RgtVector, facings.front()};
		if (terrain == nullptr || !std::isfinite(place.x) || !std::isfinite(place.z)) {
			return none;
		}
		const auto* type = terrain->GetImmobileTypeById(built->GetImmobileId());
		const int ownIndex = terrain->GetSectorIndex(place);
		if (type == nullptr || type->sector.contains(ownIndex)) {
			const Site nearbySite = SiteSearch(built, mobileId, place, POLICY_SITE_RADIUS, facings, predicate, shared);
			if (geom::is_valid(nearbySite.position) || searchRefused) {
				return nearbySite;
			}
			// Even when this order cannot share the miss, skip the area it already searched.
			const float reach = SiteSearchRadius(built->GetDef()->GetXSize(), built->GetDef()->GetZSize());
			return SiteSearch(built, mobileId, place, reach, facings, predicate, shared, POLICY_SITE_RADIUS);
		}
		// BARb's GetBuildPosition dereferences the first sector even on a map without water.
		float distance = 0.f;
		const auto* nearest = NearestSector(type->sector, ownIndex, place, distance);
		if (nearest == nullptr) {
			return none;
		}
		springai::AIFloat3 center = nearest->position;
		circuit::CTerrainManager::CorrectPosition(center);
		what = "a site in the nearest area where it can stand, " + std::to_string(static_cast<int>(distance))
			+ " from the place";
		const float radius = SiteSearchRadius(built->GetDef()->GetXSize(), built->GetDef()->GetZSize(), distance);
		return SiteSearch(built, mobileId, center, radius, facings, predicate, shared);
	}

	/* BARb's site finder within `radius` of `center`, every search of the
	 * library, run by RunSiteSearch: in probes charged to the budget of places,
	 * those within a distance a search for this builder mobility class from
	 * about here found nothing lately skipped, remembered when it finds nothing
	 * and is `shared` (its predicate has no term of one order or batch). The
	 * structure faces the first of `facings`. A factory whose units could not
	 * drive out that way is turned to the next of them that lets them, or is
	 * not built there (FactoryExit.h).
	 * Invalid when there is no site or the budget refuses a probe, which sets
	 * `searchRefused`. */
	Site SiteSearch(CCircuitDef* built, int mobileId, const springai::AIFloat3& center, float radius, const Facings& facings,
		circuit::CTerrainManager::TerrainPredicate& predicate, bool shared, float searchedRadius = 0.f)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		Site site{-RgtVector, facings.front()};
		const FactoryExits* exits = ExitsOf(built);
		circuit::CTerrainManager::TerrainPredicate acceptFactory = [&](const springai::AIFloat3& position) {
			if (!predicate(position)) {
				return false;
			}
			const std::optional<Site> faced = FaceFactory(built, *exits, position, facings, predicate);
			site = faced.value_or(site);
			return faced.has_value();
		};
		circuit::CTerrainManager::TerrainPredicate& accept = exits == nullptr ? predicate : acceptFactory;
		const SiteMap map{.width = terrain->GetTerrainWidth(), .height = terrain->GetTerrainHeight()};
		const SearchEnd end = RunSiteSearch(siteSearches, unplaceable, built->GetId(), mobileId, map,
			center.x, center.z, radius, searchedRadius, shared, circuit->GetLastFrame(), [&](SiteProbe probe) {
				const springai::AIFloat3 at(center.x + probe.dx, center.y, center.z + probe.dz);
				const auto start = std::chrono::steady_clock::now();
				const springai::AIFloat3 found = terrain->FindBuildSite(built, at, probe.radius, facings.front(), accept,
					/*isIgnore=*/false, probe.HighResolution());
				const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
				searchMilliseconds += took;
				if (geom::is_valid(found)) {
					if (exits == nullptr) {
						site.position = found;
					}
					return true;
				}
				emptyRingPlaces += PositionsWithin(probe.radius);
				emptyRingMilliseconds += took;
				return false;
			});
		if (end == SearchEnd::REFUSED) {
			searchRefused = true;
		} else if (end == SearchEnd::REMEMBERED) {
			++searchesRemembered;
		}
		return site;
	}

	/* The factory `built` at `position`, free for the first of `facings`: turned
	 * there when its units could not drive out that way (FaceAWayOut). BARb's
	 * site finder says where it can stand turned, as its block mask turns with
	 * it; those searches are charged to the budget of places too. */
	std::optional<Site> FaceFactory(CCircuitDef* built, const FactoryExits& exits, const springai::AIFloat3& position,
		const Facings& facings, circuit::CTerrainManager::TerrainPredicate& predicate)
	{
		const Ground ground = GroundNow();
		if (!ground.Complete()) {
			return Site{position, facings.front()};
		}
		const auto exitOf = [&](const springai::AIFloat3& place, int facing) {
			return ExitOf(ground, enclosedGround, exits, facing, place.x, place.z);
		};
		return FaceAWayOut(position, facings, exitOf, [&](int facing, const auto& accepts) -> std::optional<springai::AIFloat3> {
			if (!siteSearches.Take(circuit->GetLastFrame(), PositionsWithin(CELL_SITE_RADIUS))) {
				return std::nullopt;
			}
			circuit::CTerrainManager::TerrainPredicate accept = [&](const springai::AIFloat3& place) {
				return predicate(place) && accepts(place);
			};
			const springai::AIFloat3 turned = circuit->GetTerrainManager()->FindBuildSite(built, position, CELL_SITE_RADIUS,
				facing, accept, /*isIgnore=*/false, /*isHighRes=*/true);
			return geom::is_valid(turned) ? std::optional(turned) : std::nullopt;
		});
	}

	/* The yards and the products of `built`; null when it is no factory or
	 * everything it makes flies. Read from the engine once for each type. */
	const FactoryExits* ExitsOf(CCircuitDef* built)
	{
		if (Kind(built) != FACTORY) {
			return nullptr;
		}
		const auto [found, isNew] = factoryExits.try_emplace(built->GetId());
		FactoryExits& exits = found->second;
		if (isNew) {
			for (int facing = 0; facing < FACINGS; ++facing) {
				exits.yards[facing] = YardOf(built, facing);
			}
			for (const CCircuitDef::Id id : built->GetBuildOptions()) {
				// the engine gives none for aircraft
				const std::unique_ptr<springai::MoveData> move(circuit->GetCircuitDef(id)->GetDef()->GetMoveData());
				if (move != nullptr) {
					exits.Add({
						.width = move->GetXSize(),
						.maxSlope = move->GetMaxSlope(),
						.depth = move->GetDepth(),
						.travel = static_cast<Travel>(move->GetSpeedModClass()),
					});
				}
			}
			for (const MoveClass& move : exits.products) {
				ReadBars(move.travel);
			}
		}
		return exits.products.empty() ? nullptr : &exits;
	}

	/* Which terrain types stop units that travel this way. Read once: BAR's Lua
	 * never changes them, and a copy of the map's takes as long as many checks. */
	void ReadBars(Travel travel)
	{
		const auto index = static_cast<std::size_t>(travel);
		if (barsRead[index]) {
			return;
		}
		barsRead.set(index);
		const SSkirmishAICallback* engine = Engine();
		std::vector<float> speeds(engine->Map_getSpeedModMap(Id(), static_cast<int>(travel), nullptr, 0));
		engine->Map_getSpeedModMap(Id(), static_cast<int>(travel), speeds.data(), static_cast<int>(speeds.size()));
		const auto stops = [](float speed) { return speed <= 0.f; };
		if (std::ranges::any_of(speeds, stops)) {
			bars[index].resize(speeds.size());
			std::transform(speeds.begin(), speeds.end(), bars[index].begin(), stops);
		}
	}

	static Yard YardOf(CCircuitDef* built, int facing)
	{
		// what an open yard lets units through, of the engine's YardMapStatus: YARD, UNBUILDABLE and EXITONLY
		constexpr int OPEN_YARD = 4 | 16 | 64;
		const bool sideways = facing % 2 == 1;
		const int xSize = built->GetDef()->GetXSize();
		const int zSize = built->GetDef()->GetZSize();
		std::vector<bool> walls(static_cast<std::size_t>(xSize) * zSize, false);
		const std::vector<short> squares = built->GetDef()->GetYardMap(facing);
		if (squares.size() == walls.size()) {
			std::transform(squares.begin(), squares.end(), walls.begin(), [](short square) { return (square & ~OPEN_YARD) != 0; });
		}
		return Yard(sideways ? zSize : xSize, sideways ? xSize : zSize, walls);
	}

	/* The ground as it is this frame: craters and levelled sites change it. */
	Ground GroundNow()
	{
		if (slopesFrame != circuit->GetLastFrame()) {
			circuit->GetMap()->GetSlopeMap(slopes);
			enclosedGround.Clear();
			slopesFrame = circuit->GetLastFrame();
		}
		const SSkirmishAICallback* engine = Engine();
		return {
			.width = circuit->GetMap()->GetWidth(),
			.height = circuit->GetMap()->GetHeight(),
			.cornerHeight = [engine, id = Id()](int x, int z) {
				// not smoothed at a corner; past the last square the engine gives the height just inside the map
				return engine->Map_getElevationAt(id, x * EXIT_SQUARE_SIZE, z * EXIT_SQUARE_SIZE);
			},
			.slopes = slopes,
			.bars = bars,
			.waterDamage = engine->Map_getWaterDamage(Id()),
		};
	}

	/* Whether a structure `built` can stand anywhere on this map: a tidal
	 * generator, a floating converter or a shipyard cannot on a map without
	 * water. Read from BARb's terrain the first time a builder that can build
	 * the type is decided for (CanGive), and kept for the game. */
	bool CanStandOnMap(const CCircuitDef* built) const
	{
		if (built->IsMobile()) {
			return true;
		}
		const auto known = standsOnMap.find(built->GetId());
		if (known != standsOnMap.end()) {
			return known->second;
		}
		const auto* type =
			circuit->GetTerrainManager()->GetImmobileTypeById(built->GetImmobileId());
		const bool stands = type == nullptr || !type->sector.empty();
		standsOnMap.emplace(built->GetId(), stands);
		if (!stands) {
			Log(std::string(built->GetDef()->GetName()) + " can stand nowhere on this map: never given");
			Event(events::Kind::stands_nowhere).Str("unit_def", built->GetDef()->GetName());
		}
		return stands;
	}

	/* Facing towards the middle of the map, as BARb faces its buildings
	 * (IBuilderTask::FindFacing). */
	int Facing(const springai::AIFloat3& position) const
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float width = terrain->GetTerrainWidth();
		const float height = terrain->GetTerrainHeight();
		if (std::fabs(width - 2 * position.x) > std::fabs(height - 2 * position.z)) {
			return (2 * position.x > width) ? UNIT_FACING_WEST : UNIT_FACING_EAST;
		}
		return (2 * position.z > height) ? UNIT_FACING_NORTH : UNIT_FACING_SOUTH;
	}

	/* The extractors of the team and its allies, at the places they were built on. */
	const std::vector<StandingExtractor>& FriendlyExtractors()
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || !circuit->IsInitialized()) {
			cachedFriendlyExtractors.clear();
			cachedFriendlyExtractorsFrame = NO_CACHED_FRAME;
			return cachedFriendlyExtractors;
		}
		const int currentFrame = engine->Game_getCurrentFrame(Id());
		if (cachedFriendlyExtractorsFrame == currentFrame) {
			return cachedFriendlyExtractors;
		}
		cachedFriendlyExtractors.clear();
		const int frame = circuit->GetLastFrame();
		const std::span<int> ids = UnitIdsBuffer();
		const int count = FriendlyUnitsAndFrames(engine, Id(), ids);
		const int team = circuit->GetTeamId();
		for (int index = 0; index < count; ++index) {
			const int unitId = ids[index];
			if (!IsAliveFriendly(unitId, frame, engine->Unit_getHealth(Id(), unitId), dyingUnits)) {
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (!IsUnitDefId(defId, circuit->GetDefCount())) {
				continue;
			}
			CCircuitDef* def = circuit->GetCircuitDef(defId);
			if (def == nullptr || !def->IsMex()) {
				continue;
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			StandingExtractor extractor;
			extractor.x = OnBuildGrid(position[0]);
			extractor.z = OnBuildGrid(position[2]);
			extractor.extracts = def->GetExtractsM();
			extractor.own = engine->Unit_getTeam(Id(), unitId) == team;
			extractor.finished = !engine->Unit_isBeingBuilt(Id(), unitId);
			cachedFriendlyExtractors.push_back(extractor);
		}
		cachedFriendlyExtractorsFrame = currentFrame;
		return cachedFriendlyExtractors;
	}

	/* The metal spots an extractor `built` can go on: one without an extractor
	 * of the team's side, or with a lesser one, the team's own or an ally's,
	 * which it then goes exactly on to upgrade it (UseOfSpot); not taken by
	 * another of our orders or refused lately, one the game lets it be built on
	 * and one the builder can reach safely; each with its rank among the usual
	 * spots. An extractor stands on the spot nearest to it, as the game and
	 * BARb have it, within the reach of an extractor. */
	std::vector<Candidate> FreeSpots(CCircuitUnit* unit, CCircuitDef* built)
	{
		std::vector<Candidate> candidates;
		circuit::CMetalManager* metal = circuit->GetMetalManager();
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		circuit::CMap* map = circuit->GetMap();
		const int frame = circuit->GetLastFrame();
		const auto& spots = metal->GetSpots();
		const float onSpot = built->GetExtrRangeM() > 0.f ? built->GetExtrRangeM() : SPOT_RADIUS;
		std::unordered_map<int, std::vector<StandingExtractor>> standing;  // by spot
		for (const StandingExtractor& extractor : FriendlyExtractors()) {
			const int index = metal->FindNearestSpot(springai::AIFloat3(extractor.x, 0.f, extractor.z));
			if (index >= 0 && index < static_cast<int>(spots.size())
				&& std::hypot(extractor.x - spots[index].position.x, extractor.z - spots[index].position.z) <= onSpot) {
				standing[index].push_back(extractor);
			}
		}
		static const std::vector<StandingExtractor> none;
		const WorkArea& area = WorkAreaOf(unit);
		for (int index = 0; index < static_cast<int>(spots.size()); ++index) {
			const springai::AIFloat3& spot = spots[index].position;
			if (claims.TakenByOther(Pick::SPOT, index, unit->GetId())
				|| batchTaken.Has(Pick::SPOT, index)
				|| claims.IsRefused(Pick::SPOT, index, frame)) {
				continue;
			}
			const auto found = standing.find(index);
			const StandingExtractor* upgraded = nullptr;
			const SpotUse use = UseOfSpot(built->GetExtractsM(), found == standing.end() ? none : found->second, upgraded);
			// BARb's own mark of a spot with an extractor on it is not what stops an upgrade
			if (use == SpotUse::TAKEN || (use == SpotUse::FREE && !metal->IsOpenSpot(index))) {
				continue;
			}
			springai::AIFloat3 position = spot;
			if (upgraded != nullptr) {
				position.x = upgraded->x;
				position.z = upgraded->z;
			}
			if (!area.Allows({position.x, position.z}, built->GetRadius())
				|| !terrain->CanBeBuiltAt(built, position)
				|| !map->IsPossibleToBuildAt(built->GetDef(), position, UNIT_NO_FACING)
				|| !terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())) {
				continue;
			}
			Candidate candidate;
			candidate.id = index;
			candidate.x = position.x;
			candidate.z = position.z;
			candidate.what = "metal spot " + std::to_string(index);
			candidate.kind = "metal_spot";
			for (std::size_t rank = 0; rank < usualSpots.size(); ++rank) {
				const float dx = usualSpots[rank].first - spot.x;
				const float dz = usualSpots[rank].second - spot.z;
				if (dx * dx + dz * dz <= USUAL_SPOT_RADIUS * USUAL_SPOT_RADIUS) {
					candidate.usualRank = static_cast<int>(rank) + 1;
					candidate.what = "usual spot " + std::to_string(rank + 1) + " of " + std::to_string(usualSpots.size())
						+ ", metal spot " + std::to_string(index);
					candidate.kind = "usual_spot";
					break;
				}
			}
			if (upgraded != nullptr) {
				candidate.what += upgraded->own ? ", on its own extractor" : ", on an ally's extractor";
				candidate.forAlly = !upgraded->own;
			}
			candidates.push_back(candidate);
		}
		return candidates;
	}

	/* The geothermal vents a plant `built` can go on, as FreeSpots. */
	std::vector<Candidate> FreeVents(CCircuitUnit* unit, CCircuitDef* built)
	{
		std::vector<Candidate> candidates;
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		circuit::CMap* map = circuit->GetMap();
		const int frame = circuit->GetLastFrame();
		const auto& vents = circuit->GetEnergyManager()->GetSpots();
		const WorkArea& area = WorkAreaOf(unit);
		for (int index = 0; index < static_cast<int>(vents.size()); ++index) {
			const springai::AIFloat3& position = vents[index];
			if (claims.TakenByOther(Pick::SITE, index, unit->GetId()) || claims.IsRefused(Pick::SITE, index, frame)
				|| batchTaken.Has(Pick::SITE, index)
				|| !area.Allows({position.x, position.z}, built->GetRadius())
				|| !map->IsPossibleToBuildAt(built->GetDef(), position, UNIT_NO_FACING)
				|| !terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())) {
				continue;
			}
			Candidate candidate;
			candidate.id = index;
			candidate.x = position.x;
			candidate.z = position.z;
			candidate.what = "geothermal vent " + std::to_string(index);
			candidate.kind = "geothermal_vent";
			candidates.push_back(candidate);
		}
		return candidates;
	}

	/* The team's structures of type `built` under construction that the builder
	 * would help build instead of starting another: a factory anywhere, any other
	 * structure within HELP_DISTANCE of the builder, neither where it cannot get
	 * to (WorkAreaOf). None for a builder that cannot move. */
	std::vector<Candidate> UnderConstruction(CCircuitUnit* unit, CCircuitDef* built)
	{
		std::vector<Candidate> candidates;
		if (!unit->GetCircuitDef()->IsMobile()) {
			return candidates;
		}
		const int frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(frame);
		const bool anywhere = !built->GetBuildOptions().empty() && !built->IsMobile();  // a factory
		const float helpDistance = anywhere ? std::numeric_limits<float>::infinity() : HELP_DISTANCE;
		const WorkArea& area = WorkAreaOf(unit);
		for (const auto& [id, teamUnit] : circuit->GetTeamUnits()) {
			if (teamUnit == unit || teamUnit->GetCircuitDef() != built || !teamUnit->GetUnit()->IsBeingBuilt()) {
				continue;
			}
			const springai::AIFloat3& at = teamUnit->GetPos(frame);
			if (!HelpsBuild(area, {position.x, position.z}, {at.x, at.z}, built->GetRadius(), helpDistance)) {
				continue;
			}
			Candidate candidate;
			candidate.id = id;
			candidate.x = at.x;
			candidate.z = at.z;
			candidate.what = built->GetDef()->GetName() + std::string(" ") + std::to_string(id) + " under construction";
			candidate.kind = "under_construction";
			candidates.push_back(candidate);
		}
		return candidates;
	}

	/* The targets of the job `what` near the unit, and the command each takes:
	 * within its build range for a builder that cannot move, within JOB_RADIUS and
	 * reachable for one that can.
	 *   repair: a damaged finished unit of the team or an ally;
	 *   assist: a unit under construction (help build it), or a factory of the team
	 *           that is the bottleneck (guard it, FactoryHelp.h);
	 *   reclaim: a feature with metal or energy in it (a rock, a wreck, a tree:
 *            players reclaim trees for energy) that no other order of ours
 *            reclaims;
	 *   resurrect: a wreck that can be resurrected, likewise. */
	void JobTargets(CCircuitUnit* unit, const std::string& what, std::vector<Candidate>& candidates,
		std::vector<Command>& commands)
	{
		CCircuitDef* def = unit->GetCircuitDef();
		const bool mobile = def->IsMobile();
		const int frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(frame);
		const float buildDistance = def->GetBuildDistance();
		const float radius = mobile ? JOB_RADIUS : buildDistance * 0.9f;
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const WorkArea& area = WorkAreaOf(unit);
		auto add = [&](int id, const springai::AIFloat3& at, const std::string& name, Command command) {
			const bool isFeature = command == Command::RECLAIM || command == Command::RESURRECT;
			if (batchTaken.Has(Pick::TARGET, id, isFeature)) {
				return;  // an earlier order of the batch works on it
			}
			Candidate candidate;
			candidate.id = id;
			candidate.x = at.x;
			candidate.z = at.z;
			candidate.what = name + " " + std::to_string(id);
			candidate.kind = isFeature ? "feature" : "unit";
			candidates.push_back(candidate);
			commands.push_back(command);
		};
		if (what == RECLAIM_UNIT_ANSWER) {
			if (policyModel == nullptr) {
				return;
			}
			circuit->UpdateFriendlyUnits();
			auto units = circuit->GetCallback()->GetFriendlyUnitsIn(position, radius);
			for (springai::Unit* candidate : units) {
				auto [ally, isTeam] = circuit->GetTeamOrAllyUnit(candidate);
				if (ally == nullptr || !isTeam || ally->GetId() == unit->GetId()) {
					continue;
				}
				CCircuitDef* targetDef = ally->GetCircuitDef();
				if (targetDef == nullptr || targetDef->IsMobile() || targetDef->IsRoleComm()
					|| !targetDef->IsReclaimable()) {
					continue;
				}
				springai::AIFloat3 at = candidate->GetPos();
				circuit::CTerrainManager::CorrectPosition(at);
				if (mobile && (!area.Allows({at.x, at.z}, targetDef->GetRadius())
						|| !terrain->CanReachAt(unit, at, buildDistance))) {
					continue;
				}
				add(ally->GetId(), at, targetDef->GetDef()->GetName(), Command::RECLAIM_UNIT);
			}
			utils::free(units);
			return;
		}
		if (what == "repair" || what == "assist") {
			factoriesWithoutNeed = 0;
			circuit->UpdateFriendlyUnits();
			auto units = circuit->GetCallback()->GetFriendlyUnitsIn(position, radius);
			if (what == "assist") {
				AppendFramesIn(units, position, radius);
			}
			for (springai::Unit* candidate : units) {
				auto [ally, isTeam] = circuit->GetTeamOrAllyUnit(candidate);
				if (ally == nullptr || ally->GetId() == unit->GetId()) {
					continue;
				}
				springai::AIFloat3 at = candidate->GetPos();
				// inside the map, as BARb's own callers keep every position they ask about:
				// an aircraft can be outside it, and BARb's terrain has no sector there
				circuit::CTerrainManager::CorrectPosition(at);
				if (mobile && (!area.Allows({at.x, at.z}, ally->GetCircuitDef()->GetRadius())
						|| !terrain->CanReachAt(unit, at, buildDistance))) {
					continue;
				}
				const std::string name = ally->GetCircuitDef()->GetDef()->GetName();
				const bool beingBuilt = candidate->IsBeingBuilt();
				if (what == "repair" && !beingBuilt && candidate->GetHealth() < candidate->GetMaxHealth()) {
					add(ally->GetId(), at, name, Command::REPAIR);
				} else if (what == "assist" && beingBuilt) {
					add(ally->GetId(), at, name + " under construction", Command::HELP_BUILD);
				} else if (what == "assist" && isTeam && !ally->GetCircuitDef()->GetBuildOptions().empty()
					&& !ally->GetCircuitDef()->IsMobile()) {
					const auto rests = factoryRests.find(ally->GetId());
					if ((rests == factoryRests.end() || frame >= rests->second) && NeedsHelp(ally->GetId(), def, false)) {
						add(ally->GetId(), at, "factory " + name, Command::GUARD);
					} else {
						++factoriesWithoutNeed;
					}
				}
			}
			utils::free(units);
			return;
		}
		if (what != "reclaim" && what != "resurrect") {
			return;
		}
		const bool resurrect = what == "resurrect";
		auto* callback = circuit->GetCallback();
		std::vector<springai::Feature*> features = callback->GetFeaturesIn(position, radius);
		springai::Resource* metalResource = circuit->GetEconomyManager()->GetMetalRes();
		springai::Resource* energyResource = circuit->GetEconomyManager()->GetEnergyRes();
		for (springai::Feature* feature : features) {
			const int id = feature->GetFeatureId();
			springai::AIFloat3 at = feature->GetPosition();
			circuit::CTerrainManager::CorrectPosition(at);
			if (claims.TakenByOther(Pick::TARGET, id, unit->GetId()) || claims.IsRefused(Pick::TARGET, id, frame)
				|| (mobile && (!terrain->CanReachAtSafe2(unit, at, buildDistance)
					|| (area.IsLimited() && !area.Allows({at.x, at.z}, FeatureRadius(id)))))) {
				continue;
			}
			const std::unique_ptr<springai::FeatureDef> featureDef(feature->GetDef());
			if (featureDef == nullptr) {
				continue;
			}
			const std::string name = featureDef->GetName();
			const bool fits = resurrect ? callback->Feature_IsResurrectable(id)
				: featureDef->IsReclaimable()
					&& (featureDef->GetContainedResource(metalResource) >= 1.f
						|| featureDef->GetContainedResource(energyResource) >= 1.f);
			if (fits) {
				add(id, at, name, resurrect ? Command::RESURRECT : Command::RECLAIM);
			}
		}
		utils::free_clear(features);
	}

	/* The frames within `radius` of `position` that the engine's friendly list
	 * leaves out (FramesToHelpIn). */
	void AppendFramesIn(std::vector<springai::Unit*>& units, const springai::AIFloat3& position, float radius) const
	{
		float center[3];
		position.LoadInto(center);
		const std::span<int> ids = UnitIdsBuffer();
		const int count = FramesToHelpIn(Engine(), Id(), center, radius, circuit->GetLastFrame(), dyingUnits, ids);
		for (const int unitId : ids.first(count)) {
			units.push_back(springai::WrappUnit::GetInstance(Id(), unitId));
		}
	}

	/* Where the builder can be given work. BARb's terrain, by which a place is
	 * reachable, knows only the ground, so after the builder got stuck here the
	 * engine's path finder, which knows the structures, says how far it gets. */
	const WorkArea& WorkAreaOf(CCircuitUnit* unit)
	{
		const int frame = circuit->GetLastFrame();
		if (const WorkArea* area = stuckBuilders.KnownArea(unit->GetId(), frame)) {
			return *area;
		}
		springai::AIFloat3 position = unit->GetPos(frame);
		circuit::CTerrainManager::CorrectPosition(position);  // the path finder takes no place off the map
		// the engine gives none for aircraft
		const std::unique_ptr<springai::MoveData> move(unit->GetCircuitDef()->GetDef()->GetMoveData());
		const StuckBuilders::Builder builder{
			.unitId = unit->GetId(),
			.at = {position.x, position.z},
			.buildDistance = unit->GetCircuitDef()->GetBuildDistance(),
			.flies = move == nullptr,
		};
		const int pathType = move == nullptr ? -1 : move->GetPathType();
		const auto onMap = [](const MapPoint& point) {
			springai::AIFloat3 corrected(point.x, 0.f, point.z);
			circuit::CTerrainManager::CorrectPosition(corrected);
			return MapPoint{corrected.x, corrected.z};
		};
		const auto groundLeadsTo = [&](const WayOut& way) {
			return circuit->GetTerrainManager()->CanReachAt(unit, springai::AIFloat3(way.goal.x, 0.f, way.goal.z), way.radius);
		};
		std::optional<WaysOut> ways;  // most builders take no search
		return stuckBuilders.AreaOf(builder, frame, [&](const MapPoint& from, int way) {
			if (!ways.has_value()) {
				ways = WaysOutFrom(from, onMap, groundLeadsTo);
			}
			return FarthestOnPath(from, (*ways)[way], position.y, pathType);
		});
	}

	/* The last place of the engine's path from `start` along `way`, or the first
	 * that is OUT_DISTANCE away. Where structures or the ground bar the way, the
	 * path ends at the place nearest to the goal. None when there is no path at
	 * all, the goal when the engine does not tell its waypoints. */
	std::optional<MapPoint> FarthestOnPath(const MapPoint& start, const WayOut& way, float y, int pathType) const
	{
		springai::Pathing* pathing = circuit->GetPathing();
		const int path = pathing->InitPath(springai::AIFloat3(start.x, y, start.z),
			springai::AIFloat3(way.goal.x, y, way.goal.z), pathType, way.radius);
		if (path == 0) {
			return std::nullopt;
		}
		std::optional<MapPoint> last;
		for (int read = 0; read < WAYPOINTS_READ; ++read) {
			const springai::AIFloat3 waypoint = pathing->GetNextWaypoint(path);
			if (waypoint.x < 0.f || waypoint.z < 0.f) {
				break;  // the engine's answer for no waypoint
			}
			if (last.has_value() && last->x == waypoint.x && last->z == waypoint.z) {
				break;
			}
			last = MapPoint{waypoint.x, waypoint.z};
			if (!last->IsWithin(OUT_DISTANCE, start)) {
				break;
			}
		}
		pathing->FreePath(path);
		return last.value_or(way.goal);
	}

	/* The order becomes ours, with the orders of its batch queued after it: its
	 * task, their places and targets taken, the log lines. */
	IUnitTask* Give(CCircuitUnit* unit, const OwnOrder& order, const std::vector<OwnOrder>& batch = {},
		const QueueChange& queueChange = {})
	{
		auto* task = new OwnOrderTask(unit->GetManager(), this);  // its first reference is ours
		Given& given = orders[order.unitId];
		given = {.order = order, .task = task, .batch = batch, .queueChange = queueChange};
		Record(order, batch);
		return task;
	}

	/* The orders decided, for the history, the claims and the events. */
	void Record(const OwnOrder& order, const std::vector<OwnOrder>& batch)
	{
		std::vector<std::string> answers;
		for (const OwnOrder& queued : batch) {
			answers.push_back(queued.answer);
		}
		queuedAnswers.Set(order.unitId, order.givenFrame, std::move(answers));
		ClaimFor(order);
		for (const OwnOrder& queued : batch) {
			ClaimFor(queued);
		}
		if (order.command == Command::FIGHT) {
			UnitOf(Event(events::Kind::tower_on_fight), order.unitId);
		} else if (order.command == Command::WAIT) {
			++waitsGiven;
			UnitOf(Event(events::Kind::order_wait), order.unitId).Int("frames", order.untilFrame - order.givenFrame);
		} else {
			++ordersGiven;
			OrderEvent(order, 1);
		}
		for (std::size_t index = 0; index < batch.size(); ++index) {
			OrderEvent(batch[index], static_cast<int>(index) + 2);
		}
	}

	/* The order given (`position` 1) or queued after it as the batch's
	 * `position`th, in the events. */
	void OrderEvent(const OwnOrder& order, int position)
	{
		events::Event event(Id(), circuit->GetTeamId(), circuit->GetLastFrame(), events::Kind::order);
		UnitOf(event, order.unitId)
			.Str("answer", order.answer)
			.Int("position", position)
			.Str("command", events::Code(CommandName(order.command)));
		if (order.command == Command::BUILD && !order.built.empty()) {
			event.Str("built", order.built);
		}
		if (order.command == Command::BUILD && order.pick == Pick::TARGET) {
			event.Int("units", order.units);
		}
		event.Num("x", order.x).Num("z", order.z);
		if (order.targetId >= 0) {
			event.Int("target", order.targetId);
		}
		if (order.spot >= 0) {
			event.Int("spot", order.spot);
		}
		Place(event, order.placed, order.pick);
	}

	static void Place(events::Event& event, const PlaceFacts& placed, Pick pick)
	{
		event.Object("place").Str("pick", PickName(pick)).Str("what", placed.what).Str("by", placed.by);
		if (placed.rank >= 0) {
			event.Int("rank", placed.rank);
		}
		if (placed.probability >= 0.f) {
			event.Num("p", placed.probability);
		}
		if (placed.seen >= 0) {
			event.Int("seen", placed.seen);
		}
		if (placed.candidates >= 0) {
			event.Int("candidates", placed.candidates);
		}
		if (placed.cells >= 0) {
			event.Int("cells", placed.cells);
		}
		if (placed.usualRank > 0) {
			event.Int("usual_rank", placed.usualRank);
		}
		if (placed.mean >= 0.0) {
			event.Num("mean", placed.mean);
		}
		event.End();
	}

	static std::string Described(const OwnOrder& order)
	{
		return CommandName(order.command)
			+ (order.built.empty() || order.command != Command::BUILD ? "" : " " + order.built) + ", " + order.place;
	}

	/* The order plans a structure `built` at its place: the site is the order's
	 * (Claims), and a blocker on BARb's blocking map, as BARb's builder tasks
	 * put one on the sites they plan (IBuilderTask::SetBuildPos), so that BARb's
	 * site finder keeps its gap around the site before the structure exists. */
	void TakeSite(const OwnOrder& order, CCircuitDef* built)
	{
		if (built == nullptr) {
			claims.TakeSite(order.x, order.z, 0.f, order.unitId);
			return;
		}
		const springai::AIFloat3 place = circuit::CTerrainManager::Pos2BuildPos(built,
			springai::AIFloat3(order.x, 0.f, order.z), order.facing);
		if (!plannedSites.Take(order.unitId, {built, place.x, place.z, order.facing})) {
			return;  // taken already, as an order of its batch
		}
		claims.TakeSite(order.x, order.z, built->GetRadius(), order.unitId);
		circuit->GetTerrainManager()->AddBlocker(built, place, order.facing);
	}

	void UnmarkPlan(const PlannedSites<CCircuitDef*>::Site& site)
	{
		circuit->GetTerrainManager()->DelBlocker(site.built, springai::AIFloat3(site.x, 0.f, site.z), site.facing);
	}

	void FreeClaims(int unitId)
	{
		claims.Free(unitId);
		for (const auto& site : plannedSites.Free(unitId)) {
			UnmarkPlan(site);
		}
	}

	void ClaimFor(const OwnOrder& order)
	{
		if (order.spot >= 0) {
			claims.Take(Pick::SPOT, order.spot, order.unitId);
		} else if (order.IsStructure() && order.targetId >= 0) {
			claims.Take(Pick::SITE, order.targetId, order.unitId);  // a geothermal vent
		} else if (order.IsStructure()) {
			CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
			TakeSite(order, built);
		} else if (order.command == Command::RECLAIM || order.command == Command::RESURRECT) {
			claims.Take(Pick::TARGET, order.targetId, order.unitId);
		}
	}

	/* Sends the order's commands, with the command options `options`; false when
	 * its target is gone. */
	bool Send(CCircuitUnit* unit, OwnOrder& order, short options = 0, bool setsPriority = true)
	{
		CCircuitDef* builtDef = order.IsBuild() ? circuit->GetCircuitDef(order.built.c_str()) : nullptr;
		CommandsGiven(order, EngineCommandId(order.command, builtDef != nullptr ? builtDef->GetId() : 0));
		springai::Unit* engineUnit = unit->GetUnit();
		const springai::AIFloat3 at(order.x, circuit->GetMap()->GetElevationAt(order.x, order.z), order.z);
		switch (order.command) {
			case Command::BUILD: {
				CCircuitDef* built = builtDef;
				if (built == nullptr) {
					return false;
				}
				if (Kind(unit->GetCircuitDef()) != FACTORY && setsPriority) {
					// economy first: while the team stalls, what is not economy builds at low
					// priority. BAR's priority is one state of the builder (the gadget
					// unit_builder_priority), not part of an order, so the batch's first
					// structure sets it (PriorityOrder); a later one would override it
					const bool economy = built->IsMex() || built->GetDef()->IsNeedGeo()
						|| circuit->GetEconomyManager()->GetEnergyMake(built) > 0.f;
					unit->CmdBARPriority(economy || !Stalling() ? 1.f : 0.f);
				}
				if (Kind(unit->GetCircuitDef()) == FACTORY) {
					// as a player clicks them: a ctrl-click for each 20, a shift-click for each 5
					const springai::AIFloat3 place = unit->GetPos(order.givenFrame);
					for (short click : FactoryClicks(order.units)) {
						engineUnit->Build(built->GetDef(), place, order.facing, static_cast<short>(options | click), INT_MAX);
					}
					return true;
				}
				const auto site = circuit::CTerrainManager::Pos2BuildPos(built, at, order.facing);
				order.siteX = site.x;
				order.siteZ = site.z;
				engineUnit->Build(built->GetDef(), at, order.facing, options, INT_MAX);
				return true;
			}
			case Command::HELP_BUILD:
			case Command::REPAIR:
			case Command::GUARD: {
				circuit::CAllyUnit* target = circuit->GetFriendlyUnit(order.targetId);
				if (target == nullptr) {
					return false;
				}
				if (order.command == Command::GUARD) {
					engineUnit->Guard(target->GetUnit(), options, INT_MAX);
				} else {
					engineUnit->Repair(target->GetUnit(), options, INT_MAX);
				}
				return true;
			}
			case Command::RECLAIM_UNIT: {
				CCircuitUnit* target = circuit->GetTeamUnit(order.targetId);
				if (target == nullptr || target->GetUnit() == nullptr) {
					return false;
				}
				engineUnit->ReclaimUnit(target->GetUnit(), options, INT_MAX);
				return true;
			}
			case Command::RECLAIM:
			case Command::RESURRECT: {
				const int unitLimit = order.command == Command::RESURRECT ? Engine()->Unit_getMax(Id()) : 0;
				const int target = FeatureCommandTarget(order.command, order.targetId, unitLimit);
				if (target < 0) {
					return false;
				}
				// The wrapper forwards just this ID. Never query a feature using the encoded target.
				std::unique_ptr<springai::Feature> feature(springai::WrappFeature::GetInstance(Id(), target));
				if (!feature) {
					return false;
				}
				if (order.command == Command::RECLAIM) {
					engineUnit->ReclaimFeature(feature.get(), options, INT_MAX);
				} else {
					engineUnit->Resurrect(feature.get(), options, INT_MAX);
				}
				return true;
			}
			case Command::FIGHT:
				// helps build, repairs and reclaims in reach, enemy units too (meta); to a
				// place it cannot get within 64 of, it never ends (TurretFightPlace). At low
				// build priority, as BAR's own widget sets players' turrets: it spends only
				// what the other builders and the factories leave
				unit->CmdBARPriority(0.f);
				engineUnit->Fight(at, static_cast<short>(options | META_OPTION), INT_MAX);
				return true;
			case Command::WAIT:
				return true;
		}
		return false;
	}

	/* One of the team's resources as the engine gives it (FactoryHelp.h). */
	Stock ReadStock(int resourceId) const
	{
		Stock stock;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || resourceId < 0) {
			return stock;
		}
		stock.current = engine->Economy_getCurrent(Id(), resourceId);
		stock.storage = engine->Economy_getStorage(Id(), resourceId);
		stock.income = engine->Economy_getIncome(Id(), resourceId);
		stock.pull = engine->Economy_getPull(Id(), resourceId);
		return stock;
	}

	/* What the factory `factoryId` builds: the last unit it started, while it
	 * is still under construction. */
	Buildee FactoryBuildee(int factoryId) const
	{
		Buildee buildee;
		const auto found = lastStarted.find(factoryId);
		if (found == lastStarted.end()) {
			return buildee;
		}
		const SSkirmishAICallback* engine = Engine();
		CCircuitUnit* built = circuit->GetTeamUnit(found->second);
		// a factory with nothing queued builds nothing, whatever unit now has the id it started
		if (built == nullptr || engine->Unit_getCurrentCommands(Id(), factoryId) <= 0
			|| engine->Unit_getDef(Id(), found->second) < 0
			|| !engine->Unit_isBeingBuilt(Id(), found->second)) {
			return buildee;
		}
		CCircuitDef* def = built->GetCircuitDef();
		buildee.building = true;
		buildee.metal = def->GetCostM();
		buildee.energy = def->GetCostE();
		buildee.buildTime = def->GetBuildTime();
		return buildee;
	}

	/* Whether a helper of type `helper` should guard the team's factory
	 * `factoryId`: the factory is the bottleneck (FactoryHelp.h); `guarding`
	 * when the helper guards it already. */
	bool NeedsHelp(int factoryId, const CCircuitDef* helper, bool guarding) const
	{
		return FactoryNeedsHelp(FactoryBuildee(factoryId), ReadStock(MetalResourceId()), ReadStock(EnergyResourceId()),
			helper->GetWorkerTime(), guarding);
	}

	/* Whether the team stalls: metal or energy nearly gone while it spends more
	 * than it earns. */
	bool Stalling() const
	{
		circuit::CEconomyManager* economy = circuit->GetEconomyManager();
		return economy->IsMetalEmpty() || economy->IsEnergyEmpty();
	}

	/* A build that started nothing: its place is refused, and the order placed
	 * again without it and sent. False when no other place is left (for a unit of
	 * a factory: the same order sent again). */
	/* How placing an order again went. */
	enum class Placed { AGAIN, NOT, REFUSED };

	Placed PlaceAgain(CCircuitUnit* unit, OwnOrder& order)
	{
		const int frame = circuit->GetLastFrame();
		if (order.spot >= 0) {
			claims.Refused(Pick::SPOT, order.spot, frame);
		} else if (order.IsStructure() && order.targetId >= 0) {
			claims.Refused(Pick::SITE, order.targetId, frame);
		}
		++order.attempts;
		if (order.IsStructure()) {
			siteSearches.NewDecision(frame);  // its own allowance: it runs outside any decision
			searchRefused = false;
			FreeClaims(order.unitId);
			OwnOrder placed = order;
			placed.spot = -1;
			placed.targetId = -1;
			placed.refused.push_back({order.x, order.z});
			std::string reason;
			CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
			// with the places the policy ranked for this order; without them (a
			// geothermal plant, an extractor whose spots it did not see) by the
			// nearest candidate, not by the policy's last decision, which is another builder's
			bool placedAgain = false;
			if (!WorkAreaOf(unit).isKnown) {
				searchRefused = true;  // the paths of this frame are used up: tried again in the next
			} else if (built != nullptr && policyModel != nullptr && !order.ranked.empty()) {
				placedAgain = PlaceFromRanked(unit, built, placed, reason);
			} else if (built != nullptr) {
				const ScopedFlag byNearest(placingAgain);
				placedAgain = PlaceStructure(unit, built, placed, RequestFor(unit, order.answer), reason);
			}
			if (!placedAgain) {
				Event(events::Kind::not_placed_again)
					.Int("unit", order.unitId)
					.Str("answer", order.answer)
					.Str("reason", searchRefused ? std::string(SEARCH_REFUSED_REASON) : reason)
					.Str("code", searchRefused ? "search_refused" : "refused");
				if (searchRefused) {
					--order.attempts;  // no attempt used: no search said there is no site
					return Placed::REFUSED;
				}
				return Placed::NOT;
			}
			order = placed;
			if (order.spot >= 0) {
				claims.Take(Pick::SPOT, order.spot, order.unitId);
			} else if (order.targetId >= 0) {
				claims.Take(Pick::SITE, order.targetId, order.unitId);
			} else {
				TakeSite(order, built);
			}
		}
		order.progressFrame = frame;
		{
			events::Event event(Id(), circuit->GetTeamId(), frame, events::Kind::placed_again);
			UnitOf(event, order.unitId)
				.Str("answer", order.answer)
				.Int("attempt", order.attempts)
				.Int("attempts", PLACE_ATTEMPTS);
			if (!order.refused.empty()) {
				event.Num("refused_x", order.refused.back().first).Num("refused_z", order.refused.back().second);
			}
			event.Num("x", order.x).Num("z", order.z);
			Place(event, order.placed, order.pick);
		}
		if (!Send(unit, order)) {
			return Placed::NOT;
		}
		CommandsOnTheirWay(order, {}, QueuedCommands(order.unitId));  // its batch is gone (OrderOver)
		return Placed::AGAIN;
	}

	/* A structure placed again by the places the policy ranked when it was
	 * decided: the free metal spot it ranked highest, or the first of its places
	 * that can be built on. */
	bool PlaceFromRanked(CCircuitUnit* unit, CCircuitDef* built, OwnOrder& order, std::string& reason)
	{
		if (order.ranked.front().spot < 0) {
			return PlaceRanked(unit, built, order, reason);
		}
		const std::vector<Candidate> candidates = FreeSpots(unit, built);
		for (std::size_t rank = 0; rank < order.ranked.size(); ++rank) {
			for (const Candidate& candidate : candidates) {
				if (candidate.id != order.ranked[rank].spot) {
					continue;
				}
				order.pick = Pick::SPOT;
				order.spot = candidate.id;
				order.forAlly = candidate.forAlly;
				order.x = candidate.x;
				order.z = candidate.z;
				order.place = candidate.what + " at " + std::to_string(static_cast<int>(candidate.x)) + " "
					+ std::to_string(static_cast<int>(candidate.z)) + ", the policy's choice " + std::to_string(rank + 1)
					+ ", p " + Rounded(std::exp(order.ranked[rank].logProbability)) + ", of "
					+ std::to_string(candidates.size()) + " free spots";
				order.placed = PlaceFacts();
				order.placed.what = candidate.kind;
				order.placed.by = "policy";
				order.placed.rank = static_cast<int>(rank) + 1;
				order.placed.probability = std::exp(order.ranked[rank].logProbability);
				order.placed.candidates = static_cast<int>(candidates.size());
				order.placed.usualRank = candidate.usualRank;
				return true;
			}
		}
		reason = "no free metal spot for it";
		return false;
	}

	/* Looks up a live unit's current (x, z) and model radius, matching Recoil's
	 * `buildeeRadius` (CUnit::PreInit). Returns false when the unit is gone or
	 * unavailable so the caller can fall back to the order's stored coordinates
	 * and radius. */
	bool LiveUnitTarget(int targetUnitId, int frame, float& targetX, float& targetZ, float& targetRadius) const
	{
		if (targetUnitId < 0) {
			return false;
		}
		if (circuit::CAllyUnit* target = circuit->GetFriendlyUnit(targetUnitId); target != nullptr) {
			const springai::AIFloat3& targetPosition = target->GetPos(frame);
			targetX = targetPosition.x;
			targetZ = targetPosition.z;
			if (CCircuitDef* targetDef = target->GetCircuitDef(); targetDef != nullptr) {
				targetRadius = std::max(0.f, targetDef->GetRadius());
			}
			return true;
		}
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return false;
		}
		const int unitDefId = engine->Unit_getDef(Id(), targetUnitId);
		if (unitDefId <= 0) {
			return false;
		}
		float targetPosition[3] = {0.f, 0.f, 0.f};
		engine->Unit_getPos(Id(), targetUnitId, targetPosition);
		targetX = targetPosition[0];
		targetZ = targetPosition[2];
		targetRadius = std::max(0.f, engine->UnitDef_getRadius(Id(), unitDefId));
		return true;
	}

	/* Estimated build radius of a feature (wreck, heap, rock, tree): uses the
	 * resurrected unit's model radius when available (matches Recoil's
	 * CFeature::buildeeRadius for wrecks), and at least half the feature's
	 * footprint diagonal as a fallback for non-resurrectable features. */
	float FeatureRadius(int featureId) const
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || featureId < 0) {
			return 0.f;
		}
		float radius = 0.f;
		const int resurrectDefId = engine->Feature_getResurrectDef(Id(), featureId);
		if (resurrectDefId > 0) {
			radius = std::max(radius, engine->UnitDef_getRadius(Id(), resurrectDefId));
		}
		const int featureDefId = engine->Feature_getDef(Id(), featureId);
		if (featureDefId > 0) {
			const float footprintX = static_cast<float>(engine->FeatureDef_getXSize(Id(), featureDefId));
			const float footprintZ = static_cast<float>(engine->FeatureDef_getZSize(Id(), featureDefId));
			const float halfDiagonal = 0.5f * static_cast<float>(SQUARE_SIZE) * std::hypot(footprintX, footprintZ);
			radius = std::max(radius, halfDiagonal);
		}
		return radius;
	}

	/* Target's build radius when an order is prepared, stored on OwnOrder so
	 * AtWork has it for both the first order and every order in its batch. */
	float TargetRadius(const OwnOrder& order) const
	{
		switch (order.command) {
			case Command::BUILD: {
				CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
				return built == nullptr ? 0.f : std::max(0.f, built->GetRadius());
			}
			case Command::HELP_BUILD:
			case Command::REPAIR:
			case Command::GUARD:
			case Command::RECLAIM_UNIT: {
				float unusedX = 0.f;
				float unusedZ = 0.f;
				float radius = 0.f;
				if (LiveUnitTarget(order.targetId, circuit->GetLastFrame(), unusedX, unusedZ, radius)) {
					return radius;
				}
				return 0.f;
			}
			case Command::RECLAIM:
			case Command::RESURRECT:
				return FeatureRadius(order.targetId);
			case Command::FIGHT:
			case Command::WAIT:
				return 0.f;
		}
		return 0.f;
	}

	/* Whether the builder of `given`, at (x, z), works on the order of its batch
	 * it is on. Recoil's builder range is `buildDistance + buildeeRadius` (the
	 * structure, unit or feature's model radius); near a job's target it is
	 * widened by REACH_MARGIN for 2D/3D elevation and turning slack. */
	bool AtWork(const Given& given, int frame, float x, float z, float buildDistance) const
	{
		const std::vector<QueuedCommand> queued = ReadQueue(given.order.unitId);
		const OrderUnderWay current = CurrentOrderOf(given.order, given.batch, queued, Engine()->Unit_getMax(Id()));
		const auto see = [&](const OwnOrder& order) {
			WorkSeen seen;
			if (order.IsStructure()) {
				const BuildReach builder{
					.x = x, .z = z, .range = WorkReach(buildDistance, order.targetRadius, BUILD_RANGE_SLACK)};
				seen.inBuildRange = builder.Covers(order.siteX, order.siteZ);
				seen.needsWork = seen.inBuildRange && StructureNeedsWorkAt(order, builder, frame);
				seen.clearsSite = ClearsSite(queued, x, z, buildDistance);
				return seen;
			}
			float targetX = order.x;
			float targetZ = order.z;
			float targetRadius = order.targetRadius;
			if (order.command == Command::RESURRECT && current.resurrected >= 0) {
				if (!LiveUnitTarget(current.resurrected, frame, targetX, targetZ, targetRadius)) {
					return seen;  // it died: nothing left to repair
				}
			} else if (order.command == Command::HELP_BUILD || order.command == Command::REPAIR
				|| order.command == Command::GUARD || order.command == Command::RECLAIM_UNIT) {
				LiveUnitTarget(order.targetId, frame, targetX, targetZ, targetRadius);
			}
			seen.inReach = WithinWorkReach(x, z, targetX, targetZ, buildDistance, targetRadius, REACH_MARGIN);
			return seen;
		};
		return WorksOnCurrentOrder(given.order, given.batch, current, see);
	}

	/* Whether a structure that `builder`, on `order`, can be at work on stands at
	 * its site (IsWorkedOnFrom). Another builder of its side may have started it,
	 * of which the order knows nothing. */
	bool StructureNeedsWorkAt(const OwnOrder& order, const BuildReach& builder, int frame) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int defId = -order.commandId;
		const int allyTeam = engine->Game_getMyAllyTeam(Id());
		const int xSquares = engine->UnitDef_getXSize(Id(), defId);
		const int zSquares = engine->UnitDef_getZSize(Id(), defId);
		const Footprint ordered = FootprintAt(order.siteX, order.siteZ, xSquares, zSquares, order.facing);
		const auto needsWork = [&](int unitId) {
			const float health = engine->Unit_getHealth(Id(), unitId);
			if (engine->Unit_getDef(Id(), unitId) != defId || engine->Unit_getAllyTeam(Id(), unitId) != allyTeam
				|| !IsAliveFriendly(unitId, frame, health, dyingUnits)) {
				return false;
			}
			float position[3];
			engine->Unit_getPos(Id(), unitId, position);
			const Footprint standing = FootprintAt(
				position[0], position[2], xSquares, zSquares, engine->Unit_getBuildingFacing(Id(), unitId));
			return IsWorkedOnFrom(builder, ordered, standing, engine->Unit_isBeingBuilt(Id(), unitId),
				health < engine->Unit_getMaxHealth(Id(), unitId));
		};
		if (order.startedUnit >= 0 && needsWork(order.startedUnit)) {
			return true;
		}
		// the middles of 2 footprints that overlap are at most this far apart
		const float apart = 2.f * std::hypot(ordered.halfX, ordered.halfZ);
		constexpr bool SPHERICAL = false;  // whatever the height it floats or stands at
		float site[3] = {order.siteX, 0.f, order.siteZ};
		const std::span<int> ids = UnitIdsBuffer();
		const int friendly = engine->getFriendlyUnitsIn(
			Id(), site, apart, SPHERICAL, ids.data(), static_cast<int>(ids.size()));
		if (std::ranges::any_of(ids.first(friendly), needsWork)) {
			return true;
		}
		// a frame just started is neutral, and not in the friendly list (FriendlyFrames.h)
		const int neutral = engine->getNeutralUnitsIn(
			Id(), site, apart, SPHERICAL, ids.data(), static_cast<int>(ids.size()));
		return std::ranges::any_of(ids.first(neutral), needsWork);
	}

	/* Whether a builder on a structure's order reclaims a feature first: the
	 * engine puts that command in front of the build when one is in the way. */
	bool ClearsSite(const std::vector<QueuedCommand>& queued, float x, float z, float buildDistance) const
	{
		if (queued.empty() || queued.front().id != CMD_RECLAIM_ID || queued.front().parameterCount != 1) {
			return false;
		}
		const SSkirmishAICallback* engine = Engine();
		const int featureId = static_cast<int>(queued.front().parameters[0]) - engine->Unit_getMax(Id());
		if (featureId < 0 || engine->Feature_getDef(Id(), featureId) < 0) {
			return false;
		}
		float position[3];
		engine->Feature_getPosition(Id(), featureId, position);
		return WithinWorkReach(x, z, position[0], position[2], buildDistance, FeatureRadius(featureId), REACH_MARGIN);
	}

	/* The builder got stuck: until it gets away from here it is not given work
	 * at the place of the order it was on, nor work that it cannot get to. */
	void RememberStuck(CCircuitUnit* unit, const Given& given, int frame)
	{
		const int unitId = unit->GetId();
		const OrderUnderWay current = CurrentOrderOf(given.order, given.batch, ReadQueue(unitId), Engine()->Unit_getMax(Id()));
		const OwnOrder& order = OrderAt(given.order, given.batch, current.position.value_or(0));
		float targetX = order.x;
		float targetZ = order.z;
		float targetRadius = order.targetRadius;
		if (current.resurrected >= 0) {
			LiveUnitTarget(current.resurrected, frame, targetX, targetZ, targetRadius);
		} else if (!order.IsBuild() && order.command != Command::RECLAIM && order.command != Command::RESURRECT) {
			LiveUnitTarget(order.targetId, frame, targetX, targetZ, targetRadius);
		}
		const springai::AIFloat3& at = unit->GetPos(frame);
		const bool arrived = WithinWorkReach(at.x, at.z, targetX, targetZ, unit->GetCircuitDef()->GetBuildDistance(),
			targetRadius, BUILD_RANGE_SLACK);
		stuckBuilders.GotStuck(unitId, {at.x, at.z}, {targetX, targetZ}, arrived, frame);
	}

	/* The order of `unit` ended: logged, its place or target free again, the end
	 * told to the scripts (their reaction delays count a finished task) and to the
	 * order book (an order that ended at once was not carried out and is held
	 * back). The unit goes back to its manager's idle units, whose next idle
	 * hook decides again. */
	void EndOrder(CCircuitUnit* unit, End end, int finishedSites = 0)
	{
		const auto found = orders.find(unit->GetId());
		if (found == orders.end()) {
			return;
		}
		WithdrawShot(found->second);
		const OwnOrder order = found->second.order;
		IUnitTask* task = found->second.task;
		const int frame = circuit->GetLastFrame();
		const int lasted = frame - order.givenFrame;
		const bool done = end == End::DONE
			|| ((end == End::TIMED_OUT || end == End::NOT_NEEDED) && order.command == Command::GUARD);
		const bool endedAtOnce = !Gone(end) && end != End::RETREATED && end != End::INTERRUPTED
			&& order.command != Command::FIGHT && order.command != Command::WAIT
			&& EndedAtOnce(order.answer, done, lasted);
		endedTask = task;
		endedUnits = AttentionUsed(order, found->second.batch, end, finishedSites, endedAtOnce);
		std::erase_if(startedBy, [&](const auto& entry) { return entry.second.builderId == order.unitId; });
		orders.erase(found);
		FreeClaims(order.unitId);
		if (order.command != Command::WAIT) {
			OrderEnded(order, end);
			if (end == End::NOTHING_STARTED
				&& (order.command == Command::RECLAIM || order.command == Command::RESURRECT) && order.targetId >= 0) {
				claims.Refused(Pick::TARGET, order.targetId, frame);  // its commands could not be sent
			}
			if (endedAtOnce) {
				Fail(order.unitId, order.answer,
					std::string(AT_ONCE_REASON) + ", " + EndName(end), "decided again");
			}
		}
		// The script counts finished work towards the next reaction delay.
		// A partial batch can have finished sites even though the task failed.
		task->GetManager()->TaskRemoved(task, endedUnits > 0);
		endedTask = nullptr;  // asked for only within TaskRemoved; the address may be reused
		if (!Gone(end) && unit->GetTask() == task) {
			task->RemoveAssignee(unit);  // to its manager's idle units: decided for again
		}
		released.push_back(task);  // not from within its own event
	}

	void OrderEnded(const OwnOrder& order, End end)
	{
		UnitOf(Event(events::Kind::order_ended), order.unitId)
			.Str("answer", order.answer)
			.Str("end", events::Code(EndName(end)))
			.Int("lasted", circuit->GetLastFrame() - order.givenFrame);
	}

	/* Lets a commander on an order of ours fire at an enemy in reach. BARb's
	 * action chooses the target and gives the command, through the governor.
	 * It looks at its first update and every fourth after it: every 4 s here,
	 * BARb's own pace with 30 units or more. */
	void LookForDGunTarget(CCircuitUnit* unit, Given& given)
	{
		CCircuitDef* def = unit->GetCircuitDef();
		if (!FiresDGun(def->IsRoleComm(), unit->HasDGun()) || given.dGunReach == DGunReach::NONE
			|| given.dGunShot.Active()) {
			return;
		}
		const int unitId = unit->GetId();
		const std::vector<QueuedCommand> queued = ReadQueue(unitId);
		const auto firstQueued = FirstOrderQueued(given.order, given.batch, queued, Engine()->Unit_getMax(Id()));
		if (!MayDGun(given.order, firstQueued, HasDGunQueued(queued), GovernorHolds(Id(), unitId))) {
			return;
		}
		if (given.dGun == nullptr) {
			// the range of BARb's builder tasks: it walks up to an enemy it sees
			const float range = given.dGunReach == DGunReach::SIGHT
				? std::max(unit->GetDGunRange(), def->GetLosRadius()) : unit->GetDGunRange();
			given.dGun = std::make_unique<circuit::CDGunAction>(unit, range);
		}
		given.dGun->SetBlocking(false);  // an update that does not look keeps the last answer
		given.dGun->Update(circuit);
		if (given.dGun->IsBlocking()) {
			given.queue.playerMove = false;
			given.dGunShot.Fired(circuit->GetLastFrame(), firstQueued.value_or(0));
		}
	}

	void FollowDGunShot(CCircuitUnit* unit, Given& given, int frame)
	{
		const int unitId = given.order.unitId;
		const std::vector<QueuedCommand> queued = ReadQueue(unitId);
		const DGunShot::Seen seen{
			.frame = frame,
			.held = GovernorHolds(Id(), unitId),
			.queued = HasDGunQueued(queued),
			.reloading = !unit->IsDGunReady(frame, std::numeric_limits<float>::max()),
			.firstQueued = FirstOrderQueued(given.order, given.batch, queued, Engine()->Unit_getMax(Id())),
		};
		switch (given.dGunShot.Follow(seen)) {
			case DGunShot::Step::NOTHING:
				return;
			case DGunShot::Step::WITHDRAW:
				WithdrawShot(given);
				return;
			case DGunShot::Step::GIVE_AGAIN: {
				const DGunReach reach = ReachAfterShot(given.dGunReach, given.dGunShot.WentOff());
				if (reach != given.dGunReach) {
					given.dGunReach = reach;
					given.dGun.reset();
				}
				GiveAgain(unit, given, frame);
				return;
			}
		}
	}

	/* A shot still on its way when its order ends or is placed again must not
	 * clear the queue of what is given next. One the governor has let go
	 * arrives before anything given now, which replaces it. */
	void WithdrawShot(Given& given)
	{
		if (given.dGunShot.OnItsWay()) {
			GovernorWithdrawOrders(Id(), given.order.unitId);
		}
		given.dGunShot = {};
	}

	/* Gives again what a D-gun shot cleared from the queue. The first command
	 * goes without shift: a commander left idle near an enemy attacks it by
	 * itself, and a queued order would wait for that. */
	void GiveAgain(CCircuitUnit* unit, Given& given, int frame)
	{
		if (given.order.command == Command::WAIT || given.queue.interrupted) {
			return;
		}
		if (given.queue.playerMove) {
			if (PriorityOrder(given.order, given.batch) >= 0) {
				Interrupted(given, given.queue.ReplacedByMove(), frame);
			}
			return;
		}
		given.queue = {};
		given.recovery = {};
		const springai::AIFloat3& position = unit->GetPos(frame);
		LeaveOutShot(given.order, given.dGunShot, frame, position.x, position.z);
		CommandsGiven(given.order, given.order.commandId);
		bool anySent = false;
		for (std::size_t at = given.dGunShot.FirstLeft(); at <= given.batch.size(); ++at) {
			OwnOrder& order = at == 0 ? given.order : given.batch[at - 1];
			if (IsLeftToDo(order)) {
				anySent |= Send(unit, order, anySent ? SHIFT_OPTION : 0, false);
			}
		}
		given.order.arrived = !anySent;  // with nothing left, Watch ends the order
		if (anySent) {
			// the shot's end was an idle event; no decision follows it to say the commander works again
			Busy(given.order.unitId, frame);
			UnitOf(Event(events::Kind::given_again, frame), given.order.unitId);
		}
	}

	/* The engine builds on at a structure under construction when it is ordered
	 * again at its place. One destroyed since is not started a second time. */
	bool IsLeftToDo(const OwnOrder& order)
	{
		if (order.finished) {
			return false;
		}
		if (!order.IsBuild()) {
			return IsJobLeft(order.command, ReadJobTarget(order));
		}
		if (order.startedUnit >= 0) {
			return Engine()->Unit_getDef(Id(), order.startedUnit) >= 0
				&& Engine()->Unit_isBeingBuilt(Id(), order.startedUnit);
		}
		return EndForAnAlly(order) != End::DONE;
	}

	JobTarget ReadJobTarget(const OwnOrder& order) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int id = order.targetId;
		JobTarget target;
		if (id < 0) {
			return target;
		}
		if (order.command == Command::RECLAIM || order.command == Command::RESURRECT) {
			target.exists = engine->Feature_getDef(Id(), id) >= 0;  // -1 for one out of sight too
			target.resurrectable = target.exists && circuit->GetCallback()->Feature_IsResurrectable(id);
			return target;
		}
		const float health = engine->Unit_getHealth(Id(), id);
		target.exists = circuit->GetFriendlyUnit(id) != nullptr
			&& IsAliveFriendly(id, circuit->GetLastFrame(), health, dyingUnits);
		target.ofTeam = engine->Unit_getTeam(Id(), id) == circuit->GetTeamId();
		target.beingBuilt = engine->Unit_isBeingBuilt(Id(), id);
		target.damaged = health < engine->Unit_getMaxHealth(Id(), id);
		return target;
	}

	/* Continue following construction after arrival. A MOVE can replace the
	 * rest of a Shift batch long after its first structure finished. */
	void FollowCommands(int frame)
	{
		for (auto& [unitId, given] : orders) {
			if (given.dGunShot.Active()) {
				CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
				if (unit != nullptr && unit->GetTask() == given.task) {
					FollowDGunShot(unit, given, frame);
				}
			}
			if (given.order.command == Command::WAIT || given.queue.interrupted || given.dGunShot.ClearedQueue()) {
				continue;
			}
			const bool builds = PriorityOrder(given.order, given.batch) >= 0;
			if (given.order.arrived && !builds) {
				continue;
			}
			const bool held = GovernorHolds(Id(), unitId);
			if (!given.order.arrived) {
				reason8::FollowCommands(given.order, given.batch, frame, held, QueuedCommands(unitId));
			}
			if (builds) {
				if (given.recovery.tag != 0) {
					CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
					if (unit && unit->GetTask() == given.task && !given.queue.playerMove) {
						given.recovery.TrySend(Id(), unitId);
					} else {
						given.recovery.tag = 0;
					}
				}
				FollowConstruction(given, frame, held);
			}
		}
	}

	void FollowConstruction(Given& given, int frame, bool held)
	{
		ConstructionQueue& queue = given.queue;
		if (held) {
			queue.deferredUntil = frame + LOST_FRAMES;
		}
		if (!given.order.arrived) {
			return;
		}
		const int unitId = given.order.unitId;
		const auto* engine = Engine();
		const int size = engine->Unit_getCurrentCommands(Id(), unitId);
		const int tag = size > 0 ? engine->Unit_CurrentCommand_getTag(Id(), unitId, 0) : -1;
		if (size == queue.size && tag == queue.headTag) {
			return;  // read positions only when the queue changes
		}
		queue.size = size;
		queue.headTag = tag;
		std::vector<SiteCommand> queued;
		for (int index = 0; index < size; ++index) {
			const int command = engine->Unit_CurrentCommand_getId(Id(), unitId, index);
			float position[3];
			if ((command < 0 || command == MOVE_COMMAND_ID)
				&& engine->Unit_CurrentCommand_getParams(Id(), unitId, index, position, 3) == 3) {
				const bool shifted = command == MOVE_COMMAND_ID
					&& (engine->Unit_CurrentCommand_getOptions(Id(), unitId, index) & SHIFT_OPTION) != 0;
				queued.push_back({command, position[0], position[2], shifted});
			}
		}
		if (const char* source = queue.Observe(given.order, given.batch, queued, held)) {
			Interrupted(given, source, frame);
		}
	}

	void Interrupted(const Given& given, const char* source, int frame)
	{
		const int unitId = given.order.unitId;
		Event(events::Kind::notice, frame).Str("code", "construction_interrupted")
			.Str("text", "unit " + std::to_string(unitId) + " move source " + source
				+ " replaced queued sites " + std::to_string(given.queue.remaining));
		FreeClaims(unitId);  // leave the move alone until idle, never replay the batch
	}

	std::vector<QueuedCommand> ReadQueue(int unitId) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int size = engine->Unit_getCurrentCommands(Id(), unitId);
		std::vector<QueuedCommand> queued;
		for (int index = 0; index < size; ++index) {
			QueuedCommand command;
			command.id = engine->Unit_CurrentCommand_getId(Id(), unitId, index);
			command.parameterCount = engine->Unit_CurrentCommand_getParams(Id(), unitId, index,
				command.parameters.data(), static_cast<int>(command.parameters.size()));
			queued.push_back(command);
		}
		return queued;
	}

	/* The ids of the first commands `unitId` has. */
	std::vector<int> QueuedCommands(int unitId) const
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> queued;
		const int commands = std::min(engine->Unit_getCurrentCommands(Id(), unitId), FOLLOWED_COMMANDS);
		for (int index = 0; index < commands; ++index) {
			queued.push_back(engine->Unit_CurrentCommand_getId(Id(), unitId, index));
		}
		return queued;
	}

	/* The engine's command id of a topic of the AI's commands, as the
	 * command-finished event names a command: ANY_BUILD for a build, 0 for a
	 * command no order is given as. */
	static int CommandIdOfTopic(int topic)
	{
		switch (topic) {
			case COMMAND_UNIT_BUILD: return ANY_BUILD;
			case COMMAND_UNIT_REPAIR: return EngineCommandId(Command::REPAIR, 0);
			case COMMAND_UNIT_GUARD: return EngineCommandId(Command::GUARD, 0);
			case COMMAND_UNIT_FIGHT: return EngineCommandId(Command::FIGHT, 0);
			case COMMAND_UNIT_RECLAIM_UNIT: return EngineCommandId(Command::RECLAIM_UNIT, 0);
			case COMMAND_UNIT_RECLAIM_FEATURE:
			case COMMAND_UNIT_RECLAIM_AREA: return EngineCommandId(Command::RECLAIM, 0);
			case COMMAND_UNIT_RESURRECT:
			case COMMAND_UNIT_RESURRECT_AREA: return EngineCommandId(Command::RESURRECT, 0);
			default: return 0;
		}
	}

	/* Once a second: a commander's D-gun, guards and waits that have lasted,
	 * builders stuck, and orders whose builder has nothing to do although no
	 * idle event said so (the engine dropped the command, or the game denied it
	 * and it never showed: IsLost). */
	void Watch(int frame)
	{
		for (IUnitTask* task : released) {
			task->Release();
		}
		released.clear();
		if (frame % FRAMES_PER_SEC != 0) {
			return;
		}
		std::vector<std::pair<CCircuitUnit*, IUnitTask*>> retreating;
		std::vector<std::pair<CCircuitUnit*, End>> ending;
		std::vector<CCircuitUnit*> idle;
		for (auto& [unitId, given] : orders) {
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || unit->GetTask() != given.task) {
				continue;
			}
			if (ShouldRetreat(unit)) {
				retreating.emplace_back(unit, given.task);
				continue;
			}
			if (given.dGunShot.Suspends(given.order)) {
				continue;
			}
			OwnOrder& order = given.order;
			if (given.endAt >= 0) {
				ending.emplace_back(unit, End::NOTHING_STARTED);
				continue;
			}
			if (order.untilFrame >= 0 && frame >= order.untilFrame) {
				ending.emplace_back(unit, End::TIMED_OUT);
				continue;
			}
			if (order.command == Command::WAIT) {
				if (Woken(unit, frame)) {
					ending.emplace_back(unit, End::TIMED_OUT);
				}
				continue;
			}
			if (order.command == Command::GUARD && frame % HELP_CHECK_FRAMES == 0
				&& frame - order.givenFrame >= HELP_CHECK_FRAMES) {
				// the factory builds nothing or the team stalls at two checks in a row: not
				// in the moment between two of its units, nor for one second's income
				given.notNeeded = NeedsHelp(order.targetId, unit->GetCircuitDef(), true) ? 0 : given.notNeeded + 1;
				if (given.notNeeded >= 2) {
					factoryRests[order.targetId] = frame + HELP_REST_FRAMES;  // no guard on it for a while
					ending.emplace_back(unit, End::NOT_NEEDED);
					continue;
				}
			}
			if (given.queue.Pending(frame, GovernorHolds(Id(), unitId))) {
				order.progressFrame = frame;  // it stands still for want of its commands, not stuck
				continue;
			}
			if (IsLost(order, frame) && !circuit->GetCallback()->Unit_HasCommands(unitId)) {
				idle.push_back(unit);
				continue;
			}
			if (given.queue.interrupted || !unit->GetCircuitDef()->IsMobile()) {
				continue;
			}
			const springai::AIFloat3& position = unit->GetPos(frame);
			const float buildDistance = unit->GetCircuitDef()->GetBuildDistance();
			if (Stuck(order, frame, position.x, position.z, AtWork(given, frame, position.x, position.z, buildDistance))) {
				ending.emplace_back(unit, End::STUCK);
			}
		}
		for (const auto& [unit, task] : retreating) {
			TryRetreat(unit, task);
		}
		for (CCircuitUnit* unit : idle) {
			const auto found = orders.find(unit->GetId());
			if (found != orders.end()) {
				OrderOver(unit, found->second.task);
			}
		}
		for (auto& [unit, end] : ending) {
			const auto ended = orders.find(unit->GetId());
			if (ended == orders.end()) {
				continue;
			}
			if (end == End::STUCK) {
				RememberStuck(unit, ended->second, frame);
			}
			const bool waits = ended->second.order.command == Command::WAIT;
			const int finished = end == End::STUCK ? Progress(ended->second).finished : 0;
			if (!waits && (end == End::STUCK || end == End::TIMED_OUT || end == End::NOT_NEEDED)) {
				WithdrawShot(ended->second);  // before the stop: what is held after it is the stop
				unit->GetUnit()->Stop(0, INT_MAX);  // a wait has no command to stop
			}
			EndOrder(unit, end, finished);
		}
		for (auto& [unitId, given] : orders) {
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit != nullptr && unit->GetTask() == given.task) {
				LookForDGunTarget(unit, given);
			}
		}
	}
	/* The choice from the last decision's answers, without what the builder can
	 * never carry out and what it could not carry out lately; logged, with `again`
	 * before the outcome when it is drawn again. `position` > 1 is a later order
	 * of a batch, logged as such: it is part of the decision, not one of its
	 * own, and enters the order book with the batch's first. Returns the order
	 * chosen, "" for none. */
	std::string Choose(CCircuitDef* def, const std::string& again, int position = 1)
	{
		const IdleBuilder& builder = last.builder;
		const Answers& answers = last.answers;
		// Never sample reclaim_unit from a tail roll, redraw, batch, or holdback:
		// a builder reclaims an own structure only when reclaim_unit is already
		// the policy's top choice before other answers fail.
		const bool allowReclaimUnit = again.empty() && position == 1
			&& IsTopChoiceBeforeHoldback(
				answers, [&](const std::string& answer) { return CanGive(def, builder.kind, answer); },
				RECLAIM_UNIT_ANSWER, CHOICE_THRESHOLD);
		const Choice choice = reason8::Choose(answers, [&](const std::string& answer) {
				if (answer == RECLAIM_UNIT_ANSWER && !allowReclaimUnit) {
					return false;
				}
				return CanGive(def, builder.kind, answer) && !book.HeldBack(builder.unitId, answer, builder.frame);
			},
			std::uniform_real_distribution<float>(0.f, 1.f)(random), CHOICE_THRESHOLD);
		if (position > 1) {
			events::Event event(Id(), circuit->GetTeamId(), builder.frame, events::Kind::batch_choice);
			Unit(event, builder).Int("position", position).Str("outcome", events::Code(OutcomeName(choice.outcome)));
			if (choice.outcome == Outcome::CHOSEN) {
				event.Str("answer", choice.chosen.name).Num("p", choice.chosen.probability);
			}
			return choice.outcome == Outcome::CHOSEN ? choice.chosen.name : "";
		}
		const std::vector<std::string> heldBack = book.HeldBackAnswers(builder.unitId, builder.frame);
		lastOutcome = choice.outcome;
		if (again.empty()) {
			++outcomes[static_cast<int>(choice.outcome)];  // for the summary at the end
		}
		{
			events::Event event(Id(), circuit->GetTeamId(), builder.frame, events::Kind::decision);
			Unit(event, builder)
				.Num("x", builder.x)
				.Num("z", builder.z)
				.Bool("again", !again.empty())
				.Str("outcome", events::Code(OutcomeName(choice.outcome)));
			if (choice.outcome == Outcome::CHOSEN || choice.outcome == Outcome::BELOW_THRESHOLD) {
				event.Str("answer", choice.chosen.name).Num("p", choice.chosen.probability);
			}
			event.Int("candidates", choice.candidates)
				.Int("possible", choice.possible.size())
				.Int("answers", answers.size())
				.Array("top");
			for (std::size_t index = 0; index < choice.possible.size() && index < LOGGED_ANSWERS; ++index) {
				event.Array(nullptr).Item(choice.possible[index].name).Item(choice.possible[index].probability).End();
			}
			event.End().Items("held_back", heldBack);
		}
		if (choice.outcome != Outcome::CHOSEN) {
			return "";
		}
		if (choice.chosen.name != STAY_IDLE_ANSWER) {
			book.Chosen(builder.unitId, choice.chosen.name, builder.frame);  // in the history once carried out
			Busy(builder.unitId, builder.frame);
		}
		return choice.chosen.name;
	}

	int Id() const { return circuit->GetSkirmishAIId(); }

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 next order: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	/* A line of the events at this frame, or at `frame`. */
	events::Event Event(events::Kind kind, int frame = -1) const
	{
		return events::Event(Id(), circuit->GetTeamId(), frame < 0 ? circuit->GetLastFrame() : frame, kind);
	}

	/* The builder's fields of an event: its id, unit type and kind. */
	static events::Event& Unit(events::Event& event, const IdleBuilder& builder)
	{
		return event.Int("unit", builder.unitId).Str("unit_def", builder.unit).Str("builder_kind", builder.kind);
	}
	static events::Event& Unit(events::Event&& event, const IdleBuilder& builder) { return Unit(event, builder); }

	/* The same for a unit of the team by its id; only the id once it is gone. */
	events::Event& UnitOf(events::Event& event, int unitId) const
	{
		if (!event.On()) {
			return event;  // no file: nothing to look up
		}
		event.Int("unit", unitId);
		CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
		if (unit != nullptr) {
			event.Str("unit_def", unit->GetCircuitDef()->GetDef()->GetName()).Str("builder_kind", Kind(unit->GetCircuitDef()));
		}
		return event;
	}
	events::Event& UnitOf(events::Event&& event, int unitId) const { return UnitOf(event, unitId); }

	/* The AI's own folder, where `reason8 bot build` puts the model. */
	std::string Folder() const
	{
		const char* folderValue = Engine()->SkirmishAI_Info_getValueByKey(Id(), SKIRMISH_AI_PROPERTY_DATA_DIR);
		return folderValue == nullptr ? "." : folderValue;
	}

	bool HasFile(const char* name) const
	{
		return std::ifstream(Folder() + "/" + name).is_open();
	}

	/* Reads the policy; false, with `why`, when it cannot be read. */
	bool LoadModel(std::string& why)
	{
		const char* logged = Engine()->SkirmishAI_OptionValues_getValueByKey(Id(), LOG_INPUTS_OPTION);
		logInputs = logged != nullptr && std::string(logged) == "on";
		Event(events::Kind::notice)
			.Str("code", logInputs ? "inputs_on" : "inputs_off")
			.Str("text", logInputs ? "the AI option log_inputs" : "the AI option log_inputs is off");
		const std::string folder = Folder();
		LoadFactoryCounts(folder);
		const std::string policyPath = folder + "/" + POLICY_FILE;
		std::string error;
		bool loaded = false;
		const auto start = std::chrono::steady_clock::now();
		std::shared_ptr<const PolicyNetwork> found = PolicyNetwork::Shared(policyPath, error, loaded);
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		if (!found) {
			why = std::string("cannot read ") + POLICY_FILE + ": " + error;
			Event(events::Kind::notice).Str("code", "policy_unreadable").Str("text", why);
			return false;
		}
		UsePolicy(found);
		const auto& spots = circuit->GetMetalManager()->GetSpots();
		Log("model " + found->Name() + " (the neural policy) from " + POLICY_FILE + ": "
			+ std::to_string(found->Weights()) + " weights, " + std::to_string(found->Answers().size()) + " answers, "
			+ std::to_string(found->NumericNames().size() + found->Categorical().size()) + " inputs and the entities, "
			+ (loaded ? "read in " + Number(seconds) + " s, " + Number(found->Bytes() / 1e6) + " MB"
			          : "shared with an AI of this process")
			+ "; " + SkillText() + "; " + std::to_string(spots.size()) + " metal spots"
			+ (spots.empty() ? "" : ", the first worth " + Number(ReadSpots().front().metal))
			+ "; batches of at most " + std::to_string(batchCap));
		events::Event event = Event(events::Kind::model);
		ModelFields(event, "policy", found->Name(), POLICY_FILE, policyPath, loaded, seconds, found->Bytes());
		event.Int("state_format", found->StateFormat()).Bool("map_awareness", hasMapAwareness);
		event.Bool("strike_air", hasStrikeAir).Bool("factory_repeat", hasFactoryRepeat);
		event.Items("queue_answers", found->QueueAnswers());
		event.Int("weights", found->Weights())
			.Int("answers", found->Answers().size())
			.Int("inputs", found->NumericNames().size() + found->Categorical().size());
		SkillFields(event).Int("batch_cap", batchCap).Int("metal_spots", spots.size());
		if (!spots.empty()) {
			event.Num("first_spot_metal", ReadSpots().front().metal);
		}
		return true;
	}

	void LoadFactoryCounts(const std::string& folder)
	{
		std::ifstream file(folder + "/" + FACTORY_COUNTS_FILE);
		if (!file.is_open()) {
			Log(std::string("no ") + FACTORY_COUNTS_FILE + ": a factory order makes one unit");
			Event(events::Kind::notice).Str("code", "no_factory_counts").Str("text", std::string("no ") + FACTORY_COUNTS_FILE);
			return;
		}
		const int units = factoryCounts.Load(file);
		Log(std::string("factory orders make as many units as players' orders of the unit type, from ")
			+ FACTORY_COUNTS_FILE + ": " + std::to_string(units) + " unit types");
		Event(events::Kind::factory_counts).Str("file", FACTORY_COUNTS_FILE).Int("unit_types", units);
	}

	void UsePolicy(const std::shared_ptr<const PolicyNetwork>& loaded)
	{
		policyNetwork = loaded;
		const char* cap = Engine()->SkirmishAI_OptionValues_getValueByKey(Id(), "batch_cap");
		if (cap != nullptr && *cap != '\0') {
			batchCap = std::clamp(std::atoi(cap), 1, policy::SEQUENCE);
		}
		const std::string prefix = "own_done_";
		for (const std::string& name : loaded->NumericNames()) {
			if (name.starts_with(prefix)) {
				types.insert(name.substr(prefix.size()));
			}
			hasSkill = hasSkill || name == "skill";
			hasMapAwareness = hasMapAwareness || name == "ally_air";
			hasStrikeAir = hasStrikeAir || name == STRIKE_AIR_DISTANCE;
			hasFactoryRepeat = hasFactoryRepeat || name == "factory_repeat";
			inputNames.emplace_back(name, false);
		}
		for (const auto& [name, values] : loaded->Categorical()) {
			inputNames.emplace_back(name, true);
		}
		extractorNames.insert(loaded->Extractors().begin(), loaded->Extractors().end());
		const std::vector<std::string>& tasks = loaded->WorkTasks();
		std::unordered_map<std::string, int> taskByName;
		for (std::size_t index = 0; index < tasks.size(); ++index) {
			taskByName[tasks[index]] = static_cast<int>(index);
		}
		auto findTask = [&](const char* name) {
			const auto found = taskByName.find(name);
			return found == taskByName.end() ? -1 : found->second;
		};
		taskIds.none = findTask("none");
		taskIds.build = findTask("build");
		taskIds.repair = findTask("repair");
		taskIds.reclaim = findTask("reclaim");
		taskIds.resurrect = findTask("resurrect");
		taskIds.capture = findTask("capture");
		taskIds.restore = findTask("restore");
		looksAtFactories = loaded->AnswersChange();
		SetSkill(loaded->SkillQuantiles());
		auto learned = std::make_unique<PolicyModel>(loaded,
			[this](const IdleBuilder& builder, Inputs& vector, PolicyInputs& inputs, EntitySlots& slots) {
				GatherPolicy(builder, vector, inputs, slots);
			});
		policyModel = learned.get();
		model = std::move(learned);
	}

	/* The skill the model is told: the AI option skill, else the
	 * DEFAULT_SKILL_QUANTILE of training. */
	void SetSkill(const std::map<std::string, double>& quantiles)
	{
		const char* option = Engine()->SkirmishAI_OptionValues_getValueByKey(Id(), "skill");
		char* end = nullptr;
		const double chosen = option == nullptr ? 0.0 : std::strtod(option, &end);
		if (option != nullptr && *option != '\0' && end != nullptr && *end == '\0' && std::isfinite(chosen)) {
			skill = chosen;
			skillSource = "the AI option skill";
		} else {
			const auto quantile = quantiles.find(DEFAULT_SKILL_QUANTILE);
			if (quantile != quantiles.end()) {
				skill = quantile->second;
				skillSource = std::string("the ") + DEFAULT_SKILL_QUANTILE + " quantile of training";
			}
		}
	}

	/* The "model" event of a model file read (or shared with an AI of this
	 * process that read it): its role, name, file, SHA-256 and size. */
	void ModelFields(events::Event& event, const char* role, const std::string& name, const char* file,
		const std::string& path, bool loaded, double seconds, double bytes) const
	{
		event.Str("role", role).Str("name", name).Str("file", file);
		if (event.On()) {
			const FileHash hash = HashOf(path);
			event.Str("sha256", hash.sha256).Int("bytes", hash.bytes);
		}
		if (loaded) {
			event.Num("read_seconds", seconds);
		} else {
			event.Null("read_seconds");
		}
		event.Num("megabytes", bytes / 1e6);
	}

	events::Event& SkillFields(events::Event& event) const
	{
		if (!hasSkill || std::isnan(skill)) {
			return event.Null("skill").Str("skill_source", hasSkill ? "missing" : "not an input");
		}
		return event.Num("skill", skill).Str("skill_source", skillSource);
	}

	std::string SkillText() const
	{
		if (!hasSkill) {
			return "skill is no input of this model";
		}
		if (std::isnan(skill)) {
			return "skill missing";
		}
		return "skill " + Number(skill) + " (" + skillSource + ")";
	}

	void Fail(int unitId, const std::string& order, const std::string& reason, const std::string& then,
		int holdFrames = COOL_DOWN_FRAMES)
	{
		const int frame = circuit->GetLastFrame();
		if (book.Failed(unitId, order, frame, holdFrames)) {
			const auto unit = idle.find(unitId);
			if (unit != idle.end() && unit->second.busyFrom == frame) {
				unit->second.busyFrom = -1;  // never given: it stayed idle
			}
		}
		const char* code = reason == SEARCH_REFUSED_REASON ? "search_refused"
			: reason.starts_with(AT_ONCE_REASON)           ? "ended_at_once"
			                                               : "refused";
		UnitOf(Event(events::Kind::not_carried_out), unitId)
			.Str("answer", order)
			.Str("reason", reason)
			.Str("code", code)
			.Str("then", events::Code(then));
	}

	/* A queued order of the unit's batch that was not sent: the history does
	 * not get it when the batch's first order is carried out. */
	void ForgetQueued(int unitId, const std::string& answer)
	{
		queuedAnswers.Forget(unitId, answer);
	}

	/* The model's order was carried out: an order of the history from now on. */
	void CarriedOut(const OrderBook::Order& order, int frame)
	{
		history.Record(order.unitId, order.answer, frame);
		++ordersCarried;
		UnitOf(Event(events::Kind::carried_out), order.unitId)
			.Str("answer", order.answer)
			.Int("chosen_frame", order.frame)
			.Bool("queued", false);
		for (const std::string& answer : queuedAnswers.Take(order.unitId, order.frame)) {  // a drag counts each order
			history.Record(order.unitId, answer, frame);
			UnitOf(Event(events::Kind::carried_out), order.unitId)
				.Str("answer", answer)
				.Int("chosen_frame", order.frame)
				.Bool("queued", true);
		}
	}

	/* The unit got an order at `frame`: no longer idle for the inputs. */
	void Busy(int unitId, int frame)
	{
		const auto unit = idle.find(unitId);
		if (unit != idle.end()) {
			unit->second.Ordered(frame);
		}
	}

	/* Whether `task`, which BARb gives a unit, leaves it on the task it is on: BARb
	 * reevaluating that task gives the same task or one of the same kind, and the
	 * unit keeps its own (IBuilderTask::Reevaluate). Not a new order. */
	static bool KeepsTask(CCircuitUnit* unit, IUnitTask* task)
	{
		IUnitTask* current = unit->GetTask();
		if (current == task) {
			return true;
		}
		auto* currentBuild = dynamic_cast<IBuilderTask*>(current);
		auto* newBuild = dynamic_cast<IBuilderTask*>(task);
		return currentBuild != nullptr && newBuild != nullptr && current->GetType() == IUnitTask::Type::BUILDER
			&& currentBuild->GetBuildType() == newBuild->GetBuildType();
	}

	/* Whether a unit was idle at the end of the frame before `frame`, as the table
	 * reads the state: it went idle before then and got no order before then. */
	bool IdleBefore(int unitId, int frame) const
	{
		const auto unit = idle.find(unitId);
		return unit != idle.end() && unit->second.CountsAt(frame);
	}

	/* The answer an order of BARb's gives, as the decision table names it: the unit it
	 * builds, or the job it does; "" for none (waiting, fighting, patrolling). */
	static std::string AnswerOf(IUnitTask* task)
	{
		auto* builderTask = dynamic_cast<IBuilderTask*>(task);
		if (builderTask == nullptr) {
			return "";
		}
		switch (builderTask->GetBuildType()) {
			case IBuilderTask::BuildType::REPAIR: return "repair";
			case IBuilderTask::BuildType::RECLAIM: return "reclaim";
			case IBuilderTask::BuildType::RESURRECT: return "resurrect";
			case IBuilderTask::BuildType::GUARD: return "assist";
			case IBuilderTask::BuildType::PATROL:
			case IBuilderTask::BuildType::COMBAT:
			case IBuilderTask::BuildType::WAIT:
			case IBuilderTask::BuildType::TERRAFORM: return "";
			default: break;
		}
		CCircuitDef* built = builderTask->GetBuildDef();
		return built == nullptr ? "" : built->GetDef()->GetName();
	}

	int MetalResourceId() const
	{
		if (metalResourceId < 0) {
			const SSkirmishAICallback* engine = Engine();
			if (engine != nullptr) {
				metalResourceId = engine->getResourceByName(Id(), "Metal");
			}
		}
		return metalResourceId;
	}

	int EnergyResourceId() const
	{
		if (energyResourceId < 0) {
			const SSkirmishAICallback* engine = Engine();
			if (engine != nullptr) {
				energyResourceId = engine->getResourceByName(Id(), "Energy");
			}
		}
		return energyResourceId;
	}

	std::span<int> UnitIdsBuffer() const { return RoomForAllUnits(Engine(), Id(), unitIdsBuffer); }

	int* FeatureIdsBuffer() const
	{
		if (featureIdsBuffer.size() < static_cast<std::size_t>(MAX_FEATURES_SEEN)) {
			featureIdsBuffer.resize(MAX_FEATURES_SEEN);
		}
		return featureIdsBuffer.data();
	}

	void InvalidateEntityCaches()
	{
		friendlyCache.frame = NO_CACHED_FRAME;
		enemyCache.frame = NO_CACHED_FRAME;
		cachedFeaturesFrame = NO_CACHED_FRAME;
		cachedFriendlyExtractorsFrame = NO_CACHED_FRAME;
	}

	Economy ReadEconomy(int frame)
	{
		Economy economy;
		economy.frame = frame;
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return Economy();
		}
		const int resources[2] = {MetalResourceId(), EnergyResourceId()};
		for (int resource = 0; resource < 2; ++resource) {
			const int id = resources[resource];
			if (id < 0) {
				return Economy();
			}
			const double read[4] = {engine->Economy_getCurrent(Id(), id), engine->Economy_getStorage(Id(), id),
				engine->Economy_getIncome(Id(), id), engine->Economy_getUsage(Id(), id)};
			for (int value = 0; value < 4; ++value) {
				const int index = resource * 4 + value;
				economy.values[index] = ExportRounded(read[value], Economy::Decimals()[index]);
			}
		}
		return economy;
	}

	const UnitFacts& FactsOf(int defId)
	{
		auto found = unitFacts.find(defId);
		if (found != unitFacts.end()) {
			return found->second;
		}
		UnitFacts facts;
		const SSkirmishAICallback* engine = Engine();
		const char* name = engine->UnitDef_getName(Id(), defId);
		facts.name = name == nullptr ? "" : name;
		facts.moves = engine->UnitDef_getSpeed(Id(), defId) > 0.f;
		facts.canFly = engine->UnitDef_isAbleToFly(Id(), defId);
		facts.isArmed = engine->UnitDef_getWeaponMounts(Id(), defId) > 0;
		if (hasStrikeAir && facts.canFly) {
			facts.isStrikeAir = IsStrikeAir(facts.canFly, CustomParameters(engine, Id(), defId)["unitgroup"], facts.name);
		}
		facts.buildPower = engine->UnitDef_getBuildSpeed(Id(), defId);
		CCircuitDef* def = circuit->GetCircuitDef(defId);
		facts.kind = def == nullptr ? OTHER_BUILDER : Kind(def);
		facts.metalCost = def == nullptr ? 0.f : def->GetCostM();
		if (policyNetwork) {
			facts.policyType = policyNetwork->TypeIndex(facts.name);
			facts.isExtractor = extractorNames.contains(facts.name);
		}
		return unitFacts.emplace(defId, facts).first->second;
	}

	/* BAR marks units neutral during early construction, aircraft on the pad
	 * and aircraft crashing. Recoil excludes them from both the friendly and
	 * enemy lists. Replay map counts follow ownership until destruction.
	 * ReadFriendly has the side's frames already: the rest of the separate
	 * sensor list is included only here, never as order targets. */
	void AppendNeutralMapUnits(std::vector<GlobalAwarenessUnit>& units, int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		const std::span<int> ids = UnitIdsBuffer();
		const int count = engine->getNeutralUnits(Id(), ids.data(), std::ssize(ids));
		const int team = circuit->GetTeamId();
		const int allyTeam = engine->Game_getMyAllyTeam(Id());
		const int gaia = engine->Game_getTeams(Id()) - 1;  // BAR appends Gaia after the playing teams
		for (int index = 0; index < count; ++index) {
			const int id = ids[index];
			if (IsFriendlyFrame(engine, Id(), id, allyTeam)) {
				continue;
			}
			const NeutralContact contact = NeutralMapContact(engine->Unit_getTeam(Id(), id), team, gaia,
				dyingUnits.IsDying(id, stateFrame));
			if (contact == NeutralContact::SKIP) {
				continue;
			}
			if (contact == NeutralContact::RADAR) {
				units.push_back({true, false});
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), id);
			if (defId < 0) {
				continue;
			}
			const UnitFacts& facts = FactsOf(defId);
			const bool enemy = engine->Unit_getAllyTeam(Id(), id) != allyTeam;
			units.push_back({enemy, true, facts.moves, facts.canFly, facts.isArmed, static_cast<double>(facts.metalCost)});
		}
	}

	/* The ids of enemy bombers and gunships in sight that the engine lists as
	 * neutral only: under construction, on the pad or crashing. */
	std::vector<int> NeutralStrikeAir(int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		std::vector<int> ids(UnitIdsBuffer().size());
		ids.resize(std::max(engine->getNeutralUnits(Id(), ids.data(), static_cast<int>(ids.size())), 0));
		const int team = circuit->GetTeamId();
		const int allyTeam = engine->Game_getMyAllyTeam(Id());
		const int gaia = engine->Game_getTeams(Id()) - 1;  // BAR appends Gaia after the playing teams
		std::erase_if(ids, [&](int id) {
			const bool visible = NeutralMapContact(engine->Unit_getTeam(Id(), id), team, gaia,
				dyingUnits.IsDying(id, stateFrame)) == NeutralContact::VISIBLE;
			const int defId = visible ? engine->Unit_getDef(Id(), id) : -1;
			return defId < 0 || engine->Unit_getAllyTeam(Id(), id) == allyTeam || !FactsOf(defId).isStrikeAir;
		});
		return ids;
	}

	void AppendNeutralStrikeAir(std::vector<LiveUnit>& units, int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		for (int id : NeutralStrikeAir(stateFrame)) {
			LiveUnit unit;
			unit.id = id;
			unit.defId = engine->Unit_getDef(Id(), id);
			unit.side = policy::ENEMY;
			unit.inSight = true;
			unit.moves = true;
			unit.finished = !engine->Unit_isBeingBuilt(Id(), id);
			float position[3];
			engine->Unit_getPos(Id(), id, position);
			unit.x = position[0];
			unit.z = position[2];
			PlaceAsSeen(unit, stateFrame, seen.Find(id), PolicyEachSecond());
			units.push_back(unit);
		}
	}

	/* Every input of the model for the builder the order is for, as the decision
	 * table defines it (docs/reference/context-dataset.md, "The inputs"). */
	Inputs GatherInputs(const IdleBuilder& builder)
	{
		const SSkirmishAICallback* engine = Engine();
		Inputs inputs;
		const std::span<int> units = UnitIdsBuffer();
		const int count = engine->getTeamUnits(Id(), units.data(), std::ssize(units));

		// the order history
		if (faction.empty()) {
			for (int index = 0; index < count && faction.empty(); ++index) {
				const int defId = engine->Unit_getDef(Id(), units[index]);
				if (defId >= 0 && FactsOf(defId).kind == COMMANDER) {
					faction = FactionOf(FactsOf(defId).name);
				}
			}
		}
		if (!faction.empty()) {
			inputs.Set("faction", faction);
		}
		const char* mapName = engine->Map_getName(Id());
		if (mapName != nullptr) {
			inputs.Set("map", mapName);
		}
		if (!startPosition.empty()) {
			inputs.Set("position", startPosition);
		}
		if (!startRole.empty()) {
			inputs.Set("role", startRole);
		}
		history.Fill(inputs, builder.unitId, types);

		// the builder
		const int builderDef = engine->Unit_getDef(Id(), builder.unitId);
		inputs.Set("builder_kind", builder.kind);
		inputs.Set("builder_role", UnitType(builder.unit));
		if (builderDef >= 0) {
			inputs.Set("builder_moves", FactsOf(builderDef).moves ? 1 : 0);
			inputs.Set("builder_build_power", FactsOf(builderDef).buildPower);
		}

		// time, and the economy of the last whole second before the order
		inputs.Set("time_s", builder.frame / 30.0);
		if (lastSecond.frame >= 0) {
			for (int index = 0; index < Economy::SIZE; ++index) {
				inputs.Set(Economy::Names()[index], lastSecond.values[index]);
			}
		}

		// own units, and build power: all finished builders' and the idle ones'
		std::map<std::string, int> done, building;
		for (const std::string& type : types) {
			done[type] = 0;
			building[type] = 0;
		}
		std::map<std::string, double> teamPower, idlePower;
		for (const char* kind : {COMMANDER, FACTORY, CONSTRUCTION, TOWER, OTHER_BUILDER}) {
			teamPower[kind] = 0.0;
			idlePower[kind] = 0.0;
		}
		double teamTotal = 0.0, idleTotal = 0.0;
		std::vector<UnfinishedStructure> unfinishedStructures;
		int busyFactories = 0;
		int idleFactories = 0;
		for (int index = 0; index < count; ++index) {
			const int unitId = units[index];
			if (!IsAliveFriendly(unitId, builder.frame, engine->Unit_getHealth(Id(), unitId), dyingUnits)) {
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), unitId);
			if (defId < 0) {
				continue;
			}
			const UnitFacts& facts = FactsOf(defId);
			const std::string type = TypeOf(facts.name, types);
			if (engine->Unit_isBeingBuilt(Id(), unitId)) {
				++building[type];
				if (!facts.moves) {
					const SeenPlaces::Seen* record = seen.Find(unitId);
					const int buildPercent = record != nullptr && record->healthFrame >= 0 ? record->build : 0;
					unfinishedStructures.push_back({static_cast<double>(facts.metalCost), buildPercent});
				}
				continue;
			}
			++done[type];
			if (facts.kind == FACTORY && unitId != builder.unitId) {
				if (engine->Unit_getCurrentCommands(Id(), unitId) > 0) {
					++busyFactories;
				} else {
					++idleFactories;
				}
			}
			if (facts.buildPower > 0.f) {
				teamPower[facts.kind] += facts.buildPower;
				teamTotal += facts.buildPower;
				if (IdleBefore(unitId, builder.frame)) {
					idlePower[facts.kind] += facts.buildPower;
					idleTotal += facts.buildPower;
				}
			}
		}
		for (const std::string& type : types) {
			inputs.Set("own_done_" + type, done[type]);
			inputs.Set("own_building_" + type, building[type]);
		}
		inputs.Set("team_build_power", teamTotal);
		inputs.Set("idle_build_power", idleTotal);
		for (const auto& [kind, power] : teamPower) {
			inputs.Set("team_build_power_" + kind, power);
			inputs.Set("idle_build_power_" + kind, idlePower[kind]);
		}
		const double metalIncome = lastSecond.frame >= 0 ? lastSecond.values[2] : 0.0;
		const UnfinishedBuildScalars unfinished = ComputeUnfinishedScalars(unfinishedStructures, metalIncome);
		inputs.Set("unfinished_metal_remaining", unfinished.metalRemaining);
		inputs.Set("unfinished_heavy_count", unfinished.heavyCount);
		inputs.Set("unfinished_metal_seconds", unfinished.metalSeconds);
		inputs.Set("busy_factories", busyFactories);
		inputs.Set("idle_factories", idleFactories);

		const int stateFrame = builder.frame - 1;
		std::vector<LiveUnit> liveUnits;
		std::vector<Extractor> liveExtractors;
		ReadFriendly(liveUnits, liveExtractors, stateFrame, PolicyEachSecond());
		ReadEnemies(liveUnits, liveExtractors, stateFrame, PolicyEachSecond(), true);
		std::vector<GlobalAwarenessUnit> awarenessUnits;
		awarenessUnits.reserve(liveUnits.size());
		for (const LiveUnit& unit : liveUnits) {
			if (unit.side == policy::OWN) {
				continue;
			}
			if (unit.side == policy::ENEMY) {
				if (unit.inSight && unit.defId >= 0) {
					const UnitFacts& facts = FactsOf(unit.defId);
					awarenessUnits.push_back({true, true, facts.moves, facts.canFly, facts.isArmed,
						static_cast<double>(facts.metalCost)});
				} else {
					awarenessUnits.push_back({true, false, false, false, false, 0.0});
				}
			} else if (unit.side == policy::ALLY && unit.defId >= 0) {
				const UnitFacts& facts = FactsOf(unit.defId);
				awarenessUnits.push_back({false, true, facts.moves, facts.canFly, facts.isArmed,
					static_cast<double>(facts.metalCost)});
			}
		}
		if (hasMapAwareness) {
			AppendNeutralMapUnits(awarenessUnits, stateFrame);
		}
		ComputeGlobalAwarenessScalars(awarenessUnits).Fill(inputs);
		if (hasStrikeAir) {
			StrikeAirScalars strikeAir;
			AppendNeutralStrikeAir(liveUnits, stateFrame);
			for (LiveUnit& unit : liveUnits) {
				if (unit.side == policy::ENEMY && unit.inSight && unit.defId >= 0 && FactsOf(unit.defId).isStrikeAir) {
					strikeAirEntries.Place(unit, seen.Find(unit.id));
					strikeAir.See(static_cast<double>(unit.x) - builder.x, static_cast<double>(unit.z) - builder.z);
				}
			}
			strikeAir.Fill(inputs);
		}
		if (hasFactoryRepeat) {
			inputs.Set("factory_repeat", builder.kind == FACTORY && IsOnRepeat(builder.unitId) ? 1 : 0);
		}

		if (hasSkill && !std::isnan(skill)) {
			inputs.Set("skill", skill);
		}
		if (builder.frame - 1 != lastVectorFrame) {
			previousVector = lastVector;  // the team vector the army model reads
			previousVectorFrame = lastVectorFrame;
		}
		lastVector = inputs;
		lastVectorFrame = builder.frame - 1;
		return inputs;
	}

	/* The policy's inputs for the builder the order is for: the vector of the
	 * decision table's inputs (GatherInputs), and the units, features and metal spots the
	 * team has, as the samples encode them (LiveEntities.h). The state is the
	 * frame before the decision's, as the table reads it. */
	void GatherPolicy(const IdleBuilder& builder, Inputs& vector, PolicyInputs& inputs, EntitySlots& slots)
	{
		vector = GatherInputs(builder);
		std::vector<double> numbers;
		for (const std::string& name : policyNetwork->NumericNames()) {
			const double* number = vector.Number(name);
			numbers.push_back(number == nullptr ? std::numeric_limits<double>::quiet_NaN() : *number);
		}
		inputs.SetNumbers(numbers);
		const auto& categorical = policyNetwork->Categorical();
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			const std::string* name = vector.Name(categorical[column].first);
			// a missing category has the code of one not among them, as the samples encode it
			inputs.categorical.push_back(name == nullptr ? static_cast<int>(categorical[column].second.size())
			                                             : policyNetwork->CategoryCode(column, *name));
		}
		const int stateFrame = builder.frame - 1;
		std::vector<LiveUnit> units;
		std::vector<Extractor> extractors;
		ReadFriendly(units, extractors, stateFrame, PolicyEachSecond());
		ReadEnemies(units, extractors, stateFrame, PolicyEachSecond(), true);
		std::vector<LiveSpot> spots = ReadSpots();
		MarkSpots(spots, extractors);
		FillEntities(inputs, slots, builder.x, builder.z, units, ReadFeatures(), spots);
	}

	/* Whether the policy was trained on the entities of state format 8, and
	 * whether any model the AI plays was: the position lines are kept then. */
	bool PolicyEachSecond() const { return policyNetwork && policyNetwork->EachSecond(); }
	bool EachSecond() const { return PolicyEachSecond() || armyEachSecond; }

	/* A unit's health as the export writes it, floor(100 * health / max), from
	 * what the engine says now. */
	int HealthPercent(int unitId, float health) const
	{
		const float maxHealth = Engine()->Unit_getMaxHealth(Id(), unitId);
		return maxHealth > 0.f ? std::max(static_cast<int>(std::floor(100.f * health / maxHealth)), 0) : 0;
	}

	/* The team's and its allies' units, and their extractors; `eachSecond` for
	 * a model of state format 8 (PlaceAsSeen). Cached per frame; on a same-frame
	 * hit, builders' current tasks are refreshed so orders issued earlier in the
	 * frame are reflected identically to a full scan. */
	void ReadFriendly(std::vector<LiveUnit>& units, std::vector<Extractor>& extractors, int stateFrame, bool eachSecond)
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || !circuit->IsInitialized()) {
			return;
		}
		const int currentFrame = engine->Game_getCurrentFrame(Id());
		if (friendlyCache.frame == currentFrame && friendlyCache.stateFrame == stateFrame
			&& friendlyCache.eachSecond == eachSecond) {
			for (const auto& [unitIndex, defId] : friendlyCache.builderIndices) {
				LiveUnit& cached = friendlyCache.units[unitIndex];
				cached.task = TaskOf(cached.id, FactsOf(defId));
			}
			units.insert(units.end(), friendlyCache.units.begin(), friendlyCache.units.end());
			extractors.insert(extractors.end(), friendlyCache.extractors.begin(), friendlyCache.extractors.end());
			return;
		}
		friendlyCache.units.clear();
		friendlyCache.extractors.clear();
		friendlyCache.builderIndices.clear();
		const std::span<int> ids = UnitIdsBuffer();
		const int count = FriendlyUnitsAndFrames(engine, Id(), ids);
		const int team = circuit->GetTeamId();
		const std::size_t enemyExtractorsBefore = enemyExtractors.Size();
		for (int index = 0; index < count; ++index) {
			const int id = ids[index];
			if (!IsAliveFriendly(id, stateFrame, engine->Unit_getHealth(Id(), id), dyingUnits)) {
				continue;
			}
			enemyExtractors.Forget(id);  // captured or reused id is now friendly
			const int defId = engine->Unit_getDef(Id(), id);
			if (defId < 0) {
				continue;
			}
			const UnitFacts& facts = FactsOf(defId);
			LiveUnit unit;
			unit.id = id;
			unit.defId = defId;
			unit.type = facts.policyType;
			unit.side = engine->Unit_getTeam(Id(), id) == team ? policy::OWN : policy::ALLY;
			float position[3];
			engine->Unit_getPos(Id(), id, position);
			unit.x = position[0];
			unit.z = position[2];
			unit.finished = !engine->Unit_isBeingBuilt(Id(), id);
			unit.moves = facts.moves;
			unit.inSight = true;
			unit.task = TaskOf(id, facts);
			if (facts.isExtractor) {
				friendlyCache.extractors.push_back(
					{unit.x, unit.z, unit.side == policy::OWN ? policy::SPOT_OWN : policy::SPOT_ALLY});
			}
			// a finished structure with no health line yet was finished since the
			// last: at full health, as the table has it until its first line
			PlaceAsSeen(unit, stateFrame, seen.Find(id), eachSecond, 100);
			if (facts.buildPower > 0.f) {
				friendlyCache.builderIndices.emplace_back(friendlyCache.units.size(), defId);
			}
			friendlyCache.units.push_back(unit);
		}
		if (enemyExtractors.Size() != enemyExtractorsBefore) {
			enemyCache.frame = NO_CACHED_FRAME;
		}
		friendlyCache.frame = currentFrame;
		friendlyCache.stateFrame = stateFrame;
		friendlyCache.eachSecond = eachSecond;
		units.insert(units.end(), friendlyCache.units.begin(), friendlyCache.units.end());
		extractors.insert(extractors.end(), friendlyCache.extractors.begin(), friendlyCache.extractors.end());
	}

	/* The enemy units in the team's sight (`withRadar`: or on its radar), and
	 * the enemy extractors the team has seen in sight that have not been
	 * destroyed or seen gone. A unit on radar only has the radar blip's type
	 * and no health. Both the policy and the army read radar and sight, as
	 * their samples have them. */
	void ReadEnemies(std::vector<LiveUnit>& units, std::vector<Extractor>& extractors, int stateFrame, bool eachSecond,
		bool withRadar = true)
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || !circuit->IsInitialized()) {
			return;
		}
		const int currentFrame = engine->Game_getCurrentFrame(Id());
		if (enemyCache.frame == currentFrame && enemyCache.stateFrame == stateFrame
			&& enemyCache.eachSecond == eachSecond && enemyCache.withRadar == withRadar) {
			units.insert(units.end(), enemyCache.units.begin(), enemyCache.units.end());
			extractors.insert(extractors.end(), enemyCache.extractors.begin(), enemyCache.extractors.end());
			return;
		}
		enemyCache.units.clear();
		enemyCache.extractors.clear();
		const std::span<int> ids = UnitIdsBuffer();
		const int count = withRadar ? engine->getEnemyUnitsInRadarAndLos(Id(), ids.data(), std::ssize(ids))
		                            : engine->getEnemyUnits(Id(), ids.data(), std::ssize(ids));
		for (int index = 0; index < count; ++index) {
			const int id = ids[index];
			const float health = engine->Unit_getHealth(Id(), id);
			if (!IsAliveEnemy(id, stateFrame, health, dyingUnits)) {
				continue;
			}
			const int defId = engine->Unit_getDef(Id(), id);
			const bool inSight = health >= 0.f;  // the engine tells health in sight only
			LiveUnit unit;
			unit.id = id;
			unit.defId = inSight ? defId : -1;
			unit.side = policy::ENEMY;
			unit.inSight = inSight;
			float position[3];
			engine->Unit_getPos(Id(), id, position);
			unit.x = position[0];
			unit.z = position[2];
			unit.finished = !(inSight && engine->Unit_isBeingBuilt(Id(), id));
			if (inSight && defId >= 0) {
				const UnitFacts& facts = FactsOf(defId);
				unit.type = facts.policyType;
				unit.moves = facts.moves;
				if (facts.isExtractor) {
					enemyExtractors.Seen(id, unit.x, unit.z);
				} else {
					enemyExtractors.Forget(id);  // the id of a gone extractor, given to another unit
				}
			} else {
				unit.type = policyNetwork ? policyNetwork->RadarBlip() : -1;
				unit.moves = true;  // as the samples have a blip's type
			}
			// a finished structure with no health line yet came into sight since
			// the last: the health the engine tells now
			const SeenPlaces::Seen* record = seen.Find(id);
			const bool newlySeen = eachSecond && inSight && unit.finished && !unit.moves
				&& (record == nullptr || record->positionFrame < 0);
			PlaceAsSeen(unit, stateFrame, record, eachSecond, newlySeen ? HealthPercent(id, health) : policy::HEALTH_UNKNOWN);
			enemyCache.units.push_back(unit);
		}
		enemyExtractors.AppendTo(enemyCache.extractors);
		enemyCache.frame = currentFrame;
		enemyCache.stateFrame = stateFrame;
		enemyCache.eachSecond = eachSecond;
		enemyCache.withRadar = withRadar;
		units.insert(units.end(), enemyCache.units.begin(), enemyCache.units.end());
		extractors.insert(extractors.end(), enemyCache.extractors.begin(), enemyCache.extractors.end());
	}

	/* What a builder of the team works on, as the export's work lines name it
	 * (WORK_TASKS), from its first command: -1 for a unit that is no builder or
	 * has never worked, `none` for one that worked before. */
	int TaskOf(int unitId, const UnitFacts& facts)
	{
		if (facts.buildPower <= 0.f) {
			return -1;
		}
		const SSkirmishAICallback* engine = Engine();
		bool working = false;
		int index = taskIds.none;
		if (engine->Unit_getCurrentCommands(Id(), unitId) > 0) {
			const int command = engine->Unit_CurrentCommand_getId(Id(), unitId, 0);
			if (command < 0 || command == CMD_GUARD_ID) {
				working = true;
				index = taskIds.build;  // building, or helping what it guards build
			} else if (command == CMD_REPAIR_ID) {
				working = true;
				index = taskIds.repair;
			} else if (command == CMD_RECLAIM_ID) {
				working = true;
				index = taskIds.reclaim;
			} else if (command == CMD_RESURRECT_ID) {
				working = true;
				index = taskIds.resurrect;
			} else if (command == CMD_CAPTURE_ID) {
				working = true;
				index = taskIds.capture;
			} else if (command == CMD_RESTORE_ID) {
				working = true;
				index = taskIds.restore;
			}
		}
		if (working) {
			worked.insert(unitId);
			return index;
		}
		return worked.contains(unitId) ? taskIds.none : -1;
	}

	/* The features the team sees, with the metal and energy left in them. */
	const std::vector<LiveFeature>& ReadFeatures()
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr || !circuit->IsInitialized()) {
			cachedFeatures.clear();
			cachedFeaturesFrame = NO_CACHED_FRAME;
			return cachedFeatures;
		}
		const int currentFrame = engine->Game_getCurrentFrame(Id());
		if (cachedFeaturesFrame == currentFrame) {
			return cachedFeatures;
		}
		cachedFeatures.clear();
		int* ids = FeatureIdsBuffer();
		const int count = std::min(engine->getFeatures(Id(), ids, MAX_FEATURES_SEEN), MAX_FEATURES_SEEN);
		const int resources[2] = {MetalResourceId(), EnergyResourceId()};
		if (count > 0) {
			cachedFeatures.reserve(static_cast<std::size_t>(count));
		}
		for (int index = 0; index < count; ++index) {
			const int id = ids[index];
			const int defId = engine->Feature_getDef(Id(), id);
			float position[3];
			engine->Feature_getPosition(Id(), id, position);
			auto known = featureFacts.find(id);
			if (known != featureFacts.end()
				&& (known->second.defId != defId || known->second.x != position[0] || known->second.z != position[2])) {
				featureFacts.erase(known);  // a new feature under a freed id
				known = featureFacts.end();
			}
			if (known == featureFacts.end()) {
				FeatureFacts facts;
				facts.defId = defId;
				facts.x = position[0];
				facts.z = position[2];
				const int wreckDef = engine->Feature_getResurrectDef(Id(), id);
				if (wreckDef >= 0) {
					const char* wreckName = engine->UnitDef_getName(Id(), wreckDef);
					facts.wreck = (wreckName == nullptr || !policyNetwork) ? -1 : policyNetwork->TypeIndex(wreckName);
				}
				known = featureFacts.emplace(id, facts).first;
			}
			const FeatureFacts& facts = known->second;
			if (facts.defId < 0) {
				continue;
			}
			auto contained = featureContents.find(facts.defId);
			if (contained == featureContents.end()) {
				const float metal = resources[0] < 0 ? 0.f : engine->FeatureDef_getContainedResource(Id(), facts.defId, resources[0]);
				const float energy = resources[1] < 0 ? 0.f : engine->FeatureDef_getContainedResource(Id(), facts.defId, resources[1]);
				const bool reclaimable = engine->FeatureDef_isReclaimable(Id(), facts.defId);
				contained = featureContents.emplace(facts.defId, FeatureContents{metal, energy, reclaimable}).first;
			}
			const float left = std::clamp(engine->Feature_getReclaimLeft(Id(), id), 0.f, 1.f);
			LiveFeature feature;
			feature.id = id;
			feature.x = facts.x;
			feature.z = facts.z;
			feature.wreck = facts.wreck;
			contained->second.AppendIfEligible(cachedFeatures, feature, left);
		}
		cachedFeaturesFrame = currentFrame;
		return cachedFeatures;
	}

	/* The map's metal spots in BARb's order, with what each is worth as the
	 * samples have it (reason8.game.metal_spots, which scales a square's byte of
	 * 255 to 1): the game's spot finder, which BARb reads, sums the squares'
	 * bytes, 255 times as much (2299.9 against 9.02 for the first spot of
	 * Supreme Isthmus). */
	const std::vector<LiveSpot>& ReadSpots() const
	{
		const int frame = circuit->GetLastFrame();
		if (cachedSpotsFrame == frame) {
			return cachedSpots;
		}
		cachedSpots.clear();
		circuit::CMetalManager* metal = circuit->GetMetalManager();
		if (metal == nullptr) {
			return cachedSpots;
		}
		const auto& found = metal->GetSpots();
		const float scale = 1.f / 255.f;
		cachedSpots.reserve(found.size());
		for (int index = 0; index < static_cast<int>(found.size()); ++index) {
			LiveSpot spot;
			spot.index = index;
			spot.x = found[index].position.x;
			spot.z = found[index].position.z;
			spot.metal = found[index].income * scale;
			cachedSpots.push_back(spot);
		}
		cachedSpotsFrame = frame;
		return cachedSpots;
	}

	/* The export's snapshot at the end of `frame`: where every unit that moves or
	 * is being built is, with its health and build progress, of the team, its
	 * allies and the enemies in sight; an enemy on radar only, where it is.
	 * Without `whole`, its position line of state format 8 instead: the
	 * finished units that move among them, with their health. While a model of
	 * that format plays, both also take the finished structures' health, the
	 * export's health lines. */
	void Snapshot(int frame, bool whole)
	{
		InvalidateEntityCaches();
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const std::span<int> ids = UnitIdsBuffer();
		std::unordered_set<int> listed;
		std::unordered_set<int> present;
		std::unordered_set<int> enemiesInSight;
		for (const bool enemy : {false, true}) {
			const int count = enemy ? engine->getEnemyUnitsInRadarAndLos(Id(), ids.data(), std::ssize(ids))
			                        : FriendlyUnitsAndFrames(engine, Id(), ids);
			for (int index = 0; index < count; ++index) {
				const int id = ids[index];
				listed.insert(id);
				const float health = engine->Unit_getHealth(Id(), id);
				const bool alive = enemy ? IsAliveEnemy(id, frame, health, dyingUnits)
				                         : IsAliveFriendly(id, frame, health, dyingUnits);
				if (!alive) {
					continue;
				}
				const int defId = engine->Unit_getDef(Id(), id);
				const bool inSight = health >= 0.f;
				float position[3];
				engine->Unit_getPos(Id(), id, position);
				present.insert(id);
				if (!inSight || defId < 0) {
					if (whole) {
						seen.Line(id, frame, position[0], position[2]);  // on radar only: where, no health
					}
					continue;
				}
				if (enemy) {
					enemiesInSight.insert(id);
					if (FactsOf(defId).isExtractor) {
						enemyExtractors.Seen(id, position[0], position[2]);
					} else {
						enemyExtractors.Forget(id);
					}
				} else {
					enemyExtractors.Forget(id);
				}
				const bool beingBuilt = engine->Unit_isBeingBuilt(Id(), id);
				if (!FactsOf(defId).moves && !beingBuilt) {
					if (EachSecond()) {
						seen.Position(id, frame, position[0], position[2], HealthPercent(id, health));
					}
					continue;  // finished structures are in no snapshot
				}
				if (!whole) {
					if (!beingBuilt) {
						seen.Position(id, frame, position[0], position[2], HealthPercent(id, health));
					}
					continue;
				}
				const float progress = beingBuilt ? engine->Unit_getBuildProgress(Id(), id) : 1.f;
				seen.Snapshot(id, frame, position[0], position[2], HealthPercent(id, health),
					static_cast<int>(std::floor(100.f * std::max(progress, 0.f))));
			}
		}
		if (hasStrikeAir) {
			for (int id : NeutralStrikeAir(frame)) {
				float position[3];
				engine->Unit_getPos(Id(), id, position);
				present.insert(id);
				const int health = HealthPercent(id, engine->Unit_getHealth(Id(), id));
				const bool beingBuilt = engine->Unit_isBeingBuilt(Id(), id);
				if (whole) {
					const float progress = beingBuilt ? engine->Unit_getBuildProgress(Id(), id) : 1.f;
					seen.Snapshot(id, frame, position[0], position[2], health,
						static_cast<int>(std::floor(100.f * std::max(progress, 0.f))));
				} else if (!beingBuilt) {
					seen.Position(id, frame, position[0], position[2], health);
				}
			}
		}
		enemyExtractors.PresentInSight(enemiesInSight, frame);
		if (whole) {
			seen.Retain(present);  // a position line forgets none: the next snapshot does
			if (hasMapAwareness && dyingUnits.Size() > 0) {
				// Keep destruction markers while a neutral death script is still listed.
				const int count = engine->getNeutralUnits(Id(), ids.data(), std::ssize(ids));
				if (count > 0) {
					listed.insert(ids.begin(), ids.begin() + count);
				}
			}
			dyingUnits.Prune(listed, frame);
			// BARb refreshes its sight map every 10 frames at best, so an extractor
			// that left sight is checked for absence only a snapshot later
			if (circuit->IsInitialized()) {
				const circuit::CMapManager* sight = circuit->GetMapManager();
				circuit::CMap* map = circuit->GetMap();
				if (sight != nullptr && map != nullptr) {
					const float width = static_cast<float>(circuit::CTerrainManager::GetTerrainWidth());
					const float height = static_cast<float>(circuit::CTerrainManager::GetTerrainHeight());
					enemyExtractors.ForgetGone(frame - SNAPSHOT_FRAMES, [&](float x, float z) {
						return x >= 0.f && z >= 0.f && x < width && z < height
							&& sight->IsInLOS(springai::AIFloat3(x, map->GetElevationAt(x, z), z));
					});
				}
			}
		}
	}

	/* A unit line of the export with the unit's place: created, idle. */
	void SeenLine(int unitId, int frame)
	{
		float position[3];
		Engine()->Unit_getPos(Id(), unitId, position);
		seen.Line(unitId, frame, position[0], position[2]);
	}

	/* One line with the policy's entities for a decision, for `reason8 bot check`
	 * to compare with the state export: the builder's place, then every unit
	 * (id:type:side:task:dx:dz:health:build:age:flags), feature
	 * (id:dx:dz:metal:energy:wreck) and metal spot (index:dx:dz:metal:state) in
	 * the order of their slots. */
	void LogEntities(const IdleBuilder& builder)
	{
		const PolicyInputs& inputs = policyModel->Current().inputs;
		const EntitySlots& slots = policyModel->Current().slots;
		{
			events::Event event(Id(), circuit->GetTeamId(), builder.frame, events::Kind::entities);
			Unit(event, builder).Array("centre").Item(slots.centreX).Item(slots.centreZ).End().Array("units");
			for (int slot = 0; slot < slots.units; ++slot) {
				event.Array(nullptr)
					.Item(slots.unitIds[slot])
					.Item(inputs.unitsType[slot])
					.Item(inputs.unitsSide[slot])
					.Item(inputs.unitsTask[slot])
					.Item(inputs.unitsDx[slot])
					.Item(inputs.unitsDz[slot])
					.Item(inputs.unitsHealth[slot])
					.Item(inputs.unitsBuild[slot])
					.Item(inputs.unitsAge[slot])
					.Item(inputs.unitsFlags[slot])
					.End();
			}
			event.End().Array("features");
			for (int slot = 0; slot < slots.features; ++slot) {
				event.Array(nullptr)
					.Item(slots.featureIds[slot])
					.Item(inputs.featuresDx[slot])
					.Item(inputs.featuresDz[slot])
					.Item(inputs.featuresMetal[slot])
					.Item(inputs.featuresEnergy[slot])
					.Item(inputs.featuresWreck[slot])
					.End();
			}
			event.End().Array("spots");
			for (int slot = 0; slot < slots.spots; ++slot) {
				event.Array(nullptr)
					.Item(slots.spotIndices[slot])
					.Item(inputs.spotsDx[slot])
					.Item(inputs.spotsDz[slot])
					.Item(inputs.spotsMetal[slot])
					.Item(inputs.spotsState[slot])
					.End();
			}
			event.End();
		}
	}

	/* One line with the inputs of a decision as the model got them: every name, and
	 * every number but zero, by the model's inputs; "?" for a missing one. */
	void LogInputs(const IdleBuilder& builder, const Inputs& inputs)
	{
		events::Event event(Id(), circuit->GetTeamId(), builder.frame, events::Kind::inputs);
		if (!event.On()) {
			return;
		}
		Unit(event, builder).Object("inputs");
		for (const auto& [inputName, categorical] : inputNames) {
			if (categorical) {
				const std::string* name = inputs.Name(inputName);
				if (name == nullptr) {
					event.Null(inputName.c_str());
				} else {
					event.Str(inputName.c_str(), *name);
				}
				continue;
			}
			const double* number = inputs.Number(inputName);
			if (number == nullptr) {
				event.Null(inputName.c_str());
			} else if (*number != 0.0) {
				event.Num(inputName.c_str(), *number);  // zeros left out, as in the log
			}
		}
		event.End();
	}

	/* The kind of a builder, as reason8/context/builders.py tells it from the unit files. */
	static std::string Kind(const CCircuitDef* def)
	{
		if (def->IsRoleComm()) {
			return COMMANDER;
		}
		const bool lists = !def->GetBuildOptions().empty();
		if (!def->IsMobile()) {
			return lists ? FACTORY : TOWER;
		}
		return lists ? CONSTRUCTION : OTHER_BUILDER;
	}

	/* A rezbot, a mobile builder that only does jobs: what it can do changes
	 * when a target enters its reach, so it waits longer each time in a row it
	 * can do nothing (RezbotWaitFrames). */
	static bool IsRezbot(const CCircuitDef* def)
	{
		return Kind(def) == OTHER_BUILDER;
	}

	/* Whether the builder can ever give `answer`: a unit of its build list, or a job
	 * its unit definition allows. Factories take no jobs. What the team cannot afford
	 * stays possible (ADR 0007). */
	bool CanGive(const CCircuitDef* def, const std::string& kind, const std::string& answer) const
	{
		if (answer == STAY_IDLE_ANSWER) {
			return kind == FACTORY && policyModel != nullptr && !isLookingAtRunning && def->GetCostM() < 1500.f;
		}
		if (IsJob(answer)) {
			if (kind == FACTORY) {
				return false;
			}
			if (answer == "assist") return def->IsAbleToAssist();
			if (answer == "reclaim") return def->IsAbleToReclaim();
			if (answer == RECLAIM_UNIT_ANSWER) {
				return policyModel != nullptr && (kind == COMMANDER || kind == CONSTRUCTION)
					&& def->IsAbleToReclaim();
			}
			if (answer == "repair") return def->IsAbleToRepair();
			return def->IsAbleToResurrect();
		}
		CCircuitDef* built = circuit->GetCircuitDef(answer.c_str());
		return built != nullptr && def->CanBuild(built) && CanStandOnMap(built);
	}

	CCircuitAI* circuit;
	bool on = false;
	std::unique_ptr<AnswerModel> model;
	std::mt19937 random;

	// the neural policy, when it is the one that answers
	std::shared_ptr<const PolicyNetwork> policyNetwork;
	PolicyModel* policyModel = nullptr;  // owned by `model`
	std::set<std::string> extractorNames;
	struct TaskIds {
		int none = -1;
		int build = -1;
		int repair = -1;
		int reclaim = -1;
		int resurrect = -1;
		int capture = -1;
		int restore = -1;
	};
	struct FriendlyCache {
		int frame = NO_CACHED_FRAME;
		int stateFrame = NO_CACHED_FRAME;
		bool eachSecond = false;
		std::vector<LiveUnit> units;
		std::vector<Extractor> extractors;
		std::vector<std::pair<std::size_t, int>> builderIndices;  // (index in units, defId)
	};
	struct EnemyCache {
		int frame = NO_CACHED_FRAME;
		int stateFrame = NO_CACHED_FRAME;
		bool eachSecond = false;
		bool withRadar = true;
		std::vector<LiveUnit> units;
		std::vector<Extractor> extractors;
	};
	TaskIds taskIds;  // pre-resolved WORK_TASKS indices
	mutable int metalResourceId = -1;
	mutable int energyResourceId = -1;
	mutable std::vector<int> unitIdsBuffer;
	FramesForBarb framesForBarb;
	mutable std::vector<int> featureIdsBuffer;
	FriendlyCache friendlyCache;
	EnemyCache enemyCache;
	int cachedFeaturesFrame = NO_CACHED_FRAME;
	std::vector<LiveFeature> cachedFeatures;
	int cachedFriendlyExtractorsFrame = NO_CACHED_FRAME;
	std::vector<StandingExtractor> cachedFriendlyExtractors;
	mutable int cachedSpotsFrame = NO_CACHED_FRAME;
	mutable std::vector<LiveSpot> cachedSpots;
	SeenPlaces seen;  // where the state export would have seen each unit
	DyingUnits dyingUnits;  // destroyed units the engine may still list while their death script runs
	EnemyExtractors enemyExtractors;  // spotted enemy extractors, remembered out of sight
	std::unordered_set<int> worked;  // builders that have had work
	std::unordered_map<int, FeatureFacts> featureFacts;
	std::unordered_map<int, FeatureContents> featureContents;  // by feature definition
	BatchTaken batchTaken;  // what the orders of the batch being decided took
	bool entitiesLogged = false;  // the last decision's entities were logged
	bool logInputs = false;  // the AI option log_inputs: inputs and entities lines
	int batchCap = BATCH_CAP;
	QueuedAnswers queuedAnswers;  // by unit: the answers queued after its batch's first
	std::vector<std::pair<std::string, bool>> inputNames;  // the vector's inputs, and whether each is categorical

	std::set<std::string> types;  // the unit types of own_done_<type>
	bool hasSkill = false;
	bool hasMapAwareness = false;
	bool hasStrikeAir = false;
	SightEntries strikeAirEntries;  // of enemy bombers and gunships
	bool hasFactoryRepeat = false;
	bool looksAtFactories = false;  // the policy says when to change a running factory's queue
	double skill = std::numeric_limits<double>::quiet_NaN();
	std::string skillSource;
	int decisions = 0;
	struct Decision {
		IdleBuilder builder;
		Answers answers;
	};
	Decision last;  // the last decision's builder and the model's answers, to draw again

	// what the inputs need to remember
	OrderHistory history;
	OrderBook book;  // the model's orders until carried out, and the answers held back
	std::unordered_map<int, Idle> idle;  // units by their last idle event, until a frame after an order
	Economy lastSecond;  // the economy at the end of the last whole second's frame
	std::unordered_map<int, UnitFacts> unitFacts;  // by unit def
	std::string faction;
	std::string startPosition;
	std::string startRole;
	std::unique_ptr<Sharer> sharer;  // with the model on

	// the looks at running factories
	FactoryLooks factoryLooks;
	bool isLookingAtRunning = false;  // the decision going on is about one
	QueueAnswers queueAnswers;  // of the orders decided so far

	// the orders of ours (ADR 0008)
	std::unique_ptr<PlacesAndTargets> places = std::make_unique<NearestCandidate>();
	FactoryCounts factoryCounts;  // how many units a factory order makes
	PlannedSites<CCircuitDef*> plannedSites;  // by unit: the sites its orders marked on BARb's blocking map
	IUnitTask* endedTask = nullptr;  // the task of the order that ended last, and its units
	int endedUnits = 1;
	Claims claims;  // metal spots, sites and features taken or refused
	std::unordered_map<int, Given> orders;  // by unit: the order it is on
	int leaving = -1;  // the unit the engine is moving to another team, until BARb ends its task
	std::vector<IUnitTask*> released;  // tasks of ended orders, our reference released next frame
	std::vector<std::pair<float, float>> usualSpots;  // the usual metal spots of the AI's position, in order
	Outcome lastOutcome = Outcome::NO_ANSWERS;
	std::unordered_map<int, StartedConstruction> startedBy;  // unfinished structure id -> site
	std::unordered_map<int, int> lastStarted;  // by builder: the last unit it started
	int factoriesWithoutNeed = 0;  // factories JobTargets found that need no help
	std::unordered_map<int, int> factoryRests;  // by factory: no guard until this frame (HELP_REST_FRAMES)
	/* A rezbot that could do nothing the last times in a row. */
	struct RezbotWait {
		int times = 0;  // in a row
		std::set<std::pair<int, int>> inReach;  // its targets when it began to wait (TargetsInReach)
		int checked = 0;  // the frame they were last looked for
	};
	std::unordered_map<int, RezbotWait> rezbotWaits;  // by unit
	StuckBuilders stuckBuilders{REFUSED_PLACE_RADIUS};
	SiteSearchBudget siteSearches{SEARCH_PLACES_PER_DECISION, SEARCH_PLACES_PER_FRAME};
	double searchMilliseconds = 0.0;  // in BARb's site finder, for the log
	std::unordered_map<int, int> placeRetries;  // by unit: the frame its order is placed again
	std::int64_t emptyRingPlaces = 0;  // examined by probes that found no site, and the time they took
	double emptyRingMilliseconds = 0.0;
	bool searchRefused = false;  // the order being prepared had a search refused
	bool decisionSearchRefused = false;  // the decision had one
	Unplaceable unplaceable{UNPLACEABLE_CELL, UNPLACEABLE_FRAMES, UNPLACEABLE_NEAR};
	int searchesRemembered = 0;  // wide searches not run: no site there lately
	mutable std::unordered_map<int, bool> standsOnMap;  // by unit def: CanStandOnMap
	std::unordered_map<int, FactoryExits> factoryExits;  // by unit def: ExitsOf
	std::vector<float> slopes;  // the engine's slope map, and the frame it is of
	int slopesFrame = NO_CACHED_FRAME;
	EnclosedGround enclosedGround;  // found on the ground of that frame
	std::array<std::vector<bool>, TRAVELS> bars;  // by Travel: ReadBars
	std::bitset<TRAVELS> barsRead;
	bool placingAgain = false;  // an order placed again without the policy's decision: the nearest candidate
	bool snapshots = false;  // kept for the army answers while the policy decides
	bool armyEachSecond = false;  // the army model reads the places of state format 8
	Inputs lastVector;  // the vector of the last decision, and the frame of its state
	int lastVectorFrame = -1;
	Inputs previousVector;  // the one of the last frame before that one's
	int previousVectorFrame = -1;
	Phases phases;  // of the decision going on
	static_assert(static_cast<int>(Outcome::NO_ANSWERS) == 3, "outcomes holds one count per Outcome");
	int outcomes[4] = {};  // decisions by outcome (Choice.h), and what came of them, for the summary
	long ordersGiven = 0;
	long ordersCarried = 0;
	long waitsGiven = 0;
	double decisionMilliseconds = 0.0;
	double decisionSearchMilliseconds = 0.0;
	TimeHistogram decisionSearchTimes;
	TimeHistogram decisionTimes;  // milliseconds of every decision
	DecisionFrameTimes decisionFrameTimes;
};

std::unordered_map<int, std::unique_ptr<NextOrders>> nextOrders;

}  // namespace

void NextOrderUpdate(int skirmishAIId, int frame)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->Update(frame);
	}
}

void NextOrderLookAtFactories(int skirmishAIId, int frame)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->LookAtFactories(frame);
	}
}

void NextOrderUnitIdle(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitIdle(unitId);
	}
}

void NextOrderCommandFinished(int skirmishAIId, int unitId, int commandTopic)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->CommandFinished(unitId, commandTopic);
	}
}

void NextOrderUnitCaptured(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitLeaving(unitId);
	}
}

void NextOrderUnitDestroyed(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitDestroyed(unitId);
	}
}

void NextOrderEnemyDestroyed(int skirmishAIId, int enemyId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->EnemyDestroyed(enemyId);
	}
}

void NextOrderEnemyEnterLOS(int skirmishAIId, int enemyId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->EnemyEnterLOS(enemyId);
	}
}

void NextOrderEnemyLeaveLOS(int skirmishAIId, int enemyId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->EnemyLeaveLOS(enemyId);
	}
}

void NextOrderUnitCreated(int skirmishAIId, int unitId, int builderId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitCreated(unitId, builderId);
	}
}

void NextOrderUnitFinished(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitFinished(unitId);
	}
}

bool NextOrderRecoverBuild(int skirmishAIId, int unitId, float x, float y, float z, int deadline)
{
	const auto found = nextOrders.find(skirmishAIId);
	return found != nextOrders.end() && found->second->RecoverBuild(unitId, x, y, z, deadline);
}

void NextOrderPlayerCommand(int skirmishAIId, int unitId, int topic)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (topic == COMMAND_UNIT_MOVE && found != nextOrders.end()) {
		found->second->PlayerMove(unitId);
	}
}

std::span<const int> NextOrderFriendlyFrames(int skirmishAIId)
{
	const auto found = nextOrders.find(skirmishAIId);
	return found != nextOrders.end() ? found->second->ReadFramesForBarb() : std::span<const int>();
}

bool NextOrderAddedFrame(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	return found != nextOrders.end() && found->second->AddedFrame(unitId);
}

void RegisterNextOrder(asIScriptEngine* engine, CCircuitAI* circuit)
{
	// On failed registration, release sharing's callback while the circuit
	// still exists. Only a started army calls Released at teardown.
	auto orders = std::make_unique<NextOrders>(circuit);
	NextOrders* object = orders.get();
	const auto registerBinding = [engine, object](const char* signature, const asSFuncPtr& method) {
		const int result = engine->RegisterGlobalFunction(signature, method, asCALL_THISCALL_ASGLOBAL, object);
		if (result < 0) {
			throw std::runtime_error(std::string("Reason8: cannot register ") + signature
				+ " (AngelScript returned " + std::to_string(result) + ")");
		}
	};

	registerBinding("bool Reason8ModelOrders()",
		asMETHOD(NextOrders, IsOn));
	registerBinding("IUnitTask@+ Reason8GiveOrder(CCircuitUnit@)",
		asMETHOD(NextOrders, GiveOrder));
	registerBinding("int Reason8OrderUnits(IUnitTask@)",
		asMETHOD(NextOrders, OrderUnits));
	registerBinding("void Reason8UsualSpot(float, float)",
		asMETHOD(NextOrders, UsualSpot));
	registerBinding("void Reason8BarbOrdered(CCircuitUnit@, IUnitTask@)",
		asMETHOD(NextOrders, BarbOrdered));
	registerBinding("void Reason8SetStart(const string& in, const string& in)",
		asMETHOD(NextOrders, SetStart));
	registerBinding("void Reason8Seat(const string& in, float, float, const string& in)",
		asMETHOD(NextOrders, Seat));
	registerBinding("bool Reason8ShouldRetreat(CCircuitUnit@)",
		asMETHOD(NextOrders, ShouldRetreat));
	registerBinding("void Reason8LogStart(float, float, int, int, int)",
		asMETHOD(NextOrders, LogStart));
	StartArmy(circuit, object);
	nextOrders[circuit->GetSkirmishAIId()] = std::move(orders);
}

}  // namespace reason8
