/* Reason8 next order; see NextOrder.h. GPL-2.0-or-later. */

#include "NextOrder.h"

#include "ArmyAnswers.h"
#include "Choice.h"
#include "Events.h"
#include "FactoryCounts.h"
#include "FactoryHelp.h"
#include "Governor.h"
#include "IdleStretches.h"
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
#include "StructureMiddles.h"
#include "Timing.h"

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
#include "util/Utils.h"
#include "util/math/Geometry.h"

#include "Feature.h"
#include "FeatureDef.h"
#include "Unit.h"
#include "WrappFeature.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"
#include "angelscript/include/angelscript.h"

#include <algorithm>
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
const char* const STRUCTURE_MIDDLES_FILE = "reason8/structure_middles.txt";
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
/* Most units a team can have, for the buffer of getTeamUnits. */
constexpr int MAX_TEAM_UNITS = 10000;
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
/* How far from its centre a site for a structure is searched for, as BARb's
 * builder tasks search (IBuilderTask::Execute), and how far the centre moves
 * from the builder when a site is chosen again after the engine refused one. */
constexpr float SITE_SEARCH_RADIUS = 200.f * 8.f;
constexpr float SITE_SHIFT = 256.f;
/* A builder that can move looks for the target of a job this far around it:
 * about 40 s of a construction bot's travel, within BARb's 20 to 60 s. */
constexpr float JOB_RADIUS = 1500.f;
/* A builder is at its work when it is within its build distance plus the
 * target's radius plus this slack for elevation, turning, and pathing. */
constexpr float REACH_MARGIN = 64.f;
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
/* A place whose build the engine refused is not tried again within this. */
constexpr float REFUSED_PLACE_RADIUS = 48.f;
/* When no cell the policy scores can be built on, BARb's site finder searches
 * this far around its most likely place. */
constexpr float POLICY_SITE_RADIUS = 400.f;
/* A cell the policy scores is built on where BARb's site finder finds a site
 * within this of its centre: one square of BARb's blocking map, whose masks
 * keep a gap around structures that blow up (a converter's yard, a wind
 * turbine's or a defence's circle) and none between walls. */
constexpr float CELL_SITE_RADIUS = 16.f;
/* The places BARb's site finder may examine (SiteSearchBudget) for one
 * decision, or one order placed again, and in one frame, from the cost of a
 * place measured in the games (0.06 microseconds a place in rings that found
 * nothing, 0.01 to 0.9 by team): a whole search within SITE_SEARCH_RADIUS that
 * finds nothing (52,500 places with its rings) fits a decision, and the
 * search of a frame stays near 5 ms. A search from a centre
 * runs out in rings from SEARCH_FIRST_RING, so one that finds a site near
 * the centre costs little. A structure type a search of POLICY_SITE_RADIUS
 * or more found no site for around a place (a square of UNPLACEABLE_CELL) is
 * not searched for there again by builders of the same mobility class for
 * UNPLACEABLE_FRAMES: 10 s, two decisions of a builder that waits. A builder
 * whose order was refused for the budget
 * waits SEARCH_REFUSED_WAIT_FRAMES, not NOTHING_WAIT_FRAMES: the site may be
 * free to search next frame. */
constexpr std::int64_t SEARCH_PLACES_PER_DECISION = 60000;
constexpr std::int64_t SEARCH_PLACES_PER_FRAME = 80000;
constexpr float SEARCH_FIRST_RING = 400.f;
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
		float area = 0.f;           // the probability that a job is given on an area
		std::vector<float> radius;  // the logits of its radius bins; empty without area heads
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
		// an output of this order the network could not give: its heads or cells for an answer
		// the policy has; what it decides is then no evidence for any place or target
		bool failed = false;
	};

	PolicyModel(std::shared_ptr<const PolicyNetwork> network, Gather gather)
		: network(std::move(network)), gather(std::move(gather)) {}

	std::string Name() const override { return network->Name(); }

	Answers Predict(const IdleBuilder& builder) override
	{
		const auto start = std::chrono::steady_clock::now();
		decision = Decision();
		decision.builder = builder;
		gather(builder, decision.vector, decision.inputs, decision.slots);
		const auto gathered = std::chrono::steady_clock::now();
		decision.encoded = network->Encode(decision.inputs);
		Answers answers = Next(0, PreviousOrder(), builder.x, builder.z);
		const auto end = std::chrono::steady_clock::now();
		gatherSeconds += std::chrono::duration<double>(gathered - start).count();
		networkSeconds += std::chrono::duration<double>(end - gathered).count();
		++decisions;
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
		decision.failed = false;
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
			decision.failed = true;
			return nullptr;
		}
		Heads heads;
		heads.answer = index;
		heads.given = std::move(evaluated.given);
		heads.stop = 1.f / (1.f + std::exp(-evaluated.stop));
		heads.facing = std::move(evaluated.facing);
		heads.targets = std::move(evaluated.targets);
		heads.spots = std::move(evaluated.spots);
		heads.anchors = std::move(evaluated.anchors);
		heads.area = 1.f / (1.f + std::exp(-evaluated.area));
		heads.radius = std::move(evaluated.radius);
		decision.heads.push_back(std::move(heads));
		return &decision.heads.back();
	}

	std::vector<float> Cells(const Heads& heads, int anchor)
	{
		std::vector<float> cells = network->Cells(decision.encoded, heads.given, anchor);
		if (cells.size() != policy::CELLS) {
			decision.failed = true;
		}
		return cells;
	}

	/* Whether an output the current order needed could not be evaluated. */
	bool Failed() const { return decision.failed; }

	/* The probability that the player leaves the builder as it is, before any
	 * order of the batch; none for a policy that has no leave output or did not
	 * give one for this decision. */
	std::optional<float> Leave() const
	{
		const std::optional<float>& logit = decision.encoded.leave;
		if (!logit) {
			return std::nullopt;
		}
		return 1.f / (1.f + std::exp(-*logit));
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
	float buildPower = 0.f;
	float metalCost = 0.f;
	int policyType = -1;      // its index among the policy's unit types
	bool isExtractor = false;  // among the policy's extractors
	BodyOffset middle;         // of a structure: its middle from its base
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
		FollowIdleStretches(frame);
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
		exportedQueues.Looked(unitId);
		if (on && topic == COMMAND_UNIT_BUILD) {
			NoteFactoryOrders(unitId);
		}
		const auto found = orders.find(unitId);
		if (found != orders.end()) {
			Given& given = found->second;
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
		exportedQueues.Looked(unitId);
		if (EmptyingBeginsStretch(unitId)) {  // the queue as the export reads it at the idle event
			idleStretches.QueueSeen(unitId, frame, ExportedLength(unitId), true);
		}
		// a second idle event while its queue held nothing: one stretch, as the samples join them
		idleStretches.Began(unitId, IdleFrom(unitId, frame));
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
		CCircuitDef* def = unit->GetCircuitDef();
		IdleBuilder builder;
		builder.skirmishAIId = Id();
		builder.teamId = circuit->GetTeamId();
		builder.unitId = unit->GetId();
		builder.unit = def->GetDef()->GetName();
		builder.kind = Kind(def);
		builder.buildPower = def->GetWorkerTime();
		builder.frame = circuit->GetLastFrame();
		// where the export has it, as the entities around it are placed (PlaceOf): a
		// factory's base, not the middle of its body
		const MapPlace place = PlaceOf(builder.unitId, Engine()->Unit_getDef(Id(), builder.unitId));
		builder.x = place.x;
		builder.z = place.z;

		if (const std::optional<OrderBook::Order> previous = book.TakePending(builder.unitId)) {
			CarriedOut(*previous, builder.frame);  // its task did not end at once, and it is idle again
		}

		last = {builder, model->Predict(builder)};
		const std::string atLook = AnswerAtLook(def);
		const std::string chosen = atLook.empty() ? Choose(def, "") : atLook;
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
		return chosen;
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
		const auto start = std::chrono::steady_clock::now();
		phases = Phases();
		phases.start = start;
		phases.searchMilliseconds = searchMilliseconds;
		phases.searchPlaces = siteSearches.Charged();
		phases.writeMilliseconds = events::WriteMilliseconds();
		IUnitTask* task = DecideAndGive(unit);
		const double milliseconds
			= std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		Timed(milliseconds);
		if (milliseconds >= SLOW_DECISION_MS) {
			SlowDecision(unit, milliseconds);
		}
		return task;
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
		if (std::optional<OwnOrder> wait = WaitForFirstLook(unit)) {
			return Give(unit, *wait);
		}
		phases.ended = Since(phases);
		std::string answer = Decide(unit);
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
		return Give(unit, *order, batch);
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
			.Int("searches_skipped", searchesRemembered)
			.Int("looks", looks)
			.Int("looks_held", looksHeld)
			.Num("look_lag_mean_frames", lookLags == 0 ? 0.0 : static_cast<double>(lookLagFrames) / lookLags)
			.Int("look_lag_max_frames", lookLagMaxFrames);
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
			return answer != RECLAIM_UNIT_ANSWER && (answer != STAY_IDLE_ANSWER || StayLookDue(builder))
				&& CanGive(def, builder.kind, answer) && !book.HeldBack(builder.unitId, answer, builder.frame);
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
				const char* why = following->command == Command::WAIT ? "wait" : "guard";
				Event(events::Kind::batch_ended)
					.Int("unit", unit->GetId())
					.Int("position", position + 1)
					.Str("answer", answer)
					.Str("why", why);
				break;
			}
			batch.push_back(*following);
			before = *following;
		}
		return batch;
	}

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
		if (found == orders.end() || found->second.task != task) {
			return;
		}
		OwnOrder& order = found->second.order;
		const int priority = PriorityOrder(order, found->second.batch);
		if (order.command != Command::WAIT && !Send(unit, order, 0, priority == 0)) {
			found->second.endAt = circuit->GetLastFrame();  // its target went away since it was chosen
			return;
		}
		SendBatch(unit, found->second.batch, priority - 1);
		CommandsOnTheirWay(order, found->second.batch, QueuedCommands(unit->GetId()));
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

	/* Whether the library holds an idle unit until the samples' first look at
	 * it, asked by the scripts for a unit whose batch ended (reaction.as): the
	 * frames to that look when the policy times its idle itself (CanLeaveIdle),
	 * with no reaction delay drawn on top, 0 once it is due. The samples ask
	 * "leave it" from that look on, so the policy's leaves already hold the idle
	 * time players take, the time the reaction delays were measured from (ADR
	 * 0004). The library's own wait ends in the frame of the look
	 * (WaitForFirstLook, LookAgain), where a wait of the scripts ends when
	 * BARb's managers next update the unit, most of a second late at a first
	 * look one second after going idle. -1 when the policy does not time it: the
	 * scripts draw the delay. */
	int HoldForFirstLook(CCircuitUnit* unit)
	{
		if (!on || unit == nullptr || policyModel == nullptr || !policyModel->Network().HasLeaveOutput()) {
			return -1;
		}
		const CCircuitDef* def = unit->GetCircuitDef();
		if (def == nullptr) {
			return -1;
		}
		const std::string kind = Kind(def);
		if (!CanLeaveIdle(def, kind)) {
			return -1;
		}
		const int now = circuit->GetLastFrame();
		const int since = IdleSince(unit->GetId()).value_or(now);
		const int frames = LookGridOf(kind)->FirstLookWait(since, now);
		if (frames > 0) {
			heldForFirstLook[unit->GetId()] = since;
		}
		return frames;
	}

	/* The wait of a unit the scripts asked the library to hold until the first
	 * look of its idle stretch (HoldForFirstLook); none once the look is due or
	 * the unit has gone idle anew since. */
	std::optional<OwnOrder> WaitForFirstLook(CCircuitUnit* unit)
	{
		const auto held = heldForFirstLook.find(unit->GetId());
		if (held == heldForFirstLook.end()) {
			return std::nullopt;
		}
		const int since = held->second;
		heldForFirstLook.erase(held);
		const policy::LookGrid* grid = LookGridOf(Kind(unit->GetCircuitDef()));
		const int now = circuit->GetLastFrame();
		if (grid == nullptr || IdleSince(unit->GetId()) != since || grid->Asks(since, now)) {
			return std::nullopt;
		}
		OwnOrder wait = NewOrder(unit, FIRST_LOOK_ANSWER);
		wait.command = Command::WAIT;
		wait.lookIdleSince = since;
		wait.untilFrame = grid->LookFrame(since, 0);
		wait.place = "waits for the first look at frame " + std::to_string(wait.untilFrame);
		return wait;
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
		idleStretches.Gone(unitId);  // the samples end a stretch with the gift
		exportedQueues.Gone(unitId);
		friendlyCache.frame = NO_CACHED_FRAME;
		cachedFriendlyExtractorsFrame = NO_CACHED_FRAME;
	}

	/* Another team gave `unitId` to `newTeamId`. A builder the samples count
	 * idle that came with nothing queued stands idle from now: its player was
	 * handed an idle builder, as the samples have one its giver stopped. A
	 * factory counts once it is finished, as factory_state.py starts a new
	 * stretch for a finished one with nothing queued or under construction,
	 * which its queue holds while it builds. */
	void UnitGiven(int unitId, int newTeamId)
	{
		const SSkirmishAICallback* engine = Engine();
		if (!on || engine == nullptr || newTeamId != circuit->GetTeamId()) {
			return;
		}
		const int defId = engine->Unit_getDef(Id(), unitId);
		CCircuitDef* def = defId >= 0 ? circuit->GetCircuitDef(defId) : nullptr;
		if (def == nullptr || !IdleCounted(def, Kind(def))) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		if (engine->Unit_isBeingBuilt(Id(), unitId)) {
			exportedQueues.Gone(unitId);
			idleStretches.Received(unitId, frame, 0, Built::under_construction);
			return;
		}
		exportedQueues.Looked(unitId);
		exportedQueues.Arrived(unitId, frame);
		idleStretches.Received(unitId, frame, ExportedLength(unitId), Built::finished);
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
		startedBy.erase(unitId);
		seen.Forget(unitId);
		idle.erase(unitId);
		idleStretches.Gone(unitId);
		exportedQueues.Gone(unitId);
	}

	/* Another team of the ally team lost a unit, which the engine still lists
	 * among the friendly units until its death script finishes; a command the
	 * governor holds aimed at it is not sent. */
	void AllyUnitDestroyed(int unitId)
	{
		GovernorTargetLost(Id(), unitId);
		if (!on) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		InvalidateEntityCaches();
		dyingUnits.Destroyed(unitId, engine->Game_getCurrentFrame(Id()));
	}

	AiTeam Teams() const
	{
		const SSkirmishAICallback* engine = Engine();
		return {circuit->GetTeamId(), engine == nullptr ? -1 : engine->Game_getMyAllyTeam(Id())};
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
		enemyExtractors.Forget(enemyId);
	}

	/* An enemy entered the ally team's sight: remember extractors even when no
	 * builder happens to decide while they are visible. */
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
		if (FactsOf(defId).isExtractor) {
			const MapPlace place = PlaceOf(enemyId, defId);
			enemyExtractors.Seen(enemyId, place.x, place.z);
		} else {
			enemyExtractors.Forget(enemyId);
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
		worked.erase(unitId);
		rezbotWaits.erase(unitId);
		lastStarted.erase(unitId);
		lookScheduled.erase(unitId);
		unitFinishedAt.erase(unitId);
		for (auto& [builder, started] : lastStarted) {
			if (started == unitId) {
				started = -1;  // the id of a unit it started is another unit's now
			}
		}
		factoryRests.erase(unitId);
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
		const int createdDef = Engine()->Unit_getDef(Id(), unitId);
		const MapPlace place = PlaceOf(unitId, createdDef);
		const SiteCommand created{-createdDef, place.x, place.z};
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
		exportedQueues.Looked(unitId);
		if (const SSkirmishAICallback* engine = Engine(); engine != nullptr) {
			exportedQueues.Arrived(unitId, engine->Game_getCurrentFrame(Id()));
		}
		NoteFactoryIdle(unitId);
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
	/* An order of ours with the task that carries it. */
	struct Given {
		OwnOrder order;
		IUnitTask* task = nullptr;
		int endAt = -1;  // a frame at which it ends at once: its commands could not be sent
		std::vector<OwnOrder> batch;  // the orders queued after it, in their order
		int notNeeded = 0;  // a guard's checks in a row that found its factory no bottleneck
		ConstructionQueue queue;
		BuildRecovery recovery;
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
	 * idle and damage events to us). */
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
			reason = policyModel != nullptr && policyModel->Failed() ? "the policy could not evaluate the order" : none;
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
		if (policyModel->Failed()) {
			return -1;  // the nearest would be a target the player never chose
		}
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
			if (policyModel->Failed()) {
				return -1;
			}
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
			const policy::LookGrid* grid = LookGridOf(Kind(def));
			if (grid == nullptr) {
				reason = "the policy leaves no builder of this kind idle";
				return std::nullopt;
			}
			// looked at again when the samples ask again whether the player leaves it idle:
			// on their grid from the moment it went idle
			const int idleFrame = IdleSince(unit->GetId()).value_or(order.givenFrame);
			order.command = Command::WAIT;
			order.lookIdleSince = idleFrame;
			order.untilFrame = grid->NextLook(idleFrame, order.givenFrame);
			order.place = "left idle until frame " + std::to_string(order.untilFrame);
			return order;
		}
		if (answer == ORDER_LATER_ANSWER) {
			const auto later = orderLater.find(unit->GetId());
			if (later == orderLater.end()) {
				reason = "no time was drawn for the order";
				return std::nullopt;
			}
			order.command = Command::WAIT;
			order.lookIdleSince = later->second.idleSince;
			order.untilFrame = later->second.dueFrame;
			order.place = "ordered at frame " + std::to_string(order.untilFrame);
			return order;
		}
		// an area that cannot be given is drawn again, as any order that cannot
		if (const std::optional<float> radius = DrawAreaRadius(unit, answer)) {
			if (!PrepareAreaJob(unit, order, *radius, reason)) {
				return std::nullopt;
			}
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

	/* With area heads, whether the policy gives the job `answer` on an area,
	 * drawn with the area head's probability as the stop answer is, and the
	 * area's radius drawn from the radius head; none for a job on one target,
	 * another answer, or a builder that cannot move. */
	std::optional<float> DrawAreaRadius(CCircuitUnit* unit, const std::string& answer)
	{
		if (policyModel == nullptr || !policyModel->Network().HasAreaHeads() || !AreaCommand(answer)
			|| !unit->GetCircuitDef()->IsMobile()) {
			return std::nullopt;
		}
		const PolicyModel::Heads* heads = policyModel->HeadsFor(answer);
		if (heads == nullptr || std::uniform_real_distribution<float>(0.f, 1.f)(random) >= heads->area) {
			return std::nullopt;
		}
		const float radius = DrawRadius(
			heads->radius, policyModel->Network().AreaRadii(), std::uniform_real_distribution<float>(0.f, 1.f)(random));
		return radius > 0.f ? std::optional(radius) : std::nullopt;
	}

	/* A job on an area of `radius`: its middle is the place the policy's anchor
	 * and cell heads find most likely, as the samples hold an area job's place.
	 * The engine goes from target to target inside it by itself until none is
	 * left. False, with the reason, when the area holds no target the
	 * engine's area command would take (JobTargetsAround, searched with the
	 * area's own middle and radius, as the samples bound an area by nothing
	 * else): the engine would end it at once. */
	bool PrepareAreaJob(CCircuitUnit* unit, OwnOrder& order, float radius, std::string& reason)
	{
		const PolicyModel::Heads* heads = policyModel->HeadsFor(order.answer);
		const std::vector<RankedPlace> ranked = heads == nullptr ? std::vector<RankedPlace>() : RankPlaces(*heads);
		if (policyModel->Failed()) {
			reason = "the policy could not evaluate the area's place";
			return false;
		}
		if (ranked.empty()) {
			reason = "the policy has no place for the area";
			return false;
		}
		const RankedPlace& middle = ranked.front();
		const float x = std::clamp(middle.x, 0.f, static_cast<float>(circuit::CTerrainManager::GetTerrainWidth()));
		const float z = std::clamp(middle.z, 0.f, static_cast<float>(circuit::CTerrainManager::GetTerrainHeight()));
		std::vector<Candidate> candidates;
		std::vector<Command> commands;
		const springai::AIFloat3 around(x, circuit->GetMap()->GetElevationAt(x, z), z);
		JobTargetsAround(unit, order.answer, around, radius, JobSearch::ENGINE_AREA, candidates, commands);
		if (candidates.empty()) {
			reason = "nothing to " + order.answer + " in the area";
			return false;
		}
		order.command = *AreaCommand(order.answer);
		order.x = x;
		order.z = z;
		order.areaRadius = radius;
		order.targetRadius = radius;  // at work anywhere in it (AtWork)
		order.pick = Pick::SITE;
		order.place = "an area of " + Number(radius) + " around " + middle.what;
		order.placed = PlaceFacts();
		order.placed.what = "area";
		order.placed.by = "policy_area";
		order.placed.probability = std::exp(middle.logProbability);
		return true;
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
		const int facing = Facing(center);
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float radius = built->GetRadius();
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId);
		};
		// its predicate is the same for every builder of this mobility class near here: remembered
		springai::AIFloat3 site = SiteSearch(built, mobileId, center, SITE_SEARCH_RADIUS, facing, predicate, true);
		std::string what = "a free site";
		if (!geom::is_valid(site) && !searchRefused) {
			site = SiteWhereItCanStand(built, mobileId, center, facing, predicate, what, true, SITE_SEARCH_RADIUS);
		}
		std::vector<Candidate> sites;
		if (geom::is_valid(site)) {
			Candidate candidate;
			candidate.x = site.x;
			candidate.z = site.z;
			candidate.what = what;
			candidate.kind = "site";
			sites.push_back(candidate);
		}
		if (!Take(order, request, Pick::SITE, sites, reason, "no site to build it near the builder")) {
			return false;
		}
		order.facing = facing;
		return true;
	}

	/* Where a structure `built` facing `facing` goes in the cell around `place`
	 * for the builder: the site BARb's site finder gives within CELL_SITE_RADIUS
	 * of it, inside the map, free for BARb and the engine with the gap BARb's
	 * block masks keep around it (sites planned by the bot's orders included),
	 * not overlapping a site another order of the bot or an earlier order of the
	 * batch plans, not refused lately for this order, and reachable safely.
	 * Invalid when there is none. */
	springai::AIFloat3 SiteInCell(CCircuitUnit* unit, CCircuitDef* built, const OwnOrder& order,
		const springai::AIFloat3& place, int facing)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float radius = built->GetRadius();
		if (place.x < 0.f || place.z < 0.f || place.x > terrain->GetTerrainWidth() || place.z > terrain->GetTerrainHeight()) {
			return -RgtVector;
		}
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return !RefusedNear(order, position.x, position.z, REFUSED_PLACE_RADIUS)
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId)
				&& !batchTaken.Overlaps(position.x, position.z, radius)
				&& terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance());
		};
		return SiteSearch(built, mobileId, place, CELL_SITE_RADIUS, facing, predicate, false);
	}

	/* The place of a structure the policy decides: its facing, then the cells it
	 * finds most likely around its most likely anchors, the first that can be
	 * built on; when none can, the site BARb's site finder gives near the most
	 * likely one. The places stay with the order, to place it again. */
	bool PolicyPlace(CCircuitUnit* unit, CCircuitDef* built, OwnOrder& order, std::string& reason)
	{
		const PolicyModel::Heads* heads = policyModel->HeadsFor(order.answer);
		if (heads == nullptr) {
			reason = policyModel->Failed() ? "the policy could not evaluate the heads" : "an answer the policy does not have";
			return false;
		}
		order.facing = static_cast<int>(std::ranges::max_element(heads->facing) - heads->facing.begin());
		order.ranked = RankPlaces(*heads);
		if (policyModel->Failed()) {
			reason = "the policy could not evaluate the cells";
			return false;
		}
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
		int tried = 0;
		for (std::size_t rank = 0; rank < order.ranked.size() && tried < PLACES_TRIED; ++rank) {
			const RankedPlace& place = order.ranked[rank];
			springai::AIFloat3 at(place.x, 0.f, place.z);
			if (RefusedNear(order, place.x, place.z, REFUSED_PLACE_RADIUS)) {
				continue;
			}
			++tried;
			const springai::AIFloat3 site = SiteInCell(unit, built, order, at, order.facing);
			if (!geom::is_valid(site)) {
				continue;
			}
			order.pick = Pick::SITE;
			order.x = site.x;
			order.z = site.z;
			order.place = "a cell near " + place.what + " at " + std::to_string(static_cast<int>(place.x)) + " "
				+ std::to_string(static_cast<int>(place.z)) + ", the policy's place " + std::to_string(rank + 1)
				+ ", p " + Rounded(std::exp(place.logProbability));
			order.placed = PlaceFacts();
			order.placed.what = "site";
			order.placed.by = "policy_cell";
			order.placed.rank = static_cast<int>(rank) + 1;
			order.placed.probability = std::exp(place.logProbability);
			order.placed.cells = tried - 1;
			return true;
		}
		const RankedPlace& best = order.ranked.front();
		springai::AIFloat3 center(best.x, 0.f, best.z);
		circuit::CTerrainManager::CorrectPosition(center);
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const float radius = built->GetRadius();
		const int unitId = unit->GetId();
		const int mobileId = unit->GetCircuitDef()->GetMobileId();
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId)
				&& !batchTaken.Overlaps(position.x, position.z, radius)
				&& !RefusedNear(order, position.x, position.z, REFUSED_PLACE_RADIUS);
		};
		// places refused for this order and sites its batch took make the result its own
		const bool shared = order.refused.empty() && batchTaken.sites.empty() && batchTaken.ids.empty();
		springai::AIFloat3 site = SiteSearch(built, mobileId, center, POLICY_SITE_RADIUS, order.facing, predicate, shared);
		std::string where = "near the policy's place";
		if (!geom::is_valid(site) && !searchRefused) {
			// nothing near it: a structure that floats or needs water, crowded
			// ground around the policy's place, or ground the builder cannot
			// reach safely; widen or search the nearest sector where it can stand
			site = SiteWhereItCanStand(built, mobileId, center, order.facing, predicate, where, shared, POLICY_SITE_RADIUS);
		}
		if (!geom::is_valid(site)) {
			reason = "no site to build it near the policy's place (" + std::to_string(tried) + " cells tried)";
			return false;
		}
		order.pick = Pick::SITE;
		order.x = site.x;
		order.z = site.z;
		order.place = "a free site at " + std::to_string(static_cast<int>(site.x)) + " "
			+ std::to_string(static_cast<int>(site.z)) + " " + where + ", after " + std::to_string(tried)
			+ " cells that cannot be built on";
		order.placed = PlaceFacts();
		order.placed.what = "site";
		order.placed.by = (where == "near the policy's place" || where == "further from the policy's place")
			? "site_near_policy"
			: "site_where_it_stands";
		order.placed.cells = tried;
		return true;
	}

	/* The centre of the sector of BARb's terrain nearest `place` where a
	 * structure `built` can stand (water for one that floats or needs water,
	 * the ground for the rest), with its distance; invalid when the map has
	 * none, or when `place` is in one: the searches around it have run. Read
	 * from the structure's own sectors, as CTerrainManager::GetClosestSector
	 * reads them, but never past an empty list, which BARb's GetBuildPosition
	 * dereferences. */
	springai::AIFloat3 NearestSectorToStand(CCircuitDef* built, const springai::AIFloat3& place, float& distance) const
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		const auto* type = terrain->GetImmobileTypeById(built->GetImmobileId());
		if (type == nullptr) {
			return -RgtVector;
		}
		const auto* nearest = NearestSector(type->sector, terrain->GetSectorIndex(place), place, distance);
		if (nearest == nullptr) {
			return -RgtVector;
		}
		return nearest->position;
	}

	/* A site for `built` where it can stand when no site was found near `place`
	 * (a shipyard's place on land, or crowded ground around the policy's place):
	 * when `place` is already in a sector where `built` can stand and only a
	 * narrower search (`searchedRadius < SITE_SEARCH_RADIUS`) has run, widen
	 * the search around `place` to SITE_SEARCH_RADIUS without repeating the
	 * inner ring. Otherwise, when the nearest sector where it can stand is
	 * within SITE_SEARCH_RADIUS, search around `place` out to that sector's
	 * reach; else search around that sector's centre. `what` says which.
	 * Invalid when there is none. */
	springai::AIFloat3 SiteWhereItCanStand(CCircuitDef* built, int mobileId, const springai::AIFloat3& place, int facing,
		circuit::CTerrainManager::TerrainPredicate& predicate, std::string& what, bool shared,
		float searchedRadius = SITE_SEARCH_RADIUS)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		if (terrain == nullptr) {
			return -RgtVector;
		}
		float distance = 0.f;
		const springai::AIFloat3 sector = NearestSectorToStand(built, place, distance);
		if (!geom::is_valid(sector)) {
			const auto* type = terrain->GetImmobileTypeById(built->GetImmobileId());
			if (!searchRefused && searchedRadius < SITE_SEARCH_RADIUS
				&& (type == nullptr || type->sector.contains(terrain->GetSectorIndex(place)))) {
				what = "further from the policy's place";
				return SiteSearch(built, mobileId, place, SITE_SEARCH_RADIUS, facing, predicate, shared,
					std::max(SEARCH_FIRST_RING, searchedRadius * 2.f));
			}
			return sector;
		}
		if (distance + POLICY_SITE_RADIUS <= SITE_SEARCH_RADIUS) {
			what = "the nearest site where it can stand, the place cannot hold it";
			return SiteSearch(built, mobileId, place, distance + POLICY_SITE_RADIUS, facing, predicate, shared);
		}
		springai::AIFloat3 center = sector;
		circuit::CTerrainManager::CorrectPosition(center);
		what = "a site in the nearest area where it can stand, " + std::to_string(static_cast<int>(distance))
			+ " from the place";
		return SiteSearch(built, mobileId, center, POLICY_SITE_RADIUS, facing, predicate, shared);
	}

	/* BARb's site finder within `radius` of `center`, every search of the
	 * library, run by RunSiteSearch: in rings charged to the budget of places,
	 * those within a distance a search for this builder mobility class from
	 * about here found nothing lately skipped, remembered when it finds nothing
	 * and is `shared` (its predicate has no term of one order or batch).
	 * Invalid when there is no site or the budget refuses a ring, which sets
	 * `searchRefused`. */
	springai::AIFloat3 SiteSearch(CCircuitDef* built, int mobileId, const springai::AIFloat3& center, float radius, int facing,
		circuit::CTerrainManager::TerrainPredicate& predicate, bool shared, float firstRing = SEARCH_FIRST_RING)
	{
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		springai::AIFloat3 site = -RgtVector;
		const SearchEnd end = RunSiteSearch(siteSearches, unplaceable, built->GetId(), mobileId, center.x, center.z, radius,
			firstRing, POLICY_SITE_RADIUS, shared, circuit->GetLastFrame(), [&](float ring) {
				const auto start = std::chrono::steady_clock::now();
				site = terrain->FindBuildSite(built, center, ring, facing, predicate);
				const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
				searchMilliseconds += took;
				if (geom::is_valid(site)) {
					return true;
				}
				emptyRingPlaces += PositionsWithin(ring);  // a ring that found nothing examined every place
				emptyRingMilliseconds += took;
				return false;
			});
		if (end == SearchEnd::REFUSED) {
			searchRefused = true;
		} else if (end == SearchEnd::REMEMBERED) {
			++searchesRemembered;
		}
		return end == SearchEnd::FOUND ? site : -RgtVector;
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
		int* ids = UnitIdsBuffer();
		const int count = std::min(engine->getFriendlyUnits(Id(), ids, MAX_TEAM_UNITS), MAX_TEAM_UNITS);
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
			const MapPlace place = PlaceOf(unitId, defId);
			StandingExtractor extractor;
			extractor.x = OnBuildGrid(place.x);
			extractor.z = OnBuildGrid(place.z);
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
			if (!terrain->CanBeBuiltAt(built, position)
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
		for (int index = 0; index < static_cast<int>(vents.size()); ++index) {
			const springai::AIFloat3& position = vents[index];
			if (claims.TakenByOther(Pick::SITE, index, unit->GetId()) || claims.IsRefused(Pick::SITE, index, frame)
				|| batchTaken.Has(Pick::SITE, index)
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
	 * structure within HELP_DISTANCE of the builder. None for a builder that
	 * cannot move. */
	std::vector<Candidate> UnderConstruction(CCircuitUnit* unit, CCircuitDef* built)
	{
		std::vector<Candidate> candidates;
		if (!unit->GetCircuitDef()->IsMobile()) {
			return candidates;
		}
		const int frame = circuit->GetLastFrame();
		const springai::AIFloat3& position = unit->GetPos(frame);
		const bool anywhere = !built->GetBuildOptions().empty() && !built->IsMobile();  // a factory
		for (const auto& [id, teamUnit] : circuit->GetTeamUnits()) {
			if (teamUnit == unit || teamUnit->GetCircuitDef() != built || !teamUnit->GetUnit()->IsBeingBuilt()) {
				continue;
			}
			const springai::AIFloat3& at = teamUnit->GetPos(frame);
			if (!anywhere && position.SqDistance2D(at) > HELP_DISTANCE * HELP_DISTANCE) {
				continue;
			}
			const MapPlace place = PlaceOf(id, built->GetId());  // its base, as the policy's entities place it
			Candidate candidate;
			candidate.id = id;
			candidate.x = place.x;
			candidate.z = place.z;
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
		const float radius = def->IsMobile() ? JOB_RADIUS : def->GetBuildDistance() * 0.9f;
		JobTargetsAround(unit, what, unit->GetPos(circuit->GetLastFrame()), radius, JobSearch::AROUND_BUILDER,
			candidates, commands);
	}

	/* How JobTargetsAround looks: around a builder, for the targets the policy
	 * points at, as JobTargets says; or in an area the player orders a job on,
	 * for the targets the engine's area command takes. */
	enum class JobSearch {
		AROUND_BUILDER,
		ENGINE_AREA,
	};

	/* The targets of the job `what` within `radius` of `position` that the unit
	 * can work on, as JobTargets finds them around the unit. In an area
	 * (JobSearch::ENGINE_AREA) a target is in it as Recoil's area commands
	 * find one (CQuadField::GetUnitsExact and GetFeaturesExact, not
	 * spherical): its horizontal distance at most `radius` plus its own
	 * radius; and a repair takes what the engine's area repair takes
	 * (AreaRepairTakes, OwnOrders.h). */
	void JobTargetsAround(CCircuitUnit* unit, const std::string& what, const springai::AIFloat3& position,
		float radius, JobSearch search, std::vector<Candidate>& candidates, std::vector<Command>& commands)
	{
		CCircuitDef* def = unit->GetCircuitDef();
		const bool mobile = def->IsMobile();
		const bool spherical = search == JobSearch::AROUND_BUILDER;
		const int frame = circuit->GetLastFrame();
		const float buildDistance = def->GetBuildDistance();
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		auto add = [&](int id, const springai::AIFloat3& at, const std::string& name, Command command) {
			const bool isFeature = command == Command::RECLAIM || command == Command::RESURRECT;
			if (batchTaken.Has(Pick::TARGET, id, isFeature)) {
				return;  // an earlier order of the batch works on it
			}
			// a unit where the export has it, as the policy's entities place it (PlaceOf): a
			// structure's base, not the middle of its body; `at` stays for reaching it
			const MapPlace place = isFeature ? MapPlace{at.x, at.z} : PlaceOf(id, Engine()->Unit_getDef(Id(), id));
			Candidate candidate;
			candidate.id = id;
			candidate.x = place.x;
			candidate.z = place.z;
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
			auto units = circuit->GetCallback()->GetFriendlyUnitsIn(position, radius, spherical);
			for (springai::Unit* candidate : units) {
				if (!IsAliveFriendly(candidate->GetUnitId(), frame, candidate->GetHealth(), dyingUnits)) {
					continue;
				}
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
				if (mobile && !terrain->CanReachAt(unit, at, buildDistance)) {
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
			auto units = circuit->GetCallback()->GetFriendlyUnitsIn(position, radius, spherical);
			for (springai::Unit* candidate : units) {
				// a unit whose death script runs, or an ally's nanoframe its factory cancelled
				if (!IsAliveFriendly(candidate->GetUnitId(), frame, candidate->GetHealth(), dyingUnits)) {
					continue;
				}
				auto [ally, isTeam] = circuit->GetTeamOrAllyUnit(candidate);
				if (ally == nullptr || ally->GetId() == unit->GetId()) {
					continue;
				}
				springai::AIFloat3 at = candidate->GetPos();
				// inside the map, as BARb's own callers keep every position they ask about:
				// an aircraft can be outside it, and BARb's terrain has no sector there
				circuit::CTerrainManager::CorrectPosition(at);
				if (mobile && !terrain->CanReachAt(unit, at, buildDistance)) {
					continue;
				}
				const std::string name = ally->GetCircuitDef()->GetDef()->GetName();
				const bool beingBuilt = candidate->IsBeingBuilt();
				if (what == "repair" && search == JobSearch::ENGINE_AREA) {
					// the move state as BARb sets it, from the unit definition: an AI is not told it
					const CCircuitDef* targetDef = ally->GetCircuitDef();
					const AreaRepairTarget target{
						.damaged = candidate->GetHealth() < candidate->GetMaxHealth(),
						.beingBuilt = beingBuilt,
						.team = isTeam,
						.hasMoveDef = targetDef->IsMobile() && !targetDef->IsAbleToFly(),
					};
					if (AreaRepairTakes(def->IsAbleToRepair(), def->IsAbleToAssist(),
							static_cast<MoveState>(def->GetMoveState()), target)) {
						add(ally->GetId(), at, name, Command::REPAIR);
					}
				} else if (what == "repair" && !beingBuilt && candidate->GetHealth() < candidate->GetMaxHealth()) {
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
		std::vector<springai::Feature*> features = callback->GetFeaturesIn(position, radius, spherical);
		springai::Resource* metalResource = circuit->GetEconomyManager()->GetMetalRes();
		springai::Resource* energyResource = circuit->GetEconomyManager()->GetEnergyRes();
		for (springai::Feature* feature : features) {
			const int id = feature->GetFeatureId();
			springai::AIFloat3 at = feature->GetPosition();
			circuit::CTerrainManager::CorrectPosition(at);
			if (claims.TakenByOther(Pick::TARGET, id, unit->GetId()) || claims.IsRefused(Pick::TARGET, id, frame)
				|| (mobile && !terrain->CanReachAtSafe2(unit, at, buildDistance))) {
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

	/* The order becomes ours, with the orders of its batch queued after it: its
	 * task, their places and targets taken, the log lines. */
	IUnitTask* Give(CCircuitUnit* unit, const OwnOrder& order, const std::vector<OwnOrder>& batch = {})
	{
		auto* task = new OwnOrderTask(unit->GetManager(), this);  // its first reference is ours
		Given& given = orders[order.unitId];
		given = {order, task, -1, batch, 0, {}};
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
		return task;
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
		if (order.areaRadius > 0.f) {
			event.Num("radius", order.areaRadius);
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
		} else if ((order.command == Command::RECLAIM || order.command == Command::RESURRECT) && order.targetId >= 0) {
			claims.Take(Pick::TARGET, order.targetId, order.unitId);  // an area takes no one feature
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
		if (order.areaRadius > 0.f) {
			return SendArea(engineUnit, order, at, options);
		}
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

	/* A job on an area: the engine's area command of the job, which the wrapper
	 * has for reclaim and resurrect; a repair on an area is the repair command
	 * with a place and a radius, as a player's drag gives it. */
	bool SendArea(springai::Unit* engineUnit, const OwnOrder& order, const springai::AIFloat3& at, short options)
	{
		switch (order.command) {
			case Command::RECLAIM:
				engineUnit->ReclaimInArea(at, order.areaRadius, options, INT_MAX);
				return true;
			case Command::RESURRECT:
				engineUnit->ResurrectInArea(at, order.areaRadius, options, INT_MAX);
				return true;
			case Command::REPAIR:
				engineUnit->ExecuteCustomCommand(CMD_REPAIR_ID, {at.x, at.y, at.z, order.areaRadius}, options, INT_MAX);
				return true;
			case Command::BUILD:
			case Command::HELP_BUILD:
			case Command::RECLAIM_UNIT:
			case Command::GUARD:
			case Command::FIGHT:
			case Command::WAIT:
				break;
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
			if (built != nullptr && policyModel != nullptr && !order.ranked.empty()) {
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

	/* Whether (x, z) is within working reach of the order or of an order of its
	 * batch. Recoil's builder range is `buildDistance + buildeeRadius` (the
	 * structure, unit or feature's model radius), plus REACH_MARGIN for 2D/3D
	 * elevation and turning slack. */
	bool AtWork(const Given& given, int frame, float x, float z, float buildDistance) const
	{
		const auto isNear = [&](const OwnOrder& order) {
			float targetX = order.x;
			float targetZ = order.z;
			float targetRadius = order.targetRadius;
			if (order.command == Command::BUILD) {
				if (order.startedUnit >= 0) {
					const SSkirmishAICallback* engine = Engine();
					if (engine != nullptr && engine->Unit_getDef(Id(), order.startedUnit) > 0
						&& engine->Unit_isBeingBuilt(Id(), order.startedUnit)) {
						LiveUnitTarget(order.startedUnit, frame, targetX, targetZ, targetRadius);
					}
				}
			} else if (order.command == Command::HELP_BUILD || order.command == Command::REPAIR
				|| order.command == Command::GUARD || order.command == Command::RECLAIM_UNIT) {
				LiveUnitTarget(order.targetId, frame, targetX, targetZ, targetRadius);
			}
			return WithinWorkReach(x, z, targetX, targetZ, buildDistance, targetRadius, REACH_MARGIN);
		};
		return isNear(given.order) || std::ranges::any_of(given.batch, isNear);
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
		const OwnOrder order = found->second.order;
		IUnitTask* task = found->second.task;
		endedTask = task;
		endedUnits = ReactionUnits(order, found->second.batch, end, finishedSites);
		std::erase_if(startedBy, [&](const auto& entry) { return entry.second.builderId == order.unitId; });
		orders.erase(found);
		FreeClaims(order.unitId);
		const int frame = circuit->GetLastFrame();
		const int lasted = frame - order.givenFrame;
		const bool done = end == End::DONE
			|| ((end == End::TIMED_OUT || end == End::NOT_NEEDED) && order.command == Command::GUARD);
		if (order.command != Command::WAIT) {
			UnitOf(Event(events::Kind::order_ended), order.unitId)
				.Str("answer", order.answer)
				.Str("end", events::Code(EndName(end)))
				.Int("lasted", lasted);
			if (end == End::NOTHING_STARTED
				&& (order.command == Command::RECLAIM || order.command == Command::RESURRECT) && order.targetId >= 0) {
				claims.Refused(Pick::TARGET, order.targetId, frame);  // its commands could not be sent
			}
			if (!Gone(end) && end != End::RETREATED && end != End::INTERRUPTED && order.command != Command::FIGHT
				&& EndedAtOnce(order.answer, done, lasted)) {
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

	/* Continue following construction after arrival. A MOVE can replace the
	 * rest of a Shift batch long after its first structure finished. */
	void FollowCommands(int frame)
	{
		for (auto& [unitId, given] : orders) {
			if (given.order.command == Command::WAIT || given.queue.interrupted) {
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

	/* Every frame, the looks due at builders left idle (LookAgain). Once a
	 * second: guards and waits that have lasted, builders stuck, and
	 * orders whose builder has nothing to do although no idle event said so
	 * (the engine dropped the command, or the game denied it and it never
	 * showed: IsLost). */
	void Watch(int frame)
	{
		for (IUnitTask* task : released) {
			task->Release();
		}
		released.clear();
		LookAgain(frame);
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
			OwnOrder& order = given.order;
			if (given.endAt >= 0) {
				ending.emplace_back(unit, End::NOTHING_STARTED);
				continue;
			}
			if (IsWaitForLook(order)) {
				continue;  // looked at again on the grid, every frame (LookAgain)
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
			const bool waits = ended != orders.end() && ended->second.order.command == Command::WAIT;
			const int finished = end == End::STUCK && ended != orders.end() ? Progress(ended->second).finished : 0;
			if (!waits && (end == End::STUCK || end == End::TIMED_OUT || end == End::NOT_NEEDED)) {
				unit->GetUnit()->Stop(0, INT_MAX);  // a wait has no command to stop
			}
			EndOrder(unit, end, finished);
		}
	}

	/* Builders waiting for a look that is due, in the frame it is due: their
	 * wait ends, and the player decides for them when BARb's managers next
	 * update their idle units, every 8 frames. At most
	 * STAY_LOOKS_PER_FRAME a frame, those due longest first (FirstLooks); a look
	 * that limit holds to a later frame is counted. */
	void LookAgain(int frame)
	{
		std::vector<DueLook> due;
		for (const auto& [unitId, given] : orders) {
			if (!IsWaitForLook(given.order) || frame < given.order.untilFrame || given.endAt >= 0) {
				continue;
			}
			const CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit != nullptr && unit->GetTask() == given.task) {
				due.push_back({given.order.untilFrame, unitId});
			}
		}
		for (int unitId : FirstLooks(std::move(due), STAY_LOOKS_PER_FRAME)) {
			const OwnOrder& wait = orders.at(unitId).order;
			const LookTimer timer = {.idleSince = wait.lookIdleSince, .dueFrame = wait.untilFrame};
			if (timer.DueFor(IdleSince(unitId))) {
				++looks;
				if (frame > timer.dueFrame) {
					++looksHeld;
				}
				lookScheduled[unitId] = timer;
			}
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			EndOrder(unit, End::TIMED_OUT);
			// BARb's idle task asks for a unit's next task only BARB_IDLE_HOLD_FRAMES after
			// its last one ended, against the engine's idle event a task's commands leave
			// behind. A wait gives no command, so the unit is taken at the idle task's next
			// update. It is not decided for here: this runs before the AI handles the
			// frame, on the state of the frame before.
			if (unit->GetTask() != nullptr && unit->GetTask()->GetType() == IUnitTask::Type::IDLE) {
				unit->SetTaskFrame(frame - BARB_IDLE_HOLD_FRAMES);
			}
		}
	}

	/* What the player does at a look at the builder of the last decision, for
	 * a policy that decides "leave it" apart from the order: stay_idle when it
	 * leaves it as it is, order_later when it orders it later within the
	 * interval to the next look, "" when it decides the order now. "Leave it"
	 * is drawn with the policy's probability, before the order and once for the
	 * batch, as the samples ask it of the builders they leave idle
	 * (CanLeaveIdle), and only once a look of theirs is due: the first comes
	 * `first_frames` after the builder went idle, and a player who gets to it
	 * sooner orders it without being asked. The player gets to the first look
	 * no sooner than the reaction delay lets them notice the builder
	 * (reaction.as), so the policy reads how long it has stood idle then
	 * (builder_idle_seconds); the later looks are on the grid (LookAgain).
	 *
	 * When the player orders at a look, the time of the order is drawn from the
	 * players' times after that look (policy::OrderTimes), counted from the
	 * frame the look was due; a time still to come is waited for, and then the
	 * order is decided with the state as it is then, without asking "leave it"
	 * again. The look event says what became of each look; the decision event
	 * says so when the player leaves the builder, and Choose's event carries the
	 * probability when it does not. */
	std::string AnswerAtLook(CCircuitDef* def)
	{
		lastLeave = std::nullopt;
		const IdleBuilder& builder = last.builder;
		const std::optional<int> scheduled = NoteLookLag(builder);
		if (policyModel == nullptr || !policyModel->Network().HasLeaveOutput() || !CanLeaveIdle(def, builder.kind)) {
			return "";
		}
		const std::optional<int> idleSince = IdleSince(builder.unitId);
		if (!idleSince || TakeOrderLater(builder)) {
			return "";
		}
		const policy::LookGrid& grid = *LookGridOf(builder.kind);
		const int since = *idleSince;
		const int look = grid.LookIndex(since, scheduled.value_or(builder.frame));
		if (look < 0) {
			return "";
		}
		lastLeave = policyModel->Leave();
		if (!lastLeave) {
			return "";
		}
		const int lookFrame = grid.LookFrame(since, look);
		events::Event lookEvent(Id(), circuit->GetTeamId(), builder.frame, events::Kind::look);
		Unit(lookEvent, builder).Int("look", look).Int("since", since).Int("idle", lookFrame - since);
		if (scheduled) {
			lookEvent.Int("lag", builder.frame - *scheduled);
		} else {
			lookEvent.Null("lag");
		}
		if (std::uniform_real_distribution<float>(0.f, 1.f)(random) >= *lastLeave) {
			const double chance = std::uniform_real_distribution<double>(0, 1)(random);
			const int orderFrame = lookFrame + policyModel->Network().OrderTimesOf(builder.kind).Draw(look, chance);
			const bool later = orderFrame > builder.frame;
			lookEvent.Str("then", later ? "later" : "order")
				.Int("until", std::max(orderFrame, builder.frame))
				.Num("leave", *lastLeave);
			if (!later) {
				return "";
			}
			orderLater[builder.unitId] = {.idleSince = since, .dueFrame = orderFrame};
			return ORDER_LATER_ANSWER;
		}
		lookEvent.Str("then", "left").Int("until", grid.NextLook(since, builder.frame)).Num("leave", *lastLeave);
		lastOutcome = Outcome::CHOSEN;
		++outcomes[static_cast<int>(Outcome::CHOSEN)];
		events::Event event(Id(), circuit->GetTeamId(), builder.frame, events::Kind::decision);
		Unit(event, builder)
			.Num("x", builder.x)
			.Num("z", builder.z)
			.Bool("again", false)
			.Str("outcome", events::Code(OutcomeName(Outcome::CHOSEN)))
			.Str("answer", STAY_IDLE_ANSWER)
			.Num("p", *lastLeave)
			.Num("leave", *lastLeave);
		return STAY_IDLE_ANSWER;
	}

	/* Whether the player decided at a look of the builder's idle stretch to
	 * order it at this moment (AnswerAtLook), which is then asked no more. */
	bool TakeOrderLater(const IdleBuilder& builder)
	{
		const auto later = orderLater.extract(builder.unitId);
		return !later.empty() && later.mapped().DueFor(IdleSince(builder.unitId));
	}

	/* A look at a builder waiting for one was due at a frame (LookAgain): how
	 * long after it the player decides, BARb's idle units taking a few frames to
	 * come back to us, counted for the decision times. Returns the frame it was
	 * due, none for a decision no look of ours was due at. */
	std::optional<int> NoteLookLag(const IdleBuilder& builder)
	{
		const auto scheduled = lookScheduled.extract(builder.unitId);
		if (scheduled.empty()) {
			return std::nullopt;
		}
		const auto due = scheduled.mapped().DueFor(IdleSince(builder.unitId));
		if (!due) {
			return std::nullopt;
		}
		const int lag = builder.frame - *due;
		++lookLags;
		lookLagFrames += lag;
		lookLagMaxFrames = std::max(lookLagMaxFrames, lag);
		return due;
	}

	/* The frame the builder's idle stretch began, as the samples begin it; none
	 * when it is not idle. */
	std::optional<int> IdleSince(int unitId) const { return idleStretches.Since(unitId); }

	/* Whether a look of the samples at the builder is due: they ask whether the
	 * player leaves a builder idle only on its kind's grid (LookGrid),
	 * whether a policy decides it apart from the order (AnswerAtLook) or as one
	 * of its answers (Choose, FallBack). */
	bool StayLookDue(const IdleBuilder& builder) const
	{
		const policy::LookGrid* grid = LookGridOf(builder.kind);
		const std::optional<int> since = IdleSince(builder.unitId);
		return grid != nullptr && since && grid->Asks(*since, builder.frame);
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
		const Choice choice = reason8::Choose(answers, [&](const std::string& answer) {
				// the samples leave a builder idle only as a batch's first and only order
				if (answer == STAY_IDLE_ANSWER && (position > 1 || !StayLookDue(builder))) {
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
			if (lastLeave) {
				event.Num("leave", *lastLeave);  // the player did not leave it, at this probability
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
		LoadStructureMiddles(folder);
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

	void LoadStructureMiddles(const std::string& folder)
	{
		std::ifstream file(folder + "/" + STRUCTURE_MIDDLES_FILE);
		if (!file.is_open()) {
			Log(std::string("no ") + STRUCTURE_MIDDLES_FILE + ": structures stand where the engine gives their middle");
			Event(events::Kind::notice)
				.Str("code", "no_structure_middles")
				.Str("text", std::string("no ") + STRUCTURE_MIDDLES_FILE);
			return;
		}
		const int units = structureMiddles.Load(file);
		Log(std::string("structures stand on their bases, from ") + STRUCTURE_MIDDLES_FILE + ": "
			+ std::to_string(units) + " unit types off their middle");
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

	/* The idle stretches the policy's samples have (IdleStretches.h), apart
	 * from the idle of the decision table's inputs (`idle`, which a player's
	 * order ends), looked at every frame. A factory's begins as
	 * NoteFactoryIdle and its idle event say; only a mobile builder's begins
	 * from its emptied queue. */
	void FollowIdleStretches(int frame)
	{
		lookedThisFrame.clear();
		for (const auto& [unitId, unit] : circuit->GetTeamUnits()) {
			if (EmptyingBeginsStretch(unit)) {
				idleStretches.QueueSeen(unitId, frame, ExportedLength(unitId), true);
				lookedThisFrame.insert(unitId);
			}
		}
		for (int unitId : idleStretches.Units()) {
			if (lookedThisFrame.contains(unitId)) {
				continue;
			}
			if (circuit->GetTeamUnit(unitId) == nullptr) {
				idleStretches.Gone(unitId);
				exportedQueues.Gone(unitId);
				continue;
			}
			idleStretches.QueueSeen(unitId, frame, ExportedLength(unitId), false);
		}
		exportedQueues.Read();
	}

	/* Whether the unit is a mobile builder whose emptied queue begins an idle
	 * stretch in the samples. */
	static bool EmptyingBeginsStretch(CCircuitUnit* unit)
	{
		CCircuitDef* def = unit == nullptr ? nullptr : unit->GetCircuitDef();
		return def != nullptr && def->IsMobile() && IdleCounted(def, Kind(def));
	}

	bool EmptyingBeginsStretch(int unitId) { return EmptyingBeginsStretch(circuit->GetTeamUnit(unitId)); }

	/* Recoil assigns the new unit's orders before reporting the factory's
	 * build command done, even when the factory has another build queued. */
	void NoteFactoryOrders(int factoryId)
	{
		const SSkirmishAICallback* engine = Engine();
		const auto started = lastStarted.find(factoryId);
		if (engine == nullptr || started == lastStarted.end() || started->second < 0 || !IsFactory(factoryId)) {
			return;
		}
		const int unitId = started->second;
		if (EmptyingBeginsStretch(unitId) && engine->Unit_getCurrentCommands(Id(), unitId) > 0) {
			idleStretches.FactoryOrdersSeen(unitId, engine->Game_getCurrentFrame(Id()));
		}
	}

	/* A unit was finished: the samples have a factory idle from the frame it is
	 * finished, or finishes a unit with nothing more queued (factory_state.py).
	 * The engine tells a factory idle a frame after its last unit is finished,
	 * and not when it is finished itself. */
	void NoteFactoryIdle(int unitId)
	{
		const SSkirmishAICallback* engine = Engine();
		if (engine == nullptr) {
			return;
		}
		const int frame = engine->Game_getCurrentFrame(Id());
		for (const auto& [builderId, started] : lastStarted) {
			if (started == unitId && IsFactory(builderId)) {
				unitFinishedAt[builderId] = frame;
				idleStretches.LeftFactory(unitId, frame);
			}
		}
		if (!IsFactory(unitId) || engine->Unit_getTeam(Id(), unitId) != circuit->GetTeamId()
			|| engine->Unit_getCurrentCommands(Id(), unitId) > 0) {
			return;
		}
		idleStretches.Began(unitId, frame);
	}

	bool IsFactory(int unitId)
	{
		const int defId = Engine()->Unit_getDef(Id(), unitId);
		return defId >= 0 && FactsOf(defId).kind == FACTORY;
	}

	/* The frame an idle event at `frame` starts the unit's idle from, as the
	 * samples have it: for a factory, the frame before when it finished its
	 * last unit then. A unit the factory gave orders in this frame begins a frame
	 * later (IdleStretches::FactoryOrdersSeen). */
	int IdleFrom(int unitId, int frame) const
	{
		const auto finished = unitFinishedAt.find(unitId);
		if (finished != unitFinishedAt.end() && finished->second == frame - 1) {
			return finished->second;
		}
		return frame;
	}

	/* The unit's queue length as the samples count it (ExportedQueues), kept
	 * for the next look. */
	int ExportedLength(int unitId) { return exportedQueues.Seen(unitId, LookAtQueue(unitId)); }

	/* The unit's queue now: its commands, how many of them the engine queued
	 * itself, its first and last, and the player's latest commands to it. */
	QueueLook LookAtQueue(int unitId)
	{
		const SSkirmishAICallback* engine = Engine();
		QueueLook look;
		look.frame = engine->Game_getCurrentFrame(Id());
		look.count = engine->Unit_getCurrentCommands(Id(), unitId);
		look.engines = EngineCommands(look.count, [&](int index) {
			return engine->Unit_CurrentCommand_getOptions(Id(), unitId, index);
		});
		if (look.count > 0) {
			look.front = engine->Unit_CurrentCommand_getId(Id(), unitId, 0);
			look.back = engine->Unit_CurrentCommand_getId(Id(), unitId, look.count - 1);
			look.frontTag = engine->Unit_CurrentCommand_getTag(Id(), unitId, 0);
			look.backTag = engine->Unit_CurrentCommand_getTag(Id(), unitId, look.count - 1);
		}
		look.sent = GovernorSentCommands(Id(), unitId);
		look.everyFill = IsFactory(unitId);
		return look;
	}

	/* The unit got an order at `frame`: no longer idle for the inputs. */
	void Busy(int unitId, int frame)
	{
		const auto unit = idle.find(unitId);
		if (unit != idle.end() && unit->second.busyFrom < 0) {
			unit->second.busyFrom = frame;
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
		return unit != idle.end() && unit->second.since < frame
			&& (unit->second.busyFrom < 0 || unit->second.busyFrom >= frame);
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

	int* UnitIdsBuffer() const
	{
		if (unitIdsBuffer.size() < static_cast<std::size_t>(MAX_TEAM_UNITS)) {
			unitIdsBuffer.resize(MAX_TEAM_UNITS);
		}
		return unitIdsBuffer.data();
	}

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
		facts.buildPower = engine->UnitDef_getBuildSpeed(Id(), defId);
		CCircuitDef* def = circuit->GetCircuitDef(defId);
		facts.kind = def == nullptr ? OTHER_BUILDER : Kind(def);
		facts.metalCost = def == nullptr ? 0.f : def->GetCostM();
		if (!facts.moves) {
			facts.middle = structureMiddles.Of(facts.name);
		}
		if (policyNetwork) {
			facts.policyType = policyNetwork->TypeIndex(facts.name);
			facts.isExtractor = extractorNames.contains(facts.name);
		}
		return unitFacts.emplace(defId, facts).first->second;
	}

	/* BAR marks units neutral during early construction, aircraft on the pad
	 * and aircraft crashing. Recoil excludes them from both the friendly and
	 * enemy lists. Replay map counts follow ownership until destruction.
	 * Include the separate sensor list only here, never as order targets. */
	void AppendNeutralMapUnits(std::vector<GlobalAwarenessUnit>& units, int stateFrame)
	{
		const SSkirmishAICallback* engine = Engine();
		int* ids = UnitIdsBuffer();
		const int count = std::min(engine->getNeutralUnits(Id(), ids, MAX_TEAM_UNITS), MAX_TEAM_UNITS);
		const int team = circuit->GetTeamId();
		const int allyTeam = engine->Game_getMyAllyTeam(Id());
		const int gaia = engine->Game_getTeams(Id()) - 1;  // BAR appends Gaia after the playing teams
		for (int index = 0; index < count; ++index) {
			const int id = ids[index];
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

	/* Every input of the model for the builder the order is for, as the decision
	 * table defines it (docs/reference/context-dataset.md, "The inputs"). */
	Inputs GatherInputs(const IdleBuilder& builder)
	{
		const SSkirmishAICallback* engine = Engine();
		Inputs inputs;
		int* units = UnitIdsBuffer();
		const int count = std::min(engine->getTeamUnits(Id(), units, MAX_TEAM_UNITS), MAX_TEAM_UNITS);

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
		SetBuilderIdle(inputs, builder);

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

	/* Whether the builder stands idle at the state frame, the frame before the
	 * decision's, and for how many seconds, as the samples have them
	 * (idle_scalars.sql), for the builders the samples count idle: its idle
	 * stretch (FollowIdleStretches). */
	void SetBuilderIdle(Inputs& inputs, const IdleBuilder& builder)
	{
		const std::optional<int> since = IdleSince(builder.unitId);
		CCircuitDef* def = circuit->GetCircuitDef(builder.unit.c_str());
		const bool counted = def != nullptr && IdleCounted(def, builder.kind);
		const bool isIdle = counted && since && *since < builder.frame
			&& exportedQueues.Of(builder.unitId, LookAtQueue(builder.unitId)) == 0;
		inputs.Set("builder_idle", isIdle ? 1 : 0);
		inputs.Set("builder_idle_seconds", isIdle ? (builder.frame - 1 - *since) / 30.0 : 0.0);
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
		int* ids = UnitIdsBuffer();
		const int count = std::min(engine->getFriendlyUnits(Id(), ids, MAX_TEAM_UNITS), MAX_TEAM_UNITS);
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
			const MapPlace place = PlaceOf(id, defId);
			unit.x = place.x;
			unit.z = place.z;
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
		int* ids = UnitIdsBuffer();
		const int listed = withRadar ? engine->getEnemyUnitsInRadarAndLos(Id(), ids, MAX_TEAM_UNITS)
		                             : engine->getEnemyUnits(Id(), ids, MAX_TEAM_UNITS);
		const int count = std::min(listed, MAX_TEAM_UNITS);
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
			const MapPlace place = PlaceOf(id, inSight ? defId : -1);
			unit.x = place.x;
			unit.z = place.z;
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
		int* ids = UnitIdsBuffer();
		std::unordered_set<int> listed;
		std::unordered_set<int> present;
		std::unordered_set<int> enemiesInSight;
		for (const bool enemy : {false, true}) {
			const int count = std::min(enemy ? engine->getEnemyUnitsInRadarAndLos(Id(), ids, MAX_TEAM_UNITS)
			                                 : engine->getFriendlyUnits(Id(), ids, MAX_TEAM_UNITS),
				MAX_TEAM_UNITS);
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
				const MapPlace place = PlaceOf(id, inSight ? defId : -1);
				present.insert(id);
				if (!inSight || defId < 0) {
					if (whole) {
						seen.Line(id, frame, place.x, place.z);  // on radar only: where, no health
					}
					continue;
				}
				if (enemy) {
					enemiesInSight.insert(id);
					if (FactsOf(defId).isExtractor) {
						enemyExtractors.Seen(id, place.x, place.z);
					} else {
						enemyExtractors.Forget(id);
					}
				} else {
					enemyExtractors.Forget(id);
				}
				const bool beingBuilt = engine->Unit_isBeingBuilt(Id(), id);
				if (!FactsOf(defId).moves && !beingBuilt) {
					if (EachSecond()) {
						seen.Position(id, frame, place.x, place.z, HealthPercent(id, health));
					}
					continue;  // finished structures are in no snapshot
				}
				if (!whole) {
					if (!beingBuilt) {
						seen.Position(id, frame, place.x, place.z, HealthPercent(id, health));
					}
					continue;
				}
				const float progress = beingBuilt ? engine->Unit_getBuildProgress(Id(), id) : 1.f;
				seen.Snapshot(id, frame, place.x, place.z, HealthPercent(id, health),
					static_cast<int>(std::floor(100.f * std::max(progress, 0.f))));
			}
		}
		enemyExtractors.PresentInSight(enemiesInSight, frame);
		if (whole) {
			seen.Retain(present);  // a position line forgets none: the next snapshot does
			if (hasMapAwareness && dyingUnits.Size() > 0) {
				// Keep destruction markers while a neutral death script is still listed.
				const int count = std::min(engine->getNeutralUnits(Id(), ids, MAX_TEAM_UNITS), MAX_TEAM_UNITS);
				if (count > 0) {
					listed.insert(ids, ids + count);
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
		const MapPlace place = PlaceOf(unitId, Engine()->Unit_getDef(Id(), unitId));
		seen.Line(unitId, frame, place.x, place.z);
	}

	/* Where a unit stands as the export writes it: the base of a structure in
	 * sight, the middle the engine gives for any other (StructureMiddles.h). */
	MapPlace PlaceOf(int unitId, int defId)
	{
		const SSkirmishAICallback* engine = Engine();
		float position[3];
		engine->Unit_getPos(Id(), unitId, position);
		const MapPlace middle{position[0], position[2]};
		if (defId < 0) {
			return middle;  // on radar only: the engine tells neither type nor facing
		}
		const UnitFacts& facts = FactsOf(defId);
		if (facts.moves) {
			return middle;
		}
		const int facing = engine->Unit_getBuildingFacing(Id(), unitId);
		return facing < 0 ? middle : BaseOf(middle, facts.middle, facing);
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
			// a policy that decides "leave it" apart from the order never gives it as an order
			return CanLeaveIdle(def, kind) && !policyModel->Network().HasLeaveOutput();
		}
		if (IsJob(answer)) {
			if (kind == FACTORY) {
				return false;
			}
			if (answer == "assist") return def->IsAbleToAssist();
			if (answer == "reclaim") return def->IsAbleToReclaim();
			if (answer == RECLAIM_UNIT_ANSWER) {
				// as the samples' mask: every builder but a factory that reclaims,
				// construction turrets most of all (reason8.policy.samples.make_inputs)
				return policyModel != nullptr && def->IsAbleToReclaim();
			}
			if (answer == "repair") return def->IsAbleToRepair();
			return def->IsAbleToResurrect();
		}
		CCircuitDef* built = circuit->GetCircuitDef(answer.c_str());
		return built != nullptr && def->CanBuild(built) && CanStandOnMap(built);
	}

	/* Whether the player may leave the builder as it is: one the samples count
	 * idle (IdleCounted), when the policy file says when to look at it again. */
	bool CanLeaveIdle(const CCircuitDef* def, const std::string& kind) const
	{
		return LookGridOf(kind) && IdleCounted(def, kind);
	}

	/* The builders the samples count idle and ask whether the player leaves them
	 * so: factories, commanders, construction builders and resurrection bots
	 * (reason8.policy.memory_views_sql.IDLE_KINDS). */
	static bool IdleCounted(const CCircuitDef* def, const std::string& kind)
	{
		return kind == FACTORY || kind == COMMANDER || kind == CONSTRUCTION || def->IsAbleToResurrect();
	}

	/* When a builder of `kind` the policy leaves idle is looked at again; none
	 * when the policy leaves none of that kind idle (a tower, or a mobile
	 * builder under a file of format 1). */
	const policy::LookGrid* LookGridOf(const std::string& kind) const
	{
		if (policyModel == nullptr || kind == TOWER) {
			return nullptr;
		}
		const PolicyNetwork& network = policyModel->Network();
		if (kind == FACTORY) {
			return &network.FactoryLooks();
		}
		const std::optional<policy::LookGrid>& mobile = network.MobileLooks();
		return mobile ? &*mobile : nullptr;
	}

	struct Idle {
		int since;      // the frame of its idle event
		int busyFrom;   // the frame of the first order since, -1 for none
	};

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

	// the orders of ours (ADR 0008)
	std::unique_ptr<PlacesAndTargets> places = std::make_unique<NearestCandidate>();
	FactoryCounts factoryCounts;  // how many units a factory order makes
	StructureMiddles structureMiddles;  // where structures stand off their bases
	PlannedSites<CCircuitDef*> plannedSites;  // by unit: the sites its orders marked on BARb's blocking map
	IUnitTask* endedTask = nullptr;  // the task of the order that ended last, and its units
	int endedUnits = 1;
	Claims claims;  // metal spots, sites and features taken or refused
	std::unordered_map<int, Given> orders;  // by unit: the order it is on
	int leaving = -1;  // the unit the engine is moving to another team, until BARb ends its task
	std::vector<IUnitTask*> released;  // tasks of ended orders, our reference released next frame
	std::vector<std::pair<float, float>> usualSpots;  // the usual metal spots of the AI's position, in order
	Outcome lastOutcome = Outcome::NO_ANSWERS;
	std::optional<float> lastLeave;  // the last decision's probability of "leave it", when asked
	std::unordered_map<int, LookTimer> lookScheduled;  // by builder left idle: the frame its look was due, until decided
	std::unordered_map<int, int> heldForFirstLook;  // by unit: the frame its idle stretch began (HoldForFirstLook)
	std::unordered_map<int, LookTimer> orderLater;  // by builder the player orders after a look (AnswerAtLook)
	long looks = 0;       // looks at builders left idle (LookAgain)
	long looksHeld = 0;   // of them, held past their frame by STAY_LOOKS_PER_FRAME
	long lookLags = 0;    // looks decided, and the frames from when each was due
	long lookLagFrames = 0;
	int lookLagMaxFrames = 0;
	std::unordered_map<int, StartedConstruction> startedBy;  // unfinished structure id -> site
	std::unordered_map<int, int> lastStarted;  // by builder: the last unit it started
	std::unordered_map<int, int> unitFinishedAt;  // by factory: when the unit it started last was finished
	IdleStretches idleStretches;  // as the policy's samples have them (FollowIdleStretches)
	ExportedQueues exportedQueues;  // the queues as the state export has them, for idleStretches
	std::unordered_set<int> lookedThisFrame;  // FollowIdleStretches: the units it looked at this frame
	int factoriesWithoutNeed = 0;  // factories JobTargets found that need no help
	std::unordered_map<int, int> factoryRests;  // by factory: no guard until this frame (HELP_REST_FRAMES)
	/* A rezbot that could do nothing the last times in a row. */
	struct RezbotWait {
		int times = 0;  // in a row
		std::set<std::pair<int, int>> inReach;  // its targets when it began to wait (TargetsInReach)
		int checked = 0;  // the frame they were last looked for
	};
	std::unordered_map<int, RezbotWait> rezbotWaits;  // by unit
	SiteSearchBudget siteSearches{SEARCH_PLACES_PER_DECISION, SEARCH_PLACES_PER_FRAME};
	double searchMilliseconds = 0.0;  // in BARb's site finder, for the log
	std::unordered_map<int, int> placeRetries;  // by unit: the frame its order is placed again
	std::int64_t emptyRingPlaces = 0;  // examined by rings that found no site, and the time they took
	double emptyRingMilliseconds = 0.0;
	bool searchRefused = false;  // the order being prepared had a search refused
	bool decisionSearchRefused = false;  // the decision had one
	Unplaceable unplaceable{UNPLACEABLE_CELL, UNPLACEABLE_FRAMES, UNPLACEABLE_NEAR};
	int searchesRemembered = 0;  // wide searches not run: no site there lately
	mutable std::unordered_map<int, bool> standsOnMap;  // by unit def: CanStandOnMap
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

void NextOrderUnitGiven(int skirmishAIId, int unitId, int newTeamId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitGiven(unitId, newTeamId);
	}
}

void NextOrderUnitDestroyed(int skirmishAIId, int unitId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found == nextOrders.end()) {
		return;
	}
	found->second->UnitDestroyed(unitId);
	const AiTeam loser = found->second->Teams();
	for (const auto& entry : nextOrders) {
		NextOrders& listener = *entry.second;
		if (HearsOfAllyLoss(listener.Teams(), loser)) {
			listener.AllyUnitDestroyed(unitId);
		}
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
	registerBinding("int Reason8HoldForFirstLook(CCircuitUnit@)",
		asMETHOD(NextOrders, HoldForFirstLook));
	registerBinding("void Reason8LogStart(float, float, int, int, int)",
		asMETHOD(NextOrders, LogStart));
	StartArmy(circuit, object);
	nextOrders[circuit->GetSkirmishAIId()] = std::move(orders);
}

}  // namespace reason8
