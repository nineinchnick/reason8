/* Reason8 next order; see NextOrder.h. GPL-2.0-or-later. */

#include "NextOrder.h"

#include "Choice.h"
#include "Governor.h"
#include "Model.h"
#include "ModelInputs.h"
#include "OrderBook.h"
#include "OwnOrders.h"
#include "PlacesAndTargets.h"
#include "StandIn.h"
#include "Trees.h"

#include "CircuitAI.h"
#include "module/BuilderManager.h"
#include "module/EconomyManager.h"
#include "resource/EnergyManager.h"
#include "resource/MetalManager.h"
#include "spring/SpringCallback.h"
#include "spring/SpringMap.h"
#include "task/UnitTask.h"
#include "task/builder/BuilderTask.h"
#include "module/TaskModule.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"
#include "util/Utils.h"
#include "util/math/Geometry.h"

#include "Feature.h"
#include "FeatureDef.h"
#include "Unit.h"
#include "WrappFeature.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"
#include "angelscript/include/angelscript.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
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

/* The learned model in the AI's folder (format reason8.builder-trees/1), copied
 * there by `reason8 bot build` when the data directory has one. */
const char* const MODEL_FILE = "reason8/builder_model.json";
/* The stand-in's table in the AI's folder, written by `reason8 bot build`: the
 * model when there is no learned one. */
const char* const STAND_IN_FILE = "reason8/stand_in.txt";
/* Answers listed in a decision's log line. */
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
/* A builder helps build a structure of the type it was ordered when the team is
 * building one this close to it: the distance within which BARb's builders assist
 * a factory (CEconomyManager::CheckMobileAssistRequired). Any factory under
 * construction is helped, wherever it is: a second one is never what was meant. */
constexpr float HELP_DISTANCE = 600.f;
/* The most answers one decision tries: at most ten reach the choice's threshold
 * of 10%. */
constexpr int MAX_DRAWS = 10;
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
/* A builder is at its work when it is this much further than its build range
 * from the place or target: the target's own size. */
constexpr float REACH_MARGIN = 64.f;
/* The reason logged for an order that ended within a second. */
const char* const AT_ONCE_REASON = "its order ended at once";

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

/* The learned trees behind the model interface: the inputs come from the game
 * (NextOrders::GatherInputs). */
class TreesModel final : public AnswerModel {
public:
	TreesModel(std::shared_ptr<const TreeModel> trees, std::function<Inputs(const IdleBuilder&)> gather)
		: trees(std::move(trees)), gather(std::move(gather)) {}

	std::string Name() const override { return trees->Name(); }

	Answers Predict(const IdleBuilder& builder) override
	{
		lastInputs = gather(builder);
		return trees->Predict(lastInputs);
	}

	const Inputs& LastInputs() const { return lastInputs; }

private:
	std::shared_ptr<const TreeModel> trees;
	std::function<Inputs(const IdleBuilder&)> gather;
	Inputs lastInputs;
};

/* What the library knows of a unit type for the inputs. */
struct UnitFacts {
	std::string name;
	std::string kind;  // a builder kind of Model.h
	bool moves = false;
	float buildPower = 0.f;
};

class NextOrders {
public:
	explicit NextOrders(CCircuitAI* circuit) : circuit(circuit), random(std::random_device()())
	{
		// the model decides whenever the AI's folder has one, the learned model or the
		// stand-in; `reason8 bot build --limits-only` installs neither, and BARb decides
		on = HasFile(MODEL_FILE) || HasFile(STAND_IN_FILE);
		if (on) {
			LoadModel();  // at the start, while the game loads: reading the trees takes seconds
		} else {
			Log(std::string("no model in the AI's folder (") + MODEL_FILE + " or " + STAND_IN_FILE
				+ "): BARb decides every order");
		}
	}

	/* Called on every frame before the AI handles it: the economy of whole seconds,
	 * as the state export writes it, and the model's orders whose task has lasted
	 * long enough to be carried out. */
	void Update(int frame)
	{
		if (!on) {
			return;
		}
		Watch(frame);
		for (const OrderBook::Order& order : book.Due(frame)) {
			CarriedOut(order, frame);
		}
		for (auto unit = idle.begin(); unit != idle.end();) {  // busy since before this frame
			unit = unit->second.busyFrom >= 0 && unit->second.busyFrom < frame ? idle.erase(unit) : std::next(unit);
		}
		if (frame % ECONOMY_FRAMES == 1) {
			// what the AI reads at the start of a frame is the state at the end of the
			// frame before, the one the export writes a resource line for
			lastSecond = ReadEconomy(frame - 1);
		}
	}

	/* An idle event of one of the team's units: it is idle until it gets an order. */
	void UnitIdle(int unitId)
	{
		if (on) {
			idle[unitId] = {Engine()->Game_getCurrentFrame(Id()), -1};
		}
	}

	bool IsOn() { return on; }

	std::string Decide(CCircuitUnit* unit)
	{
		if (!on || unit == nullptr) {
			return "";
		}
		if (!model) {
			LoadModel();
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
		const springai::AIFloat3& position = unit->GetPos(builder.frame);
		builder.x = position.x;
		builder.z = position.z;

		if (const std::optional<OrderBook::Order> previous = book.TakePending(builder.unitId)) {
			CarriedOut(*previous, builder.frame);  // its task did not end at once, and it is idle again
		}

		last = {builder, model->Predict(builder)};
		const std::string chosen = Choose(def, "");
		if (trees != nullptr && decisions++ % INPUTS_LOGGED_EVERY == 0) {
			LogInputs(builder, trees->LastInputs());
		}
		return chosen;
	}

	/* The order `order` that Decide chose for the unit cannot be given (`reason`):
	 * it is held back as an order not carried out is, and the choice is drawn again
	 * in the same decision, from the same answers without it and without the others
	 * held back, rescaled, as if the mask had removed it (ADR 0007). Returns the
	 * order drawn, or "" when none is left: the unit then waits. */
	std::string DecideWithout(CCircuitUnit* unit, const std::string& order, const std::string& reason)
	{
		if (!on || unit == nullptr) {
			return "";
		}
		const int frame = circuit->GetLastFrame();
		const bool isSameDecision = last.builder.unitId == unit->GetId() && last.builder.frame == frame;
		Fail(unit->GetId(), order, reason, isSameDecision ? "drawn again" : "waits");
		return isSameDecision ? Choose(unit->GetCircuitDef(), "drawn again: ") : "";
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
		Log(Describe(builder) + ": BARb ordered " + answer);
	}

	/* The start position and its role, found by the script from the usual metal spots
	 * of the map (next_order.as); empty when it has none. */
	void SetStart(const std::string& position, const std::string& role)
	{
		startPosition = position;
		startRole = role;
	}

	/* A usual metal spot of the AI's map and position, in the order players take
	 * them, from the script (next_order.as): the stand-in takes them first. */
	void UsualSpot(float x, float z) { usualSpots.push_back({x, z}); }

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
		IUnitTask* current = unit->GetTask();
		if (current != nullptr
			&& (current->GetType() == IUnitTask::Type::BUILDER || current->GetType() == IUnitTask::Type::FACTORY)) {
			return nullptr;  // a unit BARb decides for, whose task BARb reevaluates
		}
		const auto previous = orders.find(unit->GetId());
		if (previous != orders.end()) {  // idle again without our task hearing of it
			EndOrder(unit, previous->second.order.startedUnit >= 0 ? End::UNFINISHED : End::NOTHING_STARTED);
		}
		std::string answer = Decide(unit);
		std::optional<OwnOrder> order;
		for (int drawn = 0; !answer.empty() && drawn < MAX_DRAWS; ++drawn) {
			std::string reason;
			order = Prepare(unit, answer, reason);
			if (order) {
				break;
			}
			answer = DecideWithout(unit, answer, reason);
		}
		if (!order && !answer.empty()) {
			Fail(unit->GetId(), answer, "not tried after " + std::to_string(MAX_DRAWS) + " answers that could not be given",
				"waits");
		}
		if (!order) {
			if (lastOutcome == Outcome::NO_ANSWERS) {
				return nullptr;
			}
			OwnOrder wait = NewOrder(unit, "");
			wait.command = Command::WAIT;
			wait.untilFrame = wait.givenFrame + NOTHING_WAIT_FRAMES;
			order = wait;
		}
		return Give(unit, *order);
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
		if (order.command != Command::WAIT && !Send(unit, order)) {
			found->second.endAt = circuit->GetLastFrame();  // its target went away since it was chosen
		}
	}

	/* The unit of an order is idle: the order is done, or the engine refused or
	 * dropped it. A build that started nothing is placed again, up to
	 * PLACE_ATTEMPTS times. */
	void OrderIdle(CCircuitUnit* unit, IUnitTask* task)
	{
		const auto found = orders.find(unit->GetId());
		if (found == orders.end() || found->second.task != task || found->second.order.command == Command::WAIT) {
			return;
		}
		OwnOrder& order = found->second.order;
		if (circuit->GetLastFrame() - order.sentFrame < IDLE_GRACE_FRAMES) {
			return;  // late, from before the commands; Watch finds a builder with nothing to do
		}
		if (!order.IsBuild()) {
			EndOrder(unit, End::DONE);
			return;
		}
		if (order.startedUnit < 0) {
			if (order.attempts < PLACE_ATTEMPTS && PlaceAgain(unit, order)) {
				return;
			}
			EndOrder(unit, End::NOTHING_STARTED);
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		const bool exists = engine->Unit_getDef(Id(), order.startedUnit) >= 0;
		EndOrder(unit, exists && engine->Unit_isBeingBuilt(Id(), order.startedUnit) ? End::UNFINISHED : End::DONE);
	}

	/* The unit of an order is gone. */
	void Destroyed(CCircuitUnit* unit, IUnitTask* task)
	{
		const auto found = orders.find(unit->GetId());
		if (found != orders.end() && found->second.task == task) {
			EndOrder(unit, End::DESTROYED);
		}
	}

	/* The engine created `unitId`, started by `builderId`: what a build order started. */
	void UnitCreated(int unitId, int builderId)
	{
		const auto found = orders.find(builderId);
		if (found != orders.end() && found->second.order.IsBuild() && found->second.order.startedUnit < 0) {
			found->second.order.startedUnit = unitId;
		}
	}

private:
	/* An order of ours with the task that carries it. */
	struct Given {
		OwnOrder order;
		IUnitTask* task = nullptr;
		int endAt = -1;  // a frame at which it ends at once: its commands could not be sent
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
		void OnUnitDamaged(CCircuitUnit*, circuit::CEnemyInfo*) override {}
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
		const int chosen = candidates.empty() ? -1 : places->Choose(request, pick, candidates);
		if (chosen < 0 || chosen >= static_cast<int>(candidates.size())) {
			reason = none;
			return false;
		}
		const Candidate& candidate = candidates[chosen];
		order.pick = pick;
		order.x = candidate.x;
		order.z = candidate.z;
		order.targetId = candidate.id;
		if (pick == Pick::SPOT) {
			order.spot = candidate.id;
			order.targetId = -1;
		}
		order.place = candidate.what + " at " + std::to_string(static_cast<int>(candidate.x)) + " "
			+ std::to_string(static_cast<int>(candidate.z)) + ", the " + places->Name() + " of "
			+ std::to_string(candidates.size()) + " " + PickName(pick) + (candidates.size() == 1 ? "" : "s");
		return true;
	}

	/* The order that carries out `answer` for the unit, with its place or target;
	 * none, with the reason, when it cannot be given now. */
	std::optional<OwnOrder> Prepare(CCircuitUnit* unit, const std::string& answer, std::string& reason)
	{
		OwnOrder order = NewOrder(unit, answer);
		const PlaceRequest request = RequestFor(unit, answer);
		CCircuitDef* def = unit->GetCircuitDef();
		if (IsJob(answer)) {
			std::vector<Candidate> candidates;
			std::vector<Command> commands;
			JobTargets(unit, answer, candidates, commands);
			if (!Take(order, request, Pick::TARGET, candidates, reason, ("no target for " + answer).c_str())) {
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
			return order;
		}
		CCircuitDef* built = circuit->GetCircuitDef(answer.c_str());
		if (built == nullptr) {
			reason = "not in the game";
			return std::nullopt;
		}
		order.command = Command::BUILD;
		order.built = answer;
		if (Kind(def) == FACTORY) {
			order.pick = Pick::TARGET;  // made in the factory: no place to choose
			order.place = "in the factory";
			return order;
		}
		std::vector<Candidate> helped = UnderConstruction(unit, built);
		if (!helped.empty()) {  // a structure of this type the team is building: help build it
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
		circuit::CTerrainManager::TerrainPredicate predicate = [&](const springai::AIFloat3& position) {
			return terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())
				&& !claims.SiteTakenByOther(position.x, position.z, radius, unitId);
		};
		const springai::AIFloat3 site = terrain->FindBuildSite(built, center, SITE_SEARCH_RADIUS, facing, predicate);
		std::vector<Candidate> sites;
		if (geom::is_valid(site)) {
			Candidate candidate;
			candidate.x = site.x;
			candidate.z = site.z;
			candidate.what = "a free site";
			sites.push_back(candidate);
		}
		if (!Take(order, request, Pick::SITE, sites, reason, "no site to build it near the builder")) {
			return false;
		}
		order.facing = facing;
		return true;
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

	/* The metal spots an extractor `built` can go on: no extractor on it, not
	 * taken by another of our orders or refused lately, not in an ally's area, and
	 * one the builder can reach safely; each with its rank among the usual spots. */
	std::vector<Candidate> FreeSpots(CCircuitUnit* unit, CCircuitDef* built)
	{
		std::vector<Candidate> candidates;
		circuit::CMetalManager* metal = circuit->GetMetalManager();
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		circuit::CMap* map = circuit->GetMap();
		const int frame = circuit->GetLastFrame();
		const auto& spots = metal->GetSpots();
		for (int index = 0; index < static_cast<int>(spots.size()); ++index) {
			const springai::AIFloat3& position = spots[index].position;
			if (!metal->IsOpenSpot(index) || claims.TakenByOther(Pick::SPOT, index, unit->GetId())
				|| claims.IsRefused(Pick::SPOT, index, frame)
				|| (circuit->IsAllyAware() && terrain->IsZoneAlly(position))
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
			for (std::size_t rank = 0; rank < usualSpots.size(); ++rank) {
				const float dx = usualSpots[rank].first - position.x;
				const float dz = usualSpots[rank].second - position.z;
				if (dx * dx + dz * dz <= USUAL_SPOT_RADIUS * USUAL_SPOT_RADIUS) {
					candidate.usualRank = static_cast<int>(rank) + 1;
					candidate.what = "usual spot " + std::to_string(rank + 1) + " of " + std::to_string(usualSpots.size())
						+ ", metal spot " + std::to_string(index);
					break;
				}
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
				|| !map->IsPossibleToBuildAt(built->GetDef(), position, UNIT_NO_FACING)
				|| !terrain->CanReachAtSafe(unit, position, unit->GetCircuitDef()->GetBuildDistance())) {
				continue;
			}
			Candidate candidate;
			candidate.id = index;
			candidate.x = position.x;
			candidate.z = position.z;
			candidate.what = "geothermal vent " + std::to_string(index);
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
			Candidate candidate;
			candidate.id = id;
			candidate.x = at.x;
			candidate.z = at.z;
			candidate.what = built->GetDef()->GetName() + std::string(" ") + std::to_string(id) + " under construction";
			candidates.push_back(candidate);
		}
		return candidates;
	}

	/* The targets of the job `what` near the unit, and the command each takes:
	 * within its build range for a builder that cannot move, within JOB_RADIUS and
	 * reachable for one that can.
	 *   repair: a damaged finished unit of the team or an ally;
	 *   assist: a unit under construction (help build it), or a factory of the team
	 *           that is making something (guard it);
	 *   reclaim: a feature with metal in it that no other order of ours reclaims;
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
		auto add = [&](int id, const springai::AIFloat3& at, const std::string& name, Command command) {
			Candidate candidate;
			candidate.id = id;
			candidate.x = at.x;
			candidate.z = at.z;
			candidate.what = name + " " + std::to_string(id);
			candidates.push_back(candidate);
			commands.push_back(command);
		};
		if (what == "repair" || what == "assist") {
			circuit->UpdateFriendlyUnits();
			auto units = circuit->GetCallback()->GetFriendlyUnitsIn(position, radius);
			for (springai::Unit* candidate : units) {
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
				if (what == "repair" && !beingBuilt && candidate->GetHealth() < candidate->GetMaxHealth()) {
					add(ally->GetId(), at, name, Command::REPAIR);
				} else if (what == "assist" && beingBuilt) {
					add(ally->GetId(), at, name + " under construction", Command::HELP_BUILD);
				} else if (what == "assist" && isTeam && !ally->GetCircuitDef()->GetBuildOptions().empty()
					&& !ally->GetCircuitDef()->IsMobile()
					&& circuit->GetCallback()->Unit_HasCommands(ally->GetId())) {
					add(ally->GetId(), at, "factory " + name, Command::GUARD);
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
		for (springai::Feature* feature : features) {
			const int id = feature->GetFeatureId();
			springai::AIFloat3 at = feature->GetPosition();
			circuit::CTerrainManager::CorrectPosition(at);
			if (claims.TakenByOther(Pick::TARGET, id, unit->GetId()) || claims.IsRefused(Pick::TARGET, id, frame)
				|| (mobile && !terrain->CanReachAtSafe2(unit, at, buildDistance))) {
				continue;
			}
			springai::FeatureDef* featureDef = feature->GetDef();
			if (featureDef == nullptr) {
				continue;
			}
			const std::string name = featureDef->GetName();
			const bool fits = resurrect ? callback->Feature_IsResurrectable(id)
				: featureDef->IsReclaimable() && featureDef->GetContainedResource(metalResource) >= 1.f;
			delete featureDef;
			if (fits) {
				add(id, at, name, resurrect ? Command::RESURRECT : Command::RECLAIM);
			}
		}
		utils::free_clear(features);
	}

	/* The order becomes ours: its task, its place or target taken, the log line. */
	IUnitTask* Give(CCircuitUnit* unit, const OwnOrder& order)
	{
		auto* task = new OwnOrderTask(unit->GetManager(), this);  // its first reference is ours
		Given& given = orders[order.unitId];
		given = {order, task, -1};
		if (order.spot >= 0) {
			claims.Take(Pick::SPOT, order.spot, order.unitId);
		} else if (order.IsStructure() && order.targetId >= 0) {
			claims.Take(Pick::SITE, order.targetId, order.unitId);  // a geothermal vent
		} else if (order.IsStructure()) {
			CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
			claims.TakeSite(order.x, order.z, built == nullptr ? 0.f : built->GetRadius(), order.unitId);
		} else if (order.command == Command::RECLAIM || order.command == Command::RESURRECT) {
			claims.Take(Pick::TARGET, order.targetId, order.unitId);
		}
		if (order.command == Command::WAIT) {
			Log(Who(order.unitId) + ": waits " + std::to_string(NOTHING_WAIT_FRAMES / FRAMES_PER_SEC)
				+ " s, then the model decides again");
		} else {
			Log(Who(order.unitId) + ": gave " + order.answer + ": " + CommandName(order.command)
				+ (order.built.empty() || order.command != Command::BUILD ? "" : " " + order.built) + ", " + order.place);
		}
		return task;
	}

	/* Sends the order's commands; false when its target is gone. */
	bool Send(CCircuitUnit* unit, OwnOrder& order)
	{
		order.sentFrame = circuit->GetLastFrame();
		springai::Unit* engineUnit = unit->GetUnit();
		const springai::AIFloat3 at(order.x, circuit->GetMap()->GetElevationAt(order.x, order.z), order.z);
		switch (order.command) {
			case Command::BUILD: {
				CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
				if (built == nullptr) {
					return false;
				}
				if (Kind(unit->GetCircuitDef()) != FACTORY) {
					// economy first: while the team stalls, what is not economy builds at low priority
					const bool economy = built->IsMex() || built->GetDef()->IsNeedGeo()
						|| circuit->GetEconomyManager()->GetEnergyMake(built) > 0.f;
					unit->CmdBARPriority(economy || !Stalling() ? 1.f : 0.f);
				}
				const springai::AIFloat3 place = Kind(unit->GetCircuitDef()) == FACTORY ? unit->GetPos(order.givenFrame) : at;
				engineUnit->Build(built->GetDef(), place, order.facing, 0, INT_MAX);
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
					engineUnit->Guard(target->GetUnit(), 0, INT_MAX);
				} else {
					engineUnit->Repair(target->GetUnit(), 0, INT_MAX);
				}
				return true;
			}
			case Command::RECLAIM:
			case Command::RESURRECT: {
				std::unique_ptr<springai::Feature> feature(springai::WrappFeature::GetInstance(Id(), order.targetId));
				if (!feature) {
					return false;
				}
				if (order.command == Command::RECLAIM) {
					engineUnit->ReclaimFeature(feature.get(), 0, INT_MAX);
				} else {
					engineUnit->Resurrect(feature.get(), 0, INT_MAX);
				}
				return true;
			}
			case Command::WAIT:
				return true;
		}
		return false;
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
	bool PlaceAgain(CCircuitUnit* unit, OwnOrder& order)
	{
		const int frame = circuit->GetLastFrame();
		std::string refused = order.place;
		if (order.spot >= 0) {
			claims.Refused(Pick::SPOT, order.spot, frame);
		} else if (order.IsStructure() && order.targetId >= 0) {
			claims.Refused(Pick::SITE, order.targetId, frame);
		}
		++order.attempts;
		if (order.IsStructure()) {
			claims.Free(order.unitId);
			OwnOrder placed = order;
			placed.spot = -1;
			placed.targetId = -1;
			std::string reason;
			CCircuitDef* built = circuit->GetCircuitDef(order.built.c_str());
			if (built == nullptr || !PlaceStructure(unit, built, placed, RequestFor(unit, order.answer), reason)) {
				Log(Who(order.unitId) + ": " + order.answer + " not placed again: " + reason);
				return false;
			}
			order = placed;
			if (order.spot >= 0) {
				claims.Take(Pick::SPOT, order.spot, order.unitId);
			} else if (order.targetId >= 0) {
				claims.Take(Pick::SITE, order.targetId, order.unitId);
			} else {
				claims.TakeSite(order.x, order.z, built->GetRadius(), order.unitId);
			}
		}
		order.progressFrame = frame;
		Log(Who(order.unitId) + ": " + order.answer + " placed again, attempt " + std::to_string(order.attempts) + " of "
			+ std::to_string(PLACE_ATTEMPTS) + ": nothing started at " + refused + "; now " + order.place);
		if (!Send(unit, order)) {
			return false;
		}
		return true;
	}

	/* The order of `unit` ended: logged, its place or target free again, the end
	 * told to the scripts (their reaction delays count a finished task) and to the
	 * order book (an order that ended at once was not carried out and is held
	 * back). The unit goes back to its manager's idle units, whose next idle
	 * hook decides again. */
	void EndOrder(CCircuitUnit* unit, End end)
	{
		const auto found = orders.find(unit->GetId());
		if (found == orders.end()) {
			return;
		}
		const OwnOrder order = found->second.order;
		IUnitTask* task = found->second.task;
		orders.erase(found);
		claims.Free(order.unitId);
		const int frame = circuit->GetLastFrame();
		const int lasted = frame - order.givenFrame;
		const bool done = end == End::DONE || (end == End::TIMED_OUT && order.command == Command::GUARD);
		if (order.command != Command::WAIT) {
			Log(Who(order.unitId) + ": " + order.answer + " ended " + EndName(end) + " after " + std::to_string(lasted)
				+ " frames");
			if (end == End::NOTHING_STARTED && order.command != Command::BUILD && order.targetId >= 0) {
				claims.Refused(Pick::TARGET, order.targetId, frame);  // its commands could not be sent
			}
			if (end != End::DESTROYED && EndedAtOnce(order.answer, done, lasted)) {
				Fail(order.unitId, order.answer,
					std::string(AT_ONCE_REASON) + ", " + EndName(end), "decided again");
			}
		}
		task->GetManager()->TaskRemoved(task, done);
		if (end != End::DESTROYED && unit->GetTask() == task) {
			task->RemoveAssignee(unit);  // to its manager's idle units: decided for again
		}
		released.push_back(task);  // not from within its own event
	}

	/* Once a second: guards and waits that have lasted, builders stuck, and
	 * orders whose builder has nothing to do although no idle event came (the
	 * engine dropped the command). */
	void Watch(int frame)
	{
		for (IUnitTask* task : released) {
			task->Release();
		}
		released.clear();
		if (frame % FRAMES_PER_SEC != 0) {
			return;
		}
		std::vector<std::pair<CCircuitUnit*, End>> ending;
		std::vector<CCircuitUnit*> idle;
		for (auto& [unitId, given] : orders) {
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || unit->GetTask() != given.task) {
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
				continue;
			}
			if (frame - order.sentFrame >= LOST_FRAMES && !circuit->GetCallback()->Unit_HasCommands(unitId)
				&& !GovernorHolds(Id(), unitId)) {
				idle.push_back(unit);
				continue;
			}
			if (!unit->GetCircuitDef()->IsMobile()) {
				continue;
			}
			const springai::AIFloat3& position = unit->GetPos(frame);
			const float dx = position.x - order.x;
			const float dz = position.z - order.z;
			const float reach = unit->GetCircuitDef()->GetBuildDistance() + REACH_MARGIN;
			if (Stuck(order, frame, position.x, position.z, dx * dx + dz * dz <= reach * reach)) {
				ending.emplace_back(unit, End::STUCK);
			}
		}
		for (CCircuitUnit* unit : idle) {
			const auto found = orders.find(unit->GetId());
			if (found != orders.end()) {
				OrderIdle(unit, found->second.task);
			}
		}
		for (auto& [unit, end] : ending) {
			if (end == End::STUCK || end == End::TIMED_OUT) {
				unit->GetUnit()->Stop(0, INT_MAX);
			}
			EndOrder(unit, end);
		}
	}
	/* The choice from the last decision's answers, without what the builder can
	 * never carry out and what it could not carry out lately; logged, with `again`
	 * before the outcome when it is drawn again. Returns the order chosen, "" for
	 * none. */
	std::string Choose(CCircuitDef* def, const std::string& again)
	{
		const IdleBuilder& builder = last.builder;
		const Answers& answers = last.answers;
		const Choice choice = reason8::Choose(answers, [&](const std::string& answer) {
				return CanGive(def, builder.kind, answer) && !book.HeldBack(builder.unitId, answer, builder.frame);
			},
			std::uniform_real_distribution<float>(0.f, 1.f)(random));
		std::string line = Describe(builder) + ": " + again + OutcomeName(choice.outcome);
		if (choice.outcome == Outcome::CHOSEN) {
			line += " " + choice.chosen.name + " " + Rounded(choice.chosen.probability);
		} else if (choice.outcome == Outcome::BELOW_THRESHOLD) {
			line += ", best " + choice.chosen.name + " " + Rounded(choice.chosen.probability);
		}
		line += "; " + std::to_string(choice.candidates) + " of " + std::to_string(choice.possible.size())
			+ " possible of " + std::to_string(answers.size()) + " at 10% or more";
		if (!choice.possible.empty()) {
			line += ":";
			for (std::size_t index = 0; index < choice.possible.size() && index < LOGGED_ANSWERS; ++index) {
				line += " " + choice.possible[index].name + " " + Rounded(choice.possible[index].probability);
			}
		}
		const std::vector<std::string> heldBack = book.HeldBackAnswers(builder.unitId, builder.frame);
		if (!heldBack.empty()) {
			line += "; held back after it could not carry them out:";
			for (const std::string& answer : heldBack) {
				line += " " + answer;
			}
		}
		lastOutcome = choice.outcome;
		if (choice.outcome == Outcome::NO_ANSWERS) {
			line += "; left to BARb";
		} else if (choice.outcome != Outcome::CHOSEN) {
			line += "; waits";
		}
		Log(line);
		if (choice.outcome != Outcome::CHOSEN) {
			return "";
		}
		book.Chosen(builder.unitId, choice.chosen.name, builder.frame);  // in the history once carried out
		Busy(builder.unitId, builder.frame);
		return choice.chosen.name;
	}

	int Id() const { return circuit->GetSkirmishAIId(); }

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 next order: team " + std::to_string(circuit->GetTeamId()) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	std::string Describe(const IdleBuilder& builder) const
	{
		return "frame " + std::to_string(builder.frame) + ": " + builder.unit + " " + std::to_string(builder.unitId)
			+ " " + builder.kind;
	}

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

	void LoadModel()
	{
		const std::string folder = Folder();
		const std::string modelPath = folder + "/" + MODEL_FILE;
		std::string why = std::string("no learned model in ") + MODEL_FILE;
		if (std::ifstream(modelPath).is_open()) {
			std::string error;
			bool loaded = false;
			const auto start = std::chrono::steady_clock::now();
			std::shared_ptr<const TreeModel> found = TreeModel::Shared(modelPath, error, loaded);
			const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			if (found) {
				UseTrees(found);
				Log("model " + found->Name() + " (the learned trees) from " + MODEL_FILE + ": "
					+ std::to_string(found->Trees()) + " trees, " + std::to_string(found->Nodes()) + " nodes, "
					+ std::to_string(found->Features().size()) + " inputs, "
					+ (loaded ? "read in " + Number(seconds) + " s, " + Number(found->Bytes() / 1e6) + " MB"
					          : "shared with an AI of this process")
					+ "; " + SkillText());
				return;
			}
			why = std::string("cannot read ") + MODEL_FILE + ": " + error;
		}
		auto standIn = std::make_unique<StandInModel>();
		const std::string path = folder + "/" + STAND_IN_FILE;
		std::ifstream file(path);
		const bool found = file.is_open();
		const int rows = found ? standIn->Load(file) : 0;
		Log("model " + standIn->Name() + " (NOT the learned model: a fixed answer per builder unit and minute; "
			+ why + "), " + std::to_string(rows) + " rows for " + std::to_string(standIn->Units())
			+ " builder units from " + STAND_IN_FILE + (found ? "" : ", which is missing: every order is left to BARb"));
		model = std::move(standIn);
	}

	void UseTrees(const std::shared_ptr<const TreeModel>& loaded)
	{
		treeModel = loaded;
		for (const TreeModel::Feature& feature : loaded->Features()) {
			const std::string prefix = "own_done_";
			if (feature.name.compare(0, prefix.size(), prefix) == 0) {
				types.insert(feature.name.substr(prefix.size()));
			}
		}
		hasSkill = loaded->HasFeature("skill");
		const char* option = Engine()->SkirmishAI_OptionValues_getValueByKey(Id(), "skill");
		char* end = nullptr;
		const double chosen = option == nullptr ? 0.0 : std::strtod(option, &end);
		if (option != nullptr && *option != '\0' && end != nullptr && *end == '\0' && std::isfinite(chosen)) {
			skill = chosen;
			skillSource = "the AI option skill";
		} else {
			const auto quantile = loaded->SkillQuantiles().find(DEFAULT_SKILL_QUANTILE);
			if (quantile != loaded->SkillQuantiles().end()) {
				skill = quantile->second;
				skillSource = std::string("the ") + DEFAULT_SKILL_QUANTILE + " quantile of training";
			}
		}
		auto learned = std::make_unique<TreesModel>(loaded, [this](const IdleBuilder& builder) { return GatherInputs(builder); });
		trees = learned.get();
		model = std::move(learned);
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

	/* "frame <now>: <unit> <id> <kind>" for a unit of the team, by its id; "frame
	 * <now>: unit <id>" once it is gone. */
	std::string Who(int unitId) const
	{
		CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
		if (unit == nullptr) {
			return "frame " + std::to_string(circuit->GetLastFrame()) + ": unit " + std::to_string(unitId);
		}
		IdleBuilder builder;
		builder.unitId = unitId;
		builder.unit = unit->GetCircuitDef()->GetDef()->GetName();
		builder.kind = Kind(unit->GetCircuitDef());
		builder.frame = circuit->GetLastFrame();
		return Describe(builder);
	}

	void Fail(int unitId, const std::string& order, const std::string& reason, const std::string& then)
	{
		const int frame = circuit->GetLastFrame();
		if (book.Failed(unitId, order, frame)) {
			const auto unit = idle.find(unitId);
			if (unit != idle.end() && unit->second.busyFrom == frame) {
				unit->second.busyFrom = -1;  // never given: it stayed idle
			}
		}
		Log(Who(unitId) + ": cannot carry out " + order + ": " + reason + "; " + then);
	}

	/* The model's order was carried out: an order of the history from now on. */
	void CarriedOut(const OrderBook::Order& order, int frame)
	{
		history.Record(order.unitId, order.answer, frame);
		Log(Who(order.unitId) + ": carried out " + order.answer + ", chosen at frame " + std::to_string(order.frame));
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

	Economy ReadEconomy(int frame)
	{
		Economy economy;
		economy.frame = frame;
		const SSkirmishAICallback* engine = Engine();
		const int resources[2] = {engine->getResourceByName(Id(), "Metal"), engine->getResourceByName(Id(), "Energy")};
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
		facts.buildPower = engine->UnitDef_getBuildSpeed(Id(), defId);
		CCircuitDef* def = circuit->GetCircuitDef(defId);
		facts.kind = def == nullptr ? OTHER_BUILDER : Kind(def);
		return unitFacts.emplace(defId, facts).first->second;
	}

	/* Every input of the model for the builder the order is for, as the decision
	 * table defines it (docs/reference/builder-model.md, "The inputs"). */
	Inputs GatherInputs(const IdleBuilder& builder)
	{
		const SSkirmishAICallback* engine = Engine();
		Inputs inputs;
		std::vector<int> units(MAX_TEAM_UNITS);
		const int count = std::min(engine->getTeamUnits(Id(), units.data(), MAX_TEAM_UNITS), MAX_TEAM_UNITS);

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
		for (int index = 0; index < count; ++index) {
			const int defId = engine->Unit_getDef(Id(), units[index]);
			if (defId < 0) {
				continue;
			}
			const UnitFacts& facts = FactsOf(defId);
			const std::string type = TypeOf(facts.name, types);
			if (engine->Unit_isBeingBuilt(Id(), units[index])) {
				++building[type];
				continue;
			}
			++done[type];
			if (facts.buildPower > 0.f) {
				teamPower[facts.kind] += facts.buildPower;
				teamTotal += facts.buildPower;
				if (IdleBefore(units[index], builder.frame)) {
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

		if (hasSkill && !std::isnan(skill)) {
			inputs.Set("skill", skill);
		}
		return inputs;
	}

	/* One line with the inputs of a decision as the model got them: every name, and
	 * every number but zero, by the model's inputs; "?" for a missing one. */
	void LogInputs(const IdleBuilder& builder, const Inputs& inputs)
	{
		std::string line = Describe(builder) + ": inputs";
		const char* separator = " ";
		for (const TreeModel::Feature& feature : treeModel->Features()) {
			std::string value;
			if (feature.categorical) {
				const std::string* name = inputs.Name(feature.name);
				value = name == nullptr ? "?" : *name;
			} else {
				const double* number = inputs.Number(feature.name);
				if (number != nullptr && *number == 0.0) {
					continue;
				}
				value = number == nullptr ? "?" : Number(*number);
			}
			line += separator + feature.name + "=" + value;
			separator = "; ";
		}
		Log(line);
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

	/* Whether the builder can ever give `answer`: a unit of its build list, or a job
	 * its unit definition allows. Factories take no jobs. What the team cannot afford
	 * stays possible (ADR 0007). */
	bool CanGive(const CCircuitDef* def, const std::string& kind, const std::string& answer) const
	{
		if (IsJob(answer)) {
			if (kind == FACTORY) {
				return false;
			}
			if (answer == "assist") return def->IsAbleToAssist();
			if (answer == "reclaim") return def->IsAbleToReclaim();
			if (answer == "repair") return def->IsAbleToRepair();
			return def->IsAbleToResurrect();
		}
		CCircuitDef* built = circuit->GetCircuitDef(answer.c_str());
		return built != nullptr && def->CanBuild(built);
	}

	struct Idle {
		int since;      // the frame of its idle event
		int busyFrom;   // the frame of the first order since, -1 for none
	};

	CCircuitAI* circuit;
	bool on = false;
	std::unique_ptr<AnswerModel> model;
	std::mt19937 random;

	// the learned model, when it is the one that answers
	std::shared_ptr<const TreeModel> treeModel;
	TreesModel* trees = nullptr;  // owned by `model`
	std::set<std::string> types;  // the unit types of own_done_<type>
	bool hasSkill = false;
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

	// the orders of ours (ADR 0008)
	std::unique_ptr<PlacesAndTargets> places = std::make_unique<NearestStandIn>();
	Claims claims;  // metal spots, sites and features taken or refused
	std::unordered_map<int, Given> orders;  // by unit: the order it is on
	std::vector<IUnitTask*> released;  // tasks of ended orders, our reference released next frame
	std::vector<std::pair<float, float>> usualSpots;  // the usual metal spots of the AI's position, in order
	Outcome lastOutcome = Outcome::NO_ANSWERS;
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

void NextOrderUnitCreated(int skirmishAIId, int unitId, int builderId)
{
	const auto found = nextOrders.find(skirmishAIId);
	if (found != nextOrders.end()) {
		found->second->UnitCreated(unitId, builderId);
	}
}

void RegisterNextOrder(asIScriptEngine* engine, CCircuitAI* circuit)
{
	std::unique_ptr<NextOrders>& orders = nextOrders[circuit->GetSkirmishAIId()];
	orders = std::make_unique<NextOrders>(circuit);
	NextOrders* object = orders.get();
	int result = engine->RegisterGlobalFunction("bool Reason8ModelOrders()", asMETHOD(NextOrders, IsOn), asCALL_THISCALL_ASGLOBAL, object);
	if (result >= 0) {
		result = engine->RegisterGlobalFunction("IUnitTask@+ Reason8GiveOrder(CCircuitUnit@)", asMETHOD(NextOrders, GiveOrder), asCALL_THISCALL_ASGLOBAL, object);
	}
	if (result >= 0) {
		result = engine->RegisterGlobalFunction("void Reason8UsualSpot(float, float)", asMETHOD(NextOrders, UsualSpot), asCALL_THISCALL_ASGLOBAL, object);
	}
	if (result >= 0) {
		result = engine->RegisterGlobalFunction("void Reason8BarbOrdered(CCircuitUnit@, IUnitTask@)", asMETHOD(NextOrders, BarbOrdered), asCALL_THISCALL_ASGLOBAL, object);
	}
	if (result >= 0) {
		result = engine->RegisterGlobalFunction("void Reason8SetStart(const string& in, const string& in)", asMETHOD(NextOrders, SetStart), asCALL_THISCALL_ASGLOBAL, object);
	}
	if (result < 0) {
		throw std::runtime_error("Reason8: cannot register the next order for the scripts");
	}
}

}  // namespace reason8
