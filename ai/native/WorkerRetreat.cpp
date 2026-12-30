/* Builder-manager moves for the general's worker warnings. GPL-2.0-or-later. */

#include "WorkerRetreat.h"

#include "Events.h"
#include "Governor.h"
#include "NextOrder.h"

#include "CircuitAI.h"
#include "map/InfluenceMap.h"
#include "module/BuilderManager.h"
#include "module/FactoryManager.h"
#include "setup/SetupManager.h"
#include "task/IdleTask.h"
#include "task/UnitTask.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"
#include "unit/action/DGunAction.h"
#include "util/Utils.h"
#include "util/math/Geometry.h"
#include "Unit.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <climits>
#include <memory>

namespace reason8 {

bool LearnedWorkerRetreat(int ai, circuit::CCircuitUnit* unit)
{
	const auto* moves = NextOrderWorkers(ai);
	return moves && moves->Enabled(unit);
}

bool WorkerMoveFailed(int ai, int id)
{
	auto* moves = NextOrderWorkers(ai);
	return moves && moves->MoveFailed(id);
}

namespace retreat {

using circuit::CCircuitUnit;
using circuit::IUnitTask;

// BARb's repair tasks cast every RETREAT to CRetreatTask. PLAYER keeps this
// worker in its builder manager without giving BARb control of its queue.
class WorkerMoves::Task final : public IUnitTask {
public:
	Task(circuit::ITaskModule* manager, WorkerMoves& moves)
		: IUnitTask(manager, Priority::HIGH, Type::PLAYER, -1), moves(moves) {}

	// As in ControlTask, the replacement command already clears WAIT.
	void AssignTo(CCircuitUnit* unit) override
	{
		lastTouched = -1;
		manager->GetIdleTask()->RemoveAssignee(unit);
		unit->SetTask(this);
		units.insert(unit);
	}

	void RemoveAssignee(CCircuitUnit* unit) override
	{
		IUnitTask::RemoveAssignee(unit);
		// A gadget may take control between updates, before the next governor flush.
		if (moves.active.contains(unit->GetId())) {
			moves.Forget(unit->GetId());
		}
	}

	void Start(CCircuitUnit* unit) override { moves.Send(*this, unit); }
	void Update() override {}
	void OnUnitIdle(CCircuitUnit*) override {}
	void OnUnitMoveFailed(CCircuitUnit*) override {}
	void OnUnitDamaged(CCircuitUnit*, circuit::CEnemyInfo*) override {}
	void OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*) override { moves.Forget(unit->GetId()); }

	WorkerMoves& moves;
	springai::AIFloat3 destination;
	springai::AIFloat3 origin;
	int sent = -1;
	std::optional<int> previousMove;
	bool delivered = false;
	bool moved = false;
	bool toBase = false;
	bool retried = false;
	bool failed = false;
	bool rejected = false;
	DGunShot shot;
	std::unique_ptr<circuit::CDGunAction> weapon;
};

WorkerMoves::WorkerMoves(circuit::CCircuitAI* circuit, WorkerOrders& orders)
	: circuit(circuit), orders(orders), ai(circuit->GetSkirmishAIId()) {}

WorkerMoves::~WorkerMoves()
{
	for (auto& [id, task] : active) {
		task->Release();
	}
	for (auto* task : released) {
		task->Release();
	}
}

void WorkerMoves::Enable(const std::unordered_map<int, UnitType>& types)
{
	for (const auto& [def, type] : types) {
		enabled.emplace(def, WorkerRetreat::Role(type));
	}
}

bool WorkerMoves::Enabled(CCircuitUnit* unit) const
{
	return !enabled.empty() && circuit->IsInitialized() && unit && unit->GetCircuitDef()
		&& unit->GetCircuitDef()->IsMobile() && unit->GetManager() && unit->GetManager() == circuit->GetBuilderManager()
		&& enabled.contains(EngineCallback(ai)->Unit_getDef(ai, unit->GetId()));
}

bool WorkerMoves::Owns(int id, const IUnitTask* task) const
{
	const auto found = active.find(id);
	return orders.OwnsTask(id, task) || (found != active.end() && found->second == task);
}

void WorkerMoves::Check(CCircuitUnit* unit, int life, const UnitHits& history, int moment)
{
	const int id = unit->GetId();
	const char* role = enabled.at(EngineCallback(ai)->Unit_getDef(ai, id));
	auto& worker = workers.try_emplace(id, Worker{id, life, role}).first->second;
	const bool hit = history.Hit(moment);
	const bool disarmed = unit->IsDisarmed(moment);
	if (!hit && disarmed && !worker.disarmed) {
		Log(worker, "disarmed");
	}
	worker.disarmed = disarmed;
	if (!active.contains(id)) {
		return;
	}
	worker.handledThrough = moment;
	auto& task = *active.at(id);
	if (!task.delivered || task.shot.Active()) {
		return;
	}
	const auto& position = unit->GetPos(moment);
	if (!task.moved && (position.x != task.origin.x || position.z != task.origin.z)) {
		task.moved = true;
		Log(worker, "moved");
	}
	const bool arrived = EngineCallback(ai)->Unit_getCurrentCommands(ai, id) == 0;
	if (arrived) {
		Log(worker, "arrival");
	}
	const auto* influence = circuit->GetInflMap();
	if (!hit && influence && influence->GetEnemyInflAt(position) < INFL_EPS) {
		End(id, "clear", !arrived);
		return;
	}
	if (arrived) {
		Retry(task, unit);
	}
}

void WorkerMoves::Trigger(CCircuitUnit* unit, int life, int moment, const UnitHits& history)
{
	const int id = unit->GetId();
	const auto found = workers.find(id);
	if (found == workers.end() || found->second.life != life || history.DamageIn(found->second.handledThrough, moment) <= 0.
		|| active.contains(id) || !Current(unit)) {
		return;
	}
	auto* previous = unit->GetTask();
	if (!previous || previous->GetManager() != unit->GetManager() || previous->GetType() == IUnitTask::Type::NIL
		|| (previous->GetType() == IUnitTask::Type::PLAYER && !orders.OwnsTask(id, previous))) {
		return;
	}
	Worker& worker = found->second;
	worker.handledThrough = moment;
	worker.returning = false;
	Log(worker, "trigger");
	auto destination = circuit->GetFactoryManager()->GetClosestHaven(unit);
	const bool toBase = !Reachable(unit, destination);
	if (toBase) {
		destination = circuit->GetSetupManager()->GetBasePos();
		if (!Reachable(unit, destination)) {
			Log(worker, "unreachable");
			return;
		}
	}
	auto* manager = circuit->GetBuilderManager();
	auto* task = new Task(manager, *this);
	task->destination = destination;
	task->toBase = toBase;
	active.emplace(id, task);
	cancelWait.insert(id);
	if (orders.OwnsTask(id, previous)) {
		orders.LeaveWork(unit);
	} else {
		previous->RemoveAssignee(unit);
		GovernorWithdrawOrders(ai, id);
	}
	task->AssignTo(unit);
	task->Start(unit);
	if (task->rejected) {
		return;
	}
	if (!unit->GetCircuitDef()->IsAbleToFly() && !unit->IsAttrNoRepair() && !manager->GetRepairTask(id)) {
		manager->Enqueue(circuit::TaskB::Repair(circuit::IBuilderTask::Priority::HIGH, unit));
	}
}

void WorkerMoves::Update(int frame)
{
	for (auto* task : released) {
		task->Release();
	}
	released.clear();
	for (auto next = active.begin(); next != active.end();) {
		const auto [id, task] = *next++;
		auto* unit = circuit->GetTeamUnit(id);
		if (!Current(unit) || unit->GetTask() != task) {
			Forget(id);
			continue;
		}
		if (task->rejected) {
			End(id, "rejected", true);
			continue;
		}
		if (task->failed) {
			Retry(*task, unit);
			continue;
		}
		if (Delivered(*task, unit, frame) && FiresDGun(unit->GetCircuitDef()->IsRoleComm(), unit->HasDGun())) {
			FollowShot(*task, unit, frame);
		}
	}
}

bool WorkerMoves::Dispatched(int id, int frame, bool accepted)
{
	const auto found = active.find(id);
	if (found == active.end()) {
		return false;
	}
	auto& task = *found->second;
	task.rejected = !accepted;
	if (accepted && circuit->IsInitialized()) {
		task.sent = frame;
		Log(workers.at(id), "sent");
	}
	return true;
}

bool WorkerMoves::MoveFailed(int id)
{
	const auto found = active.find(id);
	if (found == active.end() || !circuit->IsInitialized()) {
		return false;
	}
	auto* unit = circuit->GetTeamUnit(id);
	auto& task = *found->second;
	if (!unit || unit->GetTask() != &task) {
		return false;
	}
	// The engine can still report the outgoing work after dispatch.
	if (!task.shot.Active() && Delivered(task, unit, EngineCallback(ai)->Game_getCurrentFrame(ai))) {
		task.failed = true;
	}
	return true;
}

void WorkerMoves::MoveFinished(int id)
{
	const auto found = active.find(id);
	if (found == active.end()) {
		return;
	}
	auto& task = *found->second;
	// Recoil reports only the command topic. A move already in the queue
	// when we sent ours can finish before the replacement reaches the unit.
	if (!task.delivered && task.sent >= 0 && !task.previousMove && !task.shot.Active()) {
		if (auto* unit = circuit->GetTeamUnit(id)) {
			task.origin = unit->GetPos(EngineCallback(ai)->Game_getCurrentFrame(ai));
			task.delivered = true;
		}
	}
	task.previousMove.reset();
}

void WorkerMoves::ShotFinished(int id, int frame)
{
	if (auto found = active.find(id); found != active.end()) {
		found->second->shot.Finished(frame);
	}
}

void WorkerMoves::Working(int id)
{
	const auto found = workers.find(id);
	if (found != workers.end() && found->second.returning) {
		Log(found->second, "work");
		found->second.returning = false;
	}
}

void WorkerMoves::Forget(int id)
{
	End(id, "lost", false);
	workers.erase(id);
	cancelWait.erase(id);
}

void WorkerMoves::HandBack()
{
	while (!active.empty()) {
		End(active.begin()->first, "hand_back", true);
	}
	enabled.clear();
}

bool WorkerMoves::Reachable(CCircuitUnit* unit, springai::AIFloat3& destination)
{
	if (!geom::is_valid(destination)) {
		return false;
	}
	circuit::CTerrainManager::CorrectPosition(destination);
	return circuit->GetTerrainManager()->CanMoveToPos(unit->GetArea(), destination) && orders.CanStand(unit, destination);
}

void WorkerMoves::Send(Task& task, CCircuitUnit* unit)
{
	const int id = unit->GetId();
	const auto* engine = EngineCallback(ai);
	task.sent = -1;
	task.delivered = false;
	task.previousMove.reset();
	if (engine->Unit_getCurrentCommands(ai, id) > 0 && engine->Unit_CurrentCommand_getId(ai, id, 0) == MOVE_COMMAND_ID) {
		task.previousMove = engine->Unit_CurrentCommand_getTag(ai, id, 0);
	}
	task.failed = false;
	try {
		const Marking marking(ai);
		unit->CmdMoveTo(task.destination, 0, INT_MAX);
	} catch (const std::exception& error) {
		task.rejected = true;
		circuit->Garbage(unit, error.what());
		End(id, "rejected", false);
		return;
	}
	if (task.rejected) {
		End(id, "rejected", true);
	}
}

bool WorkerMoves::Delivered(Task& task, CCircuitUnit* unit, int frame)
{
	if (task.sent < 0 || frame < task.sent) {
		return false;
	}
	if (task.delivered) {
		return true;
	}
	const int id = unit->GetId();
	const auto* engine = EngineCallback(ai);
	// A replacement MOVE goes to the front. Until it arrives the unit can
	// still be moving on its old order, even to the same destination.
	float position[3];
	task.delivered = frame - task.sent >= LOST_FRAMES
		|| (engine->Unit_getCurrentCommands(ai, id) > 0
			&& engine->Unit_CurrentCommand_getId(ai, id, 0) == MOVE_COMMAND_ID
			&& task.previousMove != engine->Unit_CurrentCommand_getTag(ai, id, 0)
			&& engine->Unit_CurrentCommand_getParams(ai, id, 0, position, 3) == 3
			&& position[0] == task.destination.x && position[2] == task.destination.z);
	if (task.delivered) {
		task.origin = unit->GetPos(frame);
	}
	return task.delivered;
}

void WorkerMoves::FollowShot(Task& task, CCircuitUnit* unit, int frame)
{
	if (!task.shot.Active() && frame % SECOND_FRAMES != 0) {
		return;
	}
	const int id = unit->GetId();
	const auto* engine = EngineCallback(ai);
	const bool held = GovernorHolds(ai, id);
	const int count = engine->Unit_getCurrentCommands(ai, id);
	bool manual = false, moving = false;
	for (int index = 0; index < count; ++index) {
		const int command = engine->Unit_CurrentCommand_getId(ai, id, index);
		manual |= command == MANUAL_FIRE_COMMAND_ID;
		moving |= command == MOVE_COMMAND_ID;
	}
	if (task.shot.Active()) {
		switch (task.shot.Follow({.frame = frame, .held = held, .queued = manual,
			.reloading = !unit->IsDGunReady(frame, std::numeric_limits<float>::max())})) {
			case DGunShot::Step::NOTHING: return;
			case DGunShot::Step::WITHDRAW:
				GovernorWithdrawOrders(ai, id);
				task.shot = {};
				return;
			case DGunShot::Step::GIVE_AGAIN:
				if (!moving) {
					Send(task, unit);
				}
				return;
		}
	}
	if (held || manual || !moving) {
		return;
	}
	if (!task.weapon) {
		task.weapon = std::make_unique<circuit::CDGunAction>(unit, unit->GetDGunRange());
	}
	task.weapon->SetBlocking(false);
	task.weapon->Update(circuit);
	if (task.weapon->IsBlocking()) {
		task.shot.Fired(frame, 0);
	}
}

void WorkerMoves::Retry(Task& task, CCircuitUnit* unit)
{
	auto base = circuit->GetSetupManager()->GetBasePos();
	if (task.retried || (task.toBase && !task.failed) || !Reachable(unit, base)) {
		End(unit->GetId(), "failed", true);
		return;
	}
	task.destination = base;
	task.toBase = true;
	task.retried = true;
	Log(workers.at(unit->GetId()), "retry");
	Send(task, unit);
}

void WorkerMoves::End(int id, const char* outcome, bool stop)
{
	auto entry = active.extract(id);
	if (entry.empty()) {
		return;
	}
	auto* task = entry.mapped();
	auto& worker = workers.at(id);
	Log(worker, outcome);
	worker.returning = true;
	GovernorWithdrawOrders(ai, id);
	auto* unit = circuit->IsInitialized() ? circuit->GetTeamUnit(id) : nullptr;
	if (unit && unit->GetTask() == task) {
		if (stop && Current(unit)) {
			unit->GetUnit()->Stop(0, INT_MAX);
		}
		task->RemoveAssignee(unit);
	}
	released.push_back(task);
}

void WorkerMoves::Log(const Worker& worker, const char* stage) const
{
	const auto* engine = EngineCallback(ai);
	const int frame = engine->Game_getCurrentFrame(ai);
	events::Event(ai, circuit->GetTeamId(), frame, events::Kind::worker_retreat)
		.Int("unit", worker.id).Int("life", worker.life).Str("role", worker.role).Str("stage", stage);
}

bool WorkerMoves::Current(CCircuitUnit* unit) const
{
	if (!Enabled(unit) || unit->IsDead() || circuit->GetTeamUnit(unit->GetId()) != unit) {
		return false;
	}
	const int id = unit->GetId();
	const auto* engine = EngineCallback(ai);
	return engine->Unit_getTeam(ai, id) == circuit->GetTeamId() && !engine->Unit_isBeingBuilt(ai, id)
		&& engine->Unit_getHealth(ai, id) > 0.f;
}

}  // namespace retreat
}  // namespace reason8
