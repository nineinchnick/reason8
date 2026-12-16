/* Reason8 army control; see ArmyControl.h. GPL-2.0-or-later. */

#include "ArmyControl.h"

#include "Events.h"
#include "Governor.h"

#include "CircuitAI.h"
#include "map/MapManager.h"
#include "module/MilitaryManager.h"
#include "spring/SpringMap.h"
#include "task/IdleTask.h"
#include "task/UnitTask.h"
#include "terrain/TerrainData.h"
#include "terrain/TerrainManager.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <climits>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using circuit::CCircuitUnit;
using circuit::IUnitTask;

constexpr int FRAMES_PER_SECOND = 30;
constexpr int FRAMES_PER_MINUTE = 60 * FRAMES_PER_SECOND;
/* Besides the units created since, every unit of the team is looked at this
 * often, for those that reach the military manager without a creation event
 * of their own (given by an ally): sooner than BARb's idle task gives a unit
 * its first task, 20 frames after the idle one at the earliest. New units
 * are not left to the sweep: the idle task sends one hit below its retreat
 * health into a retreat at once, without that wait. */
constexpr int SWEEP_FRAMES = 10;
/* The most commands to the army from elsewhere logged one by one, per AI;
 * the totals count them all. */
constexpr int FOREIGN_LOGGED = 20;

class PlayerArmy;

/* The task of every unit the controller commands: BARb's player-controlled
 * type, which its managers skip when they reconsider tasks and their
 * watchdogs skip when they look for idle units. */
class ControlTask final : public IUnitTask {
public:
	ControlTask(circuit::ITaskModule* manager, PlayerArmy* army)
		: IUnitTask(manager, Priority::HIGH, Type::PLAYER, -1), army(army) {}

	/* As IUnitTask's, without its CMD_REMOVE of a WAIT: a new unit has none,
	 * and the command would cost an action for every unit taken. */
	void AssignTo(CCircuitUnit* unit) override
	{
		lastTouched = -1;
		manager->GetIdleTask()->RemoveAssignee(unit);
		unit->SetTask(this);
		units.insert(unit);
	}

	void Start(CCircuitUnit*) override {}
	void Update() override {}
	void OnUnitIdle(CCircuitUnit*) override {}
	void OnUnitDamaged(CCircuitUnit*, circuit::CEnemyInfo*) override {}
	void OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*) override;

private:
	PlayerArmy* army;
};

/* Marks the AI's commands while it lives (Governor.h, MarkCommands): the
 * controller's own, which the observer is not to count as BARb's. */
class Marking {
public:
	explicit Marking(int skirmishAIId) : skirmishAIId(skirmishAIId) { MarkCommands(skirmishAIId, true); }
	~Marking() { MarkCommands(skirmishAIId, false); }
	Marking(const Marking&) = delete;
	Marking& operator=(const Marking&) = delete;

private:
	int skirmishAIId;
};

class PlayerArmy final : public ArmyControl {
public:
	PlayerArmy(CCircuitAI* circuit, const char* mode) : circuit(circuit)
	{
		Log(std::string(mode) + ": the bot's own controller commands every mobile unit of BARb's military manager");
		Event(events::Kind::army_control).Str("mode", mode);
		SetCommandObserver(Id(),
			[this](int frame, int topic, const void* data, bool marked) { CommandSent(frame, topic, data, marked); },
			[this](int frame, int topic, const void* data) {
				if (!IsQueuedOrder(topic)) {
					return;
				}
				rejectedUnit = static_cast<const SStopUnitCommand*>(data)->unitId;
				if (controller) {
					controller->OrderRejected(rejectedUnit, frame);
				}
			});
	}

	const std::set<int>& Units() const override { return owned; }

	std::vector<Gesture::Order> Give(const Gesture& gesture) override
	{
		const int frame = Engine()->Game_getCurrentFrame(Id());
		const short options = gesture.queued ? UNIT_COMMAND_OPTION_SHIFT_KEY : 0;
		std::vector<Gesture::Order> given;
		int unreachable = 0;
		const Marking marking(Id());
		for (const Gesture::Order& order : gesture.orders) {
			CCircuitUnit* unit = circuit->GetTeamUnit(order.unitId);
			if (unit == nullptr || unit->IsDead() || !owned.contains(order.unitId) || unit->GetTask() != task) {
				continue;
			}
			springai::AIFloat3 place(order.x, 0.f, order.z);
			circuit::CTerrainManager::CorrectPosition(place);
			place.y = circuit->GetMap()->GetElevationAt(place.x, place.z);
			terrain::SArea* area = unit->GetArea();
			if (area != nullptr && !circuit->GetTerrainManager()->CanMoveToPos(area, place)) {
				place = circuit->GetTerrainManager()->GetMovePosition(area, place);  // the nearest it can reach
				circuit::CTerrainManager::CorrectPosition(place);
				++unreachable;
			}
			rejectedUnit = -1;
			try {
				if (gesture.command == Gesture::Command::ATTACK_MOVE) {
					unit->CmdFightTo(place, options, INT_MAX);
				} else {
					unit->CmdMoveTo(place, options, INT_MAX);
				}
			} catch (const std::exception& e) {
				circuit->Garbage(unit, e.what());  // as BARb's TRY_UNIT
				continue;
			}
			if (rejectedUnit != order.unitId) {
				given.push_back({order.unitId, place.x, place.z});
			}
		}
		++totals.gestures;
		totals.ordersGiven += static_cast<int>(given.size());
		Event(events::Kind::control_gesture, frame)
			.Str("command", gesture.command == Gesture::Command::ATTACK_MOVE ? "attack_move" : "move")
			.Bool("queued", gesture.queued)
			.Int("orders", static_cast<long>(gesture.orders.size()))
			.Int("given", static_cast<long>(given.size()))
			.Int("unreachable", unreachable);
		return given;
	}

	bool Rally(int factoryId, int unitDefId, float& x, float& z) override
	{
		CCircuitUnit* factory = circuit->GetTeamUnit(factoryId);
		circuit::CCircuitDef* leaving = circuit->GetCircuitDef(unitDefId);
		if (factory == nullptr || factory->IsDead() || leaving == nullptr) {
			return false;
		}
		springai::AIFloat3 place(x, 0.f, z);
		circuit::CTerrainManager::CorrectPosition(place);
		place.y = circuit->GetMap()->GetElevationAt(place.x, place.z);
		circuit::CTerrainManager* terrain = circuit->GetTerrainManager();
		terrain::SArea* area = terrain->GetCurrentMapArea(leaving, factory->GetPos(circuit->GetLastFrame())).first;
		if (area != nullptr && !terrain->CanMoveToPos(area, place)) {
			place = terrain->GetMovePosition(area, place);
			circuit::CTerrainManager::CorrectPosition(place);
		}
		if (!SendToFactory(factory, [&place](CCircuitUnit* unit) { unit->CmdMoveTo(place, 0, INT_MAX); })) {
			return false;
		}
		KeepIdleMode(factory, leaving);
		x = place.x;
		z = place.z;
		return true;
	}

	bool ClearRally(int factoryId, int unitDefId) override
	{
		CCircuitUnit* factory = circuit->GetTeamUnit(factoryId);
		if (factory == nullptr || factory->IsDead()) {
			return false;
		}
		if (!SendToFactory(factory, [](CCircuitUnit* unit) { unit->CmdStop(0, INT_MAX); })) {
			return false;
		}
		KeepIdleMode(factory, circuit->GetCircuitDef(unitDefId));
		return true;
	}

	void SetController(std::unique_ptr<ArmyController> next) { controller = std::move(next); }

	bool Ready() const { return circuit->IsInitialized() && circuit->GetMilitaryManager() != nullptr; }

	void Update(int frame)
	{
		CloseMinutes(frame);
		circuit::CMilitaryManager* military = circuit->GetMilitaryManager();
		if (task == nullptr) {
			task = new ControlTask(military, this);  // its first reference is ours
		}
		CheckOwned(frame);
		for (auto id = created.begin(); id != created.end();) {
			CCircuitUnit* unit = circuit->GetTeamUnit(*id);
			const bool beingBuilt = unit != nullptr && !unit->IsDead()
				&& (unit->GetTask() == nullptr || unit->GetTask()->GetType() == IUnitTask::Type::NIL);
			if (beingBuilt) {
				++id;
				continue;
			}
			TryTake(unit, frame);
			id = created.erase(id);
		}
		if (lastSweep < 0 || frame - lastSweep >= SWEEP_FRAMES) {
			lastSweep = frame;
			for (const auto& [unitId, unit] : circuit->GetTeamUnits()) {
				TryTake(unit, frame);
			}
		}
		if (controller) {
			controller->Update(frame, *this);
		}
	}

	void UnitCreated(int unitId)
	{
		created.insert(unitId);
		UnitChanged(unitId, UnitChange::CREATED);
	}

	void UnitChanged(int unitId, UnitChange change)
	{
		if (controller) {
			controller->UnitChanged(unitId, change, Engine()->Game_getCurrentFrame(Id()));
		}
	}

	void EnemySight(int enemyId, bool inSight)
	{
		if (controller) {
			controller->EnemySight(enemyId, inSight, Engine()->Game_getCurrentFrame(Id()));
		}
	}

	void UnitDamaged(const UnitDamage& damage)
	{
		if (controller) {
			controller->UnitDamaged(damage, Engine()->Game_getCurrentFrame(Id()));
		}
	}

	/* Whether a unit that failed to move is the task's, for the controller
	 * alone to answer. */
	bool MoveFailed(int unitId)
	{
		if (!owned.contains(unitId)) {
			return false;
		}
		++totals.moveFailed;
		++minute.moveFailed;
		if (controller) {
			controller->MoveFailed(unitId, *this);
		}
		return true;
	}

	/* A unit of the task is destroyed or given away. */
	void UnitGone(int unitId)
	{
		if (owned.erase(unitId) > 0) {
			++totals.gone;
			++minute.gone;
		}
	}

	void Release()
	{
		const int frame = Engine()->Game_getCurrentFrame(Id());
		SetCommandObserver(Id(), nullptr);
		if (controller) {
			controller->Release(frame);
		}
		LogMinute(frame, true);
		Log("totals: taken " + std::to_string(totals.taken) + ", left the task " + std::to_string(totals.left) + ", gone "
			+ std::to_string(totals.gone) + ", held at the end " + std::to_string(owned.size()) + "; orders withdrawn from "
			+ "the governor " + std::to_string(totals.withdrawn) + "; commands to them from elsewhere: orders "
			+ std::to_string(totals.foreignOrders) + ", settings " + std::to_string(totals.foreignSettings)
			+ "; moves failed " + std::to_string(totals.moveFailed) + "; gestures "
			+ std::to_string(totals.gestures) + " (" + std::to_string(totals.ordersGiven) + " orders)");
		Event(events::Kind::control_totals, frame)
			.Int("taken", totals.taken)
			.Int("left", totals.left)
			.Int("gone", totals.gone)
			.Int("held_at_end", static_cast<long>(owned.size()))
			.Int("withdrawn", totals.withdrawn)
			.Int("foreign_orders", totals.foreignOrders)
			.Int("foreign_settings", totals.foreignSettings)
			.Int("move_failed", totals.moveFailed)
			.Int("gestures", totals.gestures)
			.Int("orders_given", totals.ordersGiven);
		owned.clear();
		if (task != nullptr) {
			task->Release();  // its units are BARb's to delete, and it touches none of them
			task = nullptr;
		}
	}

private:
	struct Counts {
		long taken = 0;
		long left = 0;
		long gone = 0;
		long withdrawn = 0;
		long foreignOrders = 0;
		long foreignSettings = 0;
		long moveFailed = 0;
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

	/* BARb gives a new factory idle mode 0 (aircraft fly when idle), which the
	 * factory hands to every unit it makes; a rally order without shift
	 * replaces it, so a factory of units that fly gets it again, after. */
	void KeepIdleMode(CCircuitUnit* factory, const circuit::CCircuitDef* leaving)
	{
		if (leaving == nullptr || !leaving->IsAbleToFly()) {
			return;
		}
		SendToFactory(factory, [](CCircuitUnit* unit) { unit->GetUnit()->SetIdleMode(0, UNIT_COMMAND_OPTION_SHIFT_KEY); });
	}

	/* Sends one command to a factory as the controller's own (marked); false
	 * when the engine refused it. */
	template <typename Send>
	bool SendToFactory(CCircuitUnit* factory, Send send)
	{
		const Marking marking(Id());
		rejectedUnit = -1;
		try {
			send(factory);
		} catch (const std::exception& e) {
			circuit->Garbage(factory, e.what());  // as BARb's TRY_UNIT
			return false;
		}
		return rejectedUnit != factory->GetId();
	}

	/* Takes a mobile unit of BARb's military manager that has a task (it is
	 * finished) and is not in ours yet. */
	void TryTake(CCircuitUnit* unit, int frame)
	{
		circuit::CMilitaryManager* military = circuit->GetMilitaryManager();
		if (unit == nullptr || unit->IsDead() || unit->GetManager() != military || !unit->GetCircuitDef()->IsMobile()) {
			return;
		}
		IUnitTask* current = unit->GetTask();
		// another player-controlled task is the game's (a unit whose AI control a
		// gadget turned off), not BARb's to give away
		if (current == nullptr || current == task || current->GetType() == IUnitTask::Type::NIL
			|| current->GetType() == IUnitTask::Type::PLAYER) {
			return;
		}
		const int unitId = unit->GetId();
		const int withdrawn = GovernorWithdrawOrders(Id(), unitId);  // the first task's orders, not sent yet
		{
			const Marking marking(Id());  // what leaving its task sends is part of the takeover
			military->AssignTask(unit, task);  // out of its task, into ours
		}
		owned.insert(unitId);
		++totals.taken;
		++minute.taken;
		totals.withdrawn += withdrawn;
		minute.withdrawn += withdrawn;
		if (current->GetType() != IUnitTask::Type::IDLE || withdrawn > 0) {
			Event(events::Kind::control_taken_late, frame)
				.Int("unit", unitId)
				.Str("unit_def", unit->GetCircuitDef()->GetDef()->GetName())
				.Int("task_type", static_cast<int>(current->GetType()))
				.Int("withdrawn", withdrawn);
		}
	}

	/* Whether every unit taken is still in the task: one that is not left it
	 * (BARb, or a game rule, gave it another task), and is taken again by the
	 * next sweep if it can be. */
	void CheckOwned(int frame)
	{
		for (auto id = owned.begin(); id != owned.end();) {
			CCircuitUnit* unit = circuit->GetTeamUnit(*id);
			if (unit == nullptr || unit->IsDead()) {
				++totals.gone;
				++minute.gone;
				id = owned.erase(id);
				continue;
			}
			if (unit->GetTask() == task) {
				++id;
				continue;
			}
			++totals.left;
			++minute.left;
			Log("unit " + std::to_string(*id) + " left the control task");
			Event(events::Kind::control_left, frame)
				.Int("unit", *id)
				.Str("unit_def", unit->GetCircuitDef()->GetDef()->GetName())
				.Int("task_type", unit->GetTask() == nullptr ? -1 : static_cast<int>(unit->GetTask()->GetType()));
			id = owned.erase(id);
		}
	}

	/* A command that goes to the engine now: one to a unit of the task that
	 * the controller did not give came from elsewhere. */
	void CommandSent(int frame, int topic, const void* data, bool marked)
	{
		const int unitId = static_cast<const SStopUnitCommand*>(data)->unitId;
		if (!owned.contains(unitId)) {
			return;
		}
		if (marked) {
			if (controller && IsQueuedOrder(topic)) {
				controller->OrderSent(unitId, frame);
			}
			return;
		}
		CloseMinutes(frame);  // a held command can go out before this frame's update
		const bool order = IsQueuedOrder(topic);
		if (order) {
			++totals.foreignOrders;
			++minute.foreignOrders;
		} else {
			++totals.foreignSettings;
			++minute.foreignSettings;
		}
		if (foreignLogged < FOREIGN_LOGGED) {
			++foreignLogged;
			Event(events::Kind::control_foreign, frame).Int("unit", unitId).Int("topic", topic).Bool("order", order);
		}
	}

	void CloseMinutes(int frame)
	{
		while (minuteIndex < frame / FRAMES_PER_MINUTE) {
			LogMinute(frame, false);
		}
	}

	void LogMinute(int frame, bool part)
	{
		++minuteIndex;
		Event(events::Kind::control_minute, frame)
			.Int("minute", minuteIndex)
			.Bool("part", part)
			.Int("units", static_cast<long>(owned.size()))
			.Int("taken", minute.taken)
			.Int("left", minute.left)
			.Int("gone", minute.gone)
			.Int("withdrawn", minute.withdrawn)
			.Int("foreign_orders", minute.foreignOrders)
			.Int("foreign_settings", minute.foreignSettings)
			.Int("move_failed", minute.moveFailed);
		minute = Counts();
	}

	CCircuitAI* circuit;
	ControlTask* task = nullptr;
	std::unique_ptr<ArmyController> controller;
	std::set<int> owned;                        // the units in the task
	std::unordered_set<int> created;            // created, not finished yet
	int rejectedUnit = -1;  // the engine can reject synchronously inside CmdMoveTo
	int lastSweep = -1;
	int foreignLogged = 0;
	int minuteIndex = 0;
	Counts minute;
	struct : Counts {
		long gestures = 0;
		long ordersGiven = 0;
	} totals;
};

void ControlTask::OnUnitDestroyed(CCircuitUnit* unit, circuit::CEnemyInfo*)
{
	army->UnitGone(unit->GetId());
	RemoveAssignee(unit);
}

std::unordered_map<int, std::unique_ptr<PlayerArmy>> armies;

PlayerArmy* Find(int skirmishAIId)
{
	const auto found = armies.find(skirmishAIId);
	return found == armies.end() || !found->second->Ready() ? nullptr : found->second.get();
}

}  // namespace

void StartArmyControl(CCircuitAI* circuit)
{
	const int id = circuit->GetSkirmishAIId();
	ArmyControlMode mode;
	ParseArmyControl(EngineCallback(id)->SkirmishAI_OptionValues_getValueByKey(id, ARMY_CONTROL_OPTION), mode);
	if (mode == ArmyControlMode::PLAYER) {
		armies[id] = std::make_unique<PlayerArmy>(circuit, "player");
	} else if (mode == ArmyControlMode::GENERAL) {
		armies[id] = std::make_unique<PlayerArmy>(circuit, "general");
	}
}

ArmyControl* FindArmyControl(int skirmishAIId)
{
	return Find(skirmishAIId);
}

void SetArmyController(int skirmishAIId, std::unique_ptr<ArmyController> controller)
{
	const auto found = armies.find(skirmishAIId);
	if (found != armies.end()) {
		found->second->SetController(std::move(controller));
	}
}

void ArmyControlUpdate(int skirmishAIId, int frame)
{
	if (PlayerArmy* army = Find(skirmishAIId)) {
		army->Update(frame);
	}
}

void ArmyControlUnitCreated(int skirmishAIId, int unitId)
{
	const auto found = armies.find(skirmishAIId);
	if (found != armies.end()) {
		found->second->UnitCreated(unitId);
	}
}

void ArmyControlUnitChanged(int skirmishAIId, int unitId, UnitChange change)
{
	if (PlayerArmy* army = Find(skirmishAIId)) {
		army->UnitChanged(unitId, change);
	}
}

void ArmyControlEnemySight(int skirmishAIId, int enemyId, bool inSight)
{
	if (PlayerArmy* army = Find(skirmishAIId)) {
		army->EnemySight(enemyId, inSight);
	}
}

void ArmyControlUnitDamaged(int skirmishAIId, const UnitDamage& damage)
{
	if (PlayerArmy* army = Find(skirmishAIId)) {
		army->UnitDamaged(damage);
	}
}

bool ArmyControlMoveFailed(int skirmishAIId, int unitId)
{
	PlayerArmy* army = Find(skirmishAIId);
	return army != nullptr && army->MoveFailed(unitId);
}

void ReleaseArmyControl(int skirmishAIId)
{
	const auto found = armies.find(skirmishAIId);
	if (found == armies.end()) {
		return;
	}
	found->second->Release();
	armies.erase(found);
}

}  // namespace reason8
