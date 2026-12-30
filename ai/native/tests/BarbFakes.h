/* Small stand-ins for the parts of BARb (CircuitAI) that ArmyControl.cpp,
 * GeneralController.cpp and the patched AIExport.cpp use, so that tests can run
 * them without BARb or an engine. Each does what BARb's own does as far as these
 * files can tell. CMakeLists.txt makes the headers they include from this file.
 *
 * GPL-2.0-or-later. */

#ifndef REASON8_TESTS_BARB_FAKES_H
#define REASON8_TESTS_BARB_FAKES_H

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace springai {

struct AIFloat3 {
	float x = 0.f, y = 0.f, z = 0.f;
};

struct OOAICallback {
	const SSkirmishAICallback* engine = nullptr;
	int skirmishAIId = -1;
};

struct WrappOOAICallback {
	static OOAICallback* GetInstance(const SSkirmishAICallback* engine, int skirmishAIId)
	{
		return new OOAICallback{engine, skirmishAIId};
	}
};

}  // namespace springai

namespace geom {

inline bool is_valid(const springai::AIFloat3& place) { return place.x >= 0.f; }

}  // namespace geom

namespace terrain {

struct SArea {};

}  // namespace terrain

namespace circuit {

class CCircuitAI;
class CCircuitUnit;
class CEnemyInfo;
class IUnitTask;

class CProfiler {
public:
	static CProfiler& GetInstance()
	{
		static CProfiler profiler;
		return profiler;
	}
	void InitNames(int) {}
	void ReleaseNames(int) {}
};

struct UnitDef {
	std::string name;
	const char* GetName() const { return name.c_str(); }
};

class CCircuitDef {
public:
	CCircuitDef(std::string name, bool mobile) : def{std::move(name)}, mobile(mobile) {}
	bool IsRoleComm() const { return def.name == "armcom"; }
	bool IsMobile() const { return mobile; }
	bool IsAbleToFly() const { return false; }
	UnitDef* GetDef() { return &def; }

private:
	UnitDef def;
	bool mobile;
};

/* A manager and the idle task new and released units wait in. */
class ITaskModule {
public:
	explicit ITaskModule(CCircuitAI* circuit);
	virtual ~ITaskModule();
	ITaskModule(const ITaskModule&) = delete;
	ITaskModule& operator=(const ITaskModule&) = delete;
	IUnitTask* GetIdleTask() const { return idleTask; }
	CCircuitAI* GetCircuit() const { return circuit; }
	void AssignTask(CCircuitUnit* unit, IUnitTask* task);

private:
	CCircuitAI* circuit;
	IUnitTask* idleTask;
};

class IUnitTask {
public:
	enum class Priority : char { LOW, NORMAL, HIGH };
	enum class Type : char { NIL, PLAYER, IDLE, WAIT, RETREAT, BUILDER, FACTORY, FIGHTER };

	IUnitTask(ITaskModule* manager, Priority, Type type, int) : manager(manager), type(type) { ++alive; }
	void AddRef() { ++references; }
	void Release()
	{
		if (--references == 0) {
			delete this;
		}
	}
	virtual void AssignTo(CCircuitUnit* unit);
	virtual void RemoveAssignee(CCircuitUnit* unit);
	virtual void Start(CCircuitUnit*) {}
	virtual void Update() {}
	virtual void OnUnitIdle(CCircuitUnit*) {}
	virtual void OnUnitMoveFailed(CCircuitUnit*) { ++moveFailures; }
	int moveFailures = 0;
	virtual void OnUnitDamaged(CCircuitUnit*, CEnemyInfo*) {}
	virtual void OnUnitDestroyed(CCircuitUnit*, CEnemyInfo*) {}
	const std::set<CCircuitUnit*>& GetAssignees() const { return units; }
	Type GetType() const { return type; }
	ITaskModule* GetManager() const { return manager; }

	inline static int alive = 0;  // tasks not freed yet

protected:
	virtual ~IUnitTask() { --alive; }

	ITaskModule* manager;
	std::set<CCircuitUnit*> units;
	int lastTouched = -1;

private:
	Type type;
	int references = 1;
};

class CIdleTask final : public IUnitTask {
public:
	explicit CIdleTask(ITaskModule* manager) : IUnitTask(manager, Priority::NORMAL, Type::IDLE, -1) {}
	void AssignTo(CCircuitUnit* unit) override;
	void RemoveAssignee(CCircuitUnit* unit) override { units.erase(unit); }
};

class CCircuitUnit {
public:
	CCircuitUnit(CCircuitAI* circuit, int id, CCircuitDef* def, ITaskModule* manager)
		: circuit(circuit), id(id), def(def), manager(manager) {}
	int GetId() const { return id; }
	bool IsDead() const { return false; }
	ITaskModule* GetManager() const { return manager; }
	CCircuitDef* GetCircuitDef() const { return def; }
	IUnitTask* GetTask() const { return task; }
	void SetTask(IUnitTask* next) { task = next; }
	terrain::SArea* GetArea() const { return nullptr; }
	float GetHealthPercent() const { return 1.f; }
	bool IsDisarmed(int) const { return disarmed; }
	bool HasDGun() const { return armed; }
	bool IsDGunReady(int, float) const { return ready; }
	float GetDGunRange() const { return 240.f; }
	CCircuitUnit* GetUnit() { return this; }
	void Stop(short options, int timeout);
	springai::AIFloat3 GetPos(int) const { return position; }
	springai::AIFloat3 position{};
	bool disarmed = false, armed = false, ready = true;
	bool throwOnMove = false;
	bool IsAttrNoRepair() const { return false; }
	void CmdMoveTo(const springai::AIFloat3& place, short options, int timeOut);
	void CmdFightTo(const springai::AIFloat3& place, short options, int timeOut);

private:
	CCircuitAI* circuit;
	int id;
	CCircuitDef* def;
	ITaskModule* manager;
	IUnitTask* task = nullptr;
};

class CDGunAction {
public:
	CDGunAction(CCircuitUnit* unit, float reach) : unit(unit) { range = reach; }
	void SetBlocking(bool value) { blocking = value; }
	bool IsBlocking() const { return blocking; }
	void Update(CCircuitAI*)
	{
		++attempts;
		blocking = unit->ready;
	}

	inline static float range = 0.f;
	inline static int attempts = 0;

private:
	CCircuitUnit* unit;
	bool blocking = false;
};

#define INFL_EPS 0.01f
struct CInfluenceMap {
	float enemy = 0.f;
	float GetEnemyInflAt(const springai::AIFloat3&) const { return enemy; }
};

class CMilitaryManager final : public ITaskModule {
	using ITaskModule::ITaskModule;
};

struct IBuilderTask {
	using Priority = IUnitTask::Priority;
};

struct TaskB {
	static TaskB Repair(IBuilderTask::Priority, CCircuitUnit*) { return {}; }
};

struct CBuilderManager : ITaskModule {
	using ITaskModule::ITaskModule;
	int repairs = 0;
	IUnitTask* GetRepairTask(int) const { return repairs ? GetIdleTask() : nullptr; }
	void Enqueue(const TaskB&) { ++repairs; }
};

struct CFactoryManager {
	springai::AIFloat3 haven{-1.f, 0.f, 0.f};
	springai::AIFloat3 GetClosestHaven(CCircuitUnit*) const { return haven; }
};

struct CSetupManager {
	springai::AIFloat3 GetBasePos() const { return {}; }
};

struct CMap {
	float GetElevationAt(float, float) const { return 0.f; }
};

struct CTerrainManager {
	static void CorrectPosition(springai::AIFloat3&) {}
	bool CanMoveToPos(terrain::SArea*, const springai::AIFloat3&) const { return true; }
	springai::AIFloat3 GetMovePosition(terrain::SArea*, const springai::AIFloat3& place) const { return place; }
};

class CCircuitAI {
public:
	explicit CCircuitAI(springai::OOAICallback* callback)
		: engine(callback->engine), id(callback->skirmishAIId), teamId(engine->SkirmishAI_getTeamId(id))
	{
		++alive;
	}
	~CCircuitAI()
	{
		Release();
		--alive;
	}
	CCircuitAI(const CCircuitAI&) = delete;
	CCircuitAI& operator=(const CCircuitAI&) = delete;

	int HandleEvent(int topic, const void* data) { return onEvent ? onEvent(*this, topic, data) : 0; }

	void Init()
	{
		military = std::make_unique<CMilitaryManager>(this);
		initialized = true;
	}

	/* What is left of the AI after a resignation, and at the end of the game. */
	void Release()
	{
		initialized = false;
		units.clear();
		military.reset();
	}

	CCircuitUnit* AddUnit(int unitId, CCircuitDef* def, ITaskModule* manager = nullptr)
	{
		if (!manager) {
			manager = military.get();
		}
		auto& unit = units[unitId];
		owned[unitId] = std::make_unique<CCircuitUnit>(this, unitId, def, manager);
		unit = owned[unitId].get();
		manager->GetIdleTask()->AssignTo(unit);
		return unit;
	}

	/* The unit is another team's now, or destroyed. */
	void RemoveUnit(int unitId)
	{
		CCircuitUnit* unit = GetTeamUnit(unitId);
		if (unit == nullptr) {
			return;
		}
		unit->GetTask()->OnUnitDestroyed(unit, nullptr);
		unit->GetTask()->RemoveAssignee(unit);
		units.erase(unitId);
		owned.erase(unitId);
	}

	bool IsInitialized() const { return initialized; }
	int GetSkirmishAIId() const { return id; }
	int GetTeamId() const { return teamId; }
	const SSkirmishAICallback* Engine() const { return engine; }
	CMilitaryManager* GetMilitaryManager() const { return military.get(); }
	CBuilderManager* GetBuilderManager() { return &builders; }
	CFactoryManager* GetFactoryManager() { return &factories; }
	CSetupManager* GetSetupManager() { return &setup; }
	CTerrainManager* GetTerrainManager() { return &terrain; }
	CInfluenceMap* GetInflMap() { return &influence; }
	CMap* GetMap() { return &map; }
	const std::map<int, CCircuitUnit*>& GetTeamUnits() const { return units; }
	CCircuitUnit* GetTeamUnit(int unitId) const
	{
		const auto found = units.find(unitId);
		return found == units.end() ? nullptr : found->second;
	}
	void Garbage(CCircuitUnit* unit, const char*) { garbage = unit; }
	CCircuitUnit* garbage = nullptr;

	inline static std::function<int(CCircuitAI&, int, const void*)> onEvent;
	inline static int alive = 0;  // AIs not deleted yet

private:
	const SSkirmishAICallback* engine;
	int id;
	int teamId;
	bool initialized = false;
	std::unique_ptr<CMilitaryManager> military;
	CBuilderManager builders{this};
	CFactoryManager factories;
	CSetupManager setup;
	CTerrainManager terrain;
	CMap map;
	CInfluenceMap influence;
	std::map<int, CCircuitUnit*> units;
	std::map<int, std::unique_ptr<CCircuitUnit>> owned;
};

inline ITaskModule::ITaskModule(CCircuitAI* circuit) : circuit(circuit), idleTask(new CIdleTask(this)) {}
inline ITaskModule::~ITaskModule() { idleTask->Release(); }

inline void ITaskModule::AssignTask(CCircuitUnit* unit, IUnitTask* task)
{
	unit->GetTask()->RemoveAssignee(unit);
	task->AssignTo(unit);
	task->Start(unit);
}

inline void IUnitTask::AssignTo(CCircuitUnit* unit)
{
	manager->GetIdleTask()->RemoveAssignee(unit);
	unit->SetTask(this);
	units.insert(unit);
}

inline void IUnitTask::RemoveAssignee(CCircuitUnit* unit)
{
	units.erase(unit);
	manager->GetIdleTask()->AssignTo(unit);
}

inline void CIdleTask::AssignTo(CCircuitUnit* unit)
{
	unit->SetTask(this);
	units.insert(unit);
}

inline void CCircuitUnit::Stop(short options, int timeout)
{
	SStopUnitCommand command{id, -1, options, timeout};
	circuit->Engine()->Engine_handleCommand(circuit->GetSkirmishAIId(), COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_STOP, &command);
}

inline void CCircuitUnit::CmdMoveTo(const springai::AIFloat3& place, short options, int timeOut)
{
	if (throwOnMove) {
		throw std::runtime_error("unit no longer available");
	}
	float position[3] = {place.x, place.y, place.z};
	SMoveUnitCommand command{id, -1, options, timeOut, position};
	circuit->Engine()->Engine_handleCommand(circuit->GetSkirmishAIId(), COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_MOVE, &command);
}

inline void CCircuitUnit::CmdFightTo(const springai::AIFloat3& place, short options, int timeOut)
{
	float position[3] = {place.x, place.y, place.z};
	SFightUnitCommand command{id, -1, options, timeOut, position};
	circuit->Engine()->Engine_handleCommand(circuit->GetSkirmishAIId(), COMMAND_TO_ID_ENGINE, -1, COMMAND_UNIT_FIGHT, &command);
}

}  // namespace circuit

#endif  // REASON8_TESTS_BARB_FAKES_H
