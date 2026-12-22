/* Execution of the player's assigned ground groups. GPL-2.0-or-later. */
#include "OfficerController.h"

#include "ControlInputs.h"
#include "ControlSetup.h"
#include "EnemyUnits.h"
#include "Governor.h"
#include "Sha256.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <tuple>

namespace reason8 {
namespace {
int TileOf(OfficerPoint point)
{
	return static_cast<int>(point.x / OfficerInputs::cellSize) + 64 * static_cast<int>(point.z / OfficerInputs::cellSize);
}
}  // namespace

bool OfficerController::Load(int id, const std::string& folder, std::string& error) try
{
	ai = id;
	timingDraws.seed(164u + static_cast<unsigned>(id));
	engine = EngineCallback(ai);
	const char* logging = engine->SkirmishAI_OptionValues_getValueByKey(ai, "log_inputs");
	logInputs = logging && std::strcmp(logging, "on") == 0;
	Json::Value manifest, observations;
	const auto path = folder + "/officer.onnx";
	if (!ReadJson(folder + "/manifest.json", manifest, error)
		|| !ReadJson(folder + "/observations.json", observations, error)) {
		return false;
	}
	if (manifest["format"] != "reason8.officer/2" || manifest["features"].size() != OfficerInputs::features
		|| manifest["cell"].asInt() != OfficerInputs::cellSize || HashOf(path).sha256 != manifest["sha256"].asString()) {
		error = "officer manifest mismatch in " + folder;
		return false;
	}
	const auto& map = observations["maps"][engine->Map_getName(ai)];
	columns = map["columns"].asInt();
	rows = map["rows"].asInt();
	if (columns != engine->Map_getWidth(ai) / 16 || rows != engine->Map_getHeight(ai) / 16
		|| map["ground"].size() != static_cast<unsigned>(rows * columns) || map["regions"].size() != map["ground"].size()) {
		error = "missing or incompatible officer terrain in " + folder;
		return false;
	}
	for (const auto& value : map["ground"]) {
		passable.push_back(value.asFloat());
	}
	for (const auto& value : map["regions"]) {
		regions.push_back(value.asInt());
	}
	std::vector<int> definitions(engine->getUnitDefs(ai, nullptr, 0));
	engine->getUnitDefs(ai, definitions.data(), static_cast<int>(definitions.size()));
	for (int def : definitions) {
		const char* name = engine->UnitDef_getName(ai, def);
		const auto& entry = observations["units"][name ? name : ""];
		const auto kind = entry["class"].asString();
		types[def] = {
			.fighter = kind == "raider" || kind == "assault" || kind == "artillery" || kind == "antiair" || kind == "support",
			.moves = entry["moves"].asBool(),
			.commander = kind == "commander",
			.factory = kind == "factory",
			.extractor = entry["extractor"].asBool(),
			.metal = entry["metal"].asFloat(),
			.speed = entry["speed"].asFloat(),
			.range = entry["range"].asFloat(),
			.repair = engine->UnitDef_isAbleToRepair(ai, def) ? engine->UnitDef_getBuildSpeed(ai, def) : 0.f,
		};
	}
	return model.Load(path, error);
} catch (const std::exception& exception) {
	error = exception.what();
	return false;
}

bool OfficerController::Committed(int unit) const
{
	const auto found = orders.find(unit);
	return found != orders.end() && (GovernorHolds(ai, unit) || found->second.tactical);
}

void OfficerController::Assign(int unit, int frame, const OfficerAssignment& task)
{
	if (types[engine->Unit_getDef(ai, unit)].fighter) {
		orders[unit] = {frame, task, GovernorHolds(ai, unit) ? frame : -1};
	}
}

void OfficerController::Forget(int unit)
{
	orders.erase(unit);
	history.erase(unit);
	queues.erase(unit);
	damaged.erase(unit);
}

// The replay clock advances on any change to the rounded queue, including
// a changed attack target and the transition to an empty queue.
void OfficerController::ObserveQueues(int frame, const ArmyControl& control)
{
	for (int unit : control.Units()) {
		auto& queue = queues[unit];
		commands.clear();
		std::optional<OfficerPoint> heading;
		const int count = engine->Unit_getCurrentCommands(ai, unit);
		if (count == 0 && Owns(unit) && !GovernorHolds(ai, unit)) {
			orders.at(unit).tactical = false;
		}
		for (int index = 0; index < count; ++index) {
			const int cmd = engine->Unit_CurrentCommand_getId(ai, unit, index);
			const int size = engine->Unit_CurrentCommand_getParams(ai, unit, index, nullptr, 0);
			if (size < 0) {
				continue;
			}
			commands.push_back(static_cast<float>(cmd));
			commands.push_back(static_cast<float>(size));
			const auto start = commands.size();
			commands.resize(start + size);
			engine->Unit_CurrentCommand_getParams(ai, unit, index, commands.data() + start, size);
			for (auto i = start; i < commands.size(); ++i) {
				commands[i] = std::nearbyint(commands[i]);
			}
			if ((cmd == 10 || cmd == 16) && size >= 3) {
				heading = {commands[start], commands[start + 2]};
			}
		}
		if (commands != queue.commands) {
			queue.commands.swap(commands);
			queue.frame = frame;
			queue.heading = heading;
		}
	}
}

void OfficerController::Damaged(const UnitDamage& hit)
{
	if (hit.damage <= 0) {
		return;
	}
	damaged.insert(hit.unitId);
	const Type& type = types[engine->Unit_getDef(ai, hit.unitId)];
	damage.commanderDamage += type.commander ? hit.damage : 0;
	damage.factoryDamage += type.factory ? hit.damage : 0;
	damage.extractorDamage += type.extractor ? hit.damage : 0;
}

void OfficerController::Resolved(int unit, int frame, const char* outcome)
{
	auto found = orders.find(unit);
	if (found == orders.end()) {
		return;
	}
	int& pending = found->second.pending;
	if (pending >= 0 || std::strcmp(outcome, "sent") != 0) {
		Log(std::string(outcome) + " " + std::to_string(frame) + " " + std::to_string(unit) + " "
			+ std::to_string(pending < 0 ? 0 : frame - pending));
	}
	pending = -1;
	if (std::strcmp(outcome, "sent") != 0) {
		found->second.tactical = false;
	}
}

std::vector<OfficerController::Dispatch> OfficerController::Update(const Frame& frame, ArmyControl& control)
{
	const auto started = std::chrono::steady_clock::now();
	Observe(frame);
	std::map<std::tuple<int, int, int>, std::vector<int>> groups;
	std::vector<Dispatch> sent;
	std::erase_if(orders, [&](const auto& item) { return !control.Units().contains(item.first); });
	// Keep the preceding second even for the first observation after assignment.
	for (int unit : control.Units()) {
		if (!Owns(unit)
			&& types[engine->Unit_getDef(ai, unit)].fighter) {
			Member(unit, frame.number);
		}
	}
	for (const auto& [unit, order] : orders) {
		groups[{order.frame, order.task.cellX, order.task.cellZ}].push_back(unit);
	}
	Batches batches;
	for (const auto& [key, ids] : groups) {
		Run(ids, frame, batches);
	}
	for (const auto& [key, gesture] : batches) {
		Send(gesture, std::get<0>(key), frame, control, sent);
	}
	damaged.clear();
	damage = {};
	const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
	Log("update " + std::to_string(frame.number) + " " + std::to_string(groups.size()) + " "
		+ std::to_string(sent.size()) + " " + std::to_string(ms));
	return sent;
}

void OfficerController::Observe(const Frame& frame)
{
	tiles.clear();
	crews.clear();
	for (int unit : frame.friends) {
		const int def = engine->Unit_getDef(ai, unit);
		if (def < 0 || engine->Unit_isBeingBuilt(ai, unit) || engine->Unit_getHealth(ai, unit) <= 0) {
			continue;
		}
		const auto& type = types[def];
		const auto point = Position(unit);
		if (type.repair > 0) {
			crews.push_back({unit, point, type.repair});
		}
		if (type.fighter) {
			auto& tile = tiles[TileOf(point)];
			tile.friendly += type.metal;
			tile.front.x += point.x;
			tile.front.z += point.z;
			++tile.count;
		}
	}
	std::set<int> sightNow, radarNow;
	std::map<int, std::set<int>> current;
	for (int unit : frame.enemies) {
		const int tile = TileOf(Position(unit));
		if (!InSight(engine, ai, unit)) {
			radarNow.insert(unit);
			if (!blips.contains(unit)) {
				radar[tile] = frame.number;
			}
			continue;
		}
		sightNow.insert(unit);
		if (!visible.contains(unit)) {
			seen[tile] = frame.number;
		}
		const auto& type = types[engine->Unit_getDef(ai, unit)];
		if (!type.moves || engine->Unit_isBeingBuilt(ai, unit)) {
			continue;
		}
		current[tile].insert(unit);
		tiles[tile].hostile += type.metal;
		tiles[tile].reach = std::max(tiles[tile].reach, type.range);
	}
	changedTiles.clear();
	for (const auto& [tile, ids] : current) {
		if (!threats.contains(tile) || threats.at(tile) != ids) {
			changedTiles.insert(tile);
		}
	}
	for (const auto& [tile, ids] : threats) {
		if (!current.contains(tile)) {
			changedTiles.insert(tile);
		}
	}
	threats.swap(current);
	visible.swap(sightNow);
	blips.swap(radarNow);
}

OfficerMember OfficerController::Member(int unit, int frame)
{
	OfficerMember member;
	member.position = Position(unit);
	const int tile = TileOf(member.position);
	const auto& type = types[engine->Unit_getDef(ai, unit)];
	member.healthPercent = control::ExportHealth(engine->Unit_getHealth(ai, unit), engine->Unit_getMaxHealth(ai, unit));
	member.speed = type.speed;
	member.weaponRange = type.range;
	const auto& queue = queues[unit];
	member.order = queue.heading;
	if (queue.frame >= 0) {
		member.queueAgeFrames = frame - queue.frame;
	}
	auto [previous, fresh] = history.try_emplace(unit);
	auto& last = previous->second;
	if (!fresh) {
		member.displacement = {member.position.x - last.position.x, member.position.z - last.position.z};
		member.lostPercent = last.health - member.healthPercent;
	}
	last = {member.position, member.healthPercent};
	const Tile& local = tiles[tile];
	if (local.count) {
		member.alliedFront = {std::round(local.front.x / local.count), std::round(local.front.z / local.count)};
	}
	member.friendlyMetal = local.friendly;
	member.hostileMetal = local.hostile;
	member.hostileRange = local.reach;
	if (seen.contains(tile)) {
		member.sightAgeFrames = frame - seen.at(tile);
	}
	if (radar.contains(tile)) {
		member.radarAgeFrames = frame - radar.at(tile);
	}
	const float x = (tile % 64 + 0.5f) * OfficerInputs::cellSize;
	const float z = (tile / 64 + 0.5f) * OfficerInputs::cellSize;
	const int source = Ground(member.position);
	member.ground = member.route = passable[source];
	const auto closest = std::ranges::min_element(crews, {}, [=](const Crew& crew) {
		const float dx = crew.position.x - x, dz = crew.position.z - z;
		return std::pair{dx * dx + dz * dz, crew.id};
	});
	if (closest != crews.end()) {
		member.repair = closest->position;
		member.repairPower = closest->power;
		member.connected = regions[source] && regions[source] == regions[Ground(*member.repair)];
		member.route = passable[Ground({(member.position.x + member.repair->x) / 2, (member.position.z + member.repair->z) / 2})];
	}
	return member;
}

void OfficerController::Run(const std::vector<int>& ids, const Frame& frame, Batches& batches)
{
	const Order& order = orders.at(ids.front());
	auto task = order.task;
	task.ageFrames = std::max(0, frame.number - 1 - order.frame);
	task.commanderDamage = damage.commanderDamage;
	task.factoryDamage = damage.factoryDamage;
	task.extractorDamage = damage.extractorDamage;
	std::vector<OfficerMember> members;
	members.reserve(ids.size());
	bool changed = changedTiles.contains(task.cellX + 64 * task.cellZ);
	for (int unit : ids) {
		auto member = Member(unit, frame.number);
		const int pending = orders.at(unit).pending;
		if (pending >= 0) {
			member.governorDelayFrames = frame.number - pending;
		}
		changed |= damaged.contains(unit) || changedTiles.contains(TileOf(member.position));
		members.push_back(member);
	}
	if (!changed) {
		return;
	}
	auto inputs = OfficerInputs::Pack(task, members);
	OfficerPrediction prediction;
	std::string error;
	// Use exactly 24 bits so the logged float stays in [0, 1) on every runtime.
	const auto bits = timingDraws() >> 8;
	const float draw = static_cast<float>(bits) * 0x1p-24f;
	if (!model.Predict(inputs, draw, prediction, error)) {
		Log("failed " + error);
		for (int unit : ids) {
			orders.erase(unit);
		}
		return;
	}
	const auto timing = prediction.chosen;
	const auto command = static_cast<OfficerCommand>(std::ranges::max_element(prediction.command) - prediction.command.begin());
	if (logInputs) {
		Log("draw " + std::to_string(frame.number) + " " + std::to_string(bits));
		for (std::size_t i = 0; i < ids.size(); ++i) {
			std::ostringstream row;
			row.precision(9);
			row << "input " << frame.number << ' ' << order.frame << ' ' << ids[i] << ' ' << inputs.center.x << ' ' << inputs.center.z
				<< ' ' << inputs.goal.x << ' ' << inputs.goal.z << ' ' << inputs.precise;
			for (int j = 0; j < OfficerInputs::features; ++j) {
				row << ' ' << inputs.units[i * OfficerInputs::features + j];
			}
			Log(row.str());
		}
	}
	Log("decision " + std::to_string(frame.number) + " " + std::to_string(ids.size()) + " "
		+ std::to_string(static_cast<int>(timing)) + " " + std::to_string(static_cast<int>(command)));
	if (timing == OfficerTiming::Keep) {
		return;
	}
	if (timing == OfficerTiming::Yield) {
		for (int unit : ids) {
			if (!GovernorHolds(ai, unit)) {
				orders.erase(unit);
			}
		}
		return;
	}
	if (command != OfficerCommand::Move && command != OfficerCommand::Fight) {
		return;
	}
	Gesture gesture;
	gesture.command = command == OfficerCommand::Move ? Gesture::Command::MOVE : Gesture::Command::ATTACK_MOVE;
	gesture.queued = prediction.shift > 0;
	for (std::size_t i = 0; i < ids.size(); ++i) {
		const auto& member = prediction.members[i];
		if (member.selection > 0 && !(gesture.queued && GovernorHolds(ai, ids[i]))) {
			gesture.orders.push_back({ids[i], member.destination.x, member.destination.z});
		}
	}
	if (gesture.orders.empty()) {
		return;
	}
	if (logInputs) {
		for (const auto& request : gesture.orders) {
			Log("requested " + std::to_string(frame.number) + " " + std::to_string(request.unitId)
				+ " " + std::to_string(request.x) + " " + std::to_string(request.z));
		}
	}
	auto& batch = batches[{timing, gesture.command, gesture.queued}];
	batch.command = gesture.command;
	batch.queued = gesture.queued;
	batch.orders.insert(batch.orders.end(), gesture.orders.begin(), gesture.orders.end());
}

void OfficerController::Send(const Gesture& gesture, OfficerTiming timing, const Frame& frame,
	ArmyControl& control, std::vector<Dispatch>& sent)
{
	// A synchronous send callback belongs to the replacement, not the held order.
	submitting = true;
	const auto accepted = control.Give(gesture);
	submitting = false;
	for (const auto& action : accepted) {
		const bool pending = GovernorHolds(ai, action.unitId);
		auto& active = orders.at(action.unitId);
		const bool replaced = active.pending >= 0;
		if (replaced) {
			Log("replaced " + std::to_string(frame.number) + " " + std::to_string(action.unitId)
				+ " " + std::to_string(active.pending));
		}
		active.pending = pending ? frame.number : -1;
		active.tactical = timing != OfficerTiming::Resume;
		const bool repair = gesture.command == Gesture::Command::MOVE && engine->Unit_getHealth(ai, action.unitId)
			< engine->Unit_getMaxHealth(ai, action.unitId);
		sent.push_back({action.unitId, repair, replaced});
		Log("given " + std::to_string(frame.number) + " " + std::to_string(action.unitId) + " "
			+ std::to_string(action.x) + " " + std::to_string(action.z) + " " + std::to_string(pending));
	}
	if (accepted.size() != gesture.orders.size()) {
		Log("rejected " + std::to_string(gesture.orders.size() - accepted.size()));
	}
}

OfficerPoint OfficerController::Position(int unit) const
{
	float xyz[3]{};
	engine->Unit_getPos(ai, unit, xyz);
	return {control::ExportPlace(xyz[0]), control::ExportPlace(xyz[2])};
}

int OfficerController::Ground(OfficerPoint point) const
{
	return std::clamp(static_cast<int>(point.z / 128), 0, rows - 1) * columns
		+ std::clamp(static_cast<int>(point.x / 128), 0, columns - 1);
}

void OfficerController::Log(const std::string& message) const
{
	engine->Log_log(ai, ("Reason8 officer " + std::to_string(ai) + " " + message).c_str());
}

}  // namespace reason8
