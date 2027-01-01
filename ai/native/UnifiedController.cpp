/* Reason8 unified player; see UnifiedController.h. GPL-2.0-or-later. */

#include "UnifiedController.h"

#include "Events.h"
#include "Governor.h"
#include "LiveEntities.h"
#include "TeamNews.h"
#include "Timing.h"
#include "UnifiedDecision.h"
#include "UnifiedEngine.h"
#include "UnifiedGround.h"
#include "UnifiedModel.h"
#include "UnifiedOrders.h"
#include "UnifiedState.h"

#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "ExternalAI/Interface/SSkirmishAILibrary.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reason8 {

namespace {

using namespace unified;
using Clock = std::chrono::steady_clock;

double MillisecondsSince(Clock::time_point start)
{
	return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

/* The network at `path`, one for all the AIs of the process: they play one after the
 * other. Null with `error` when it cannot be played. */
std::shared_ptr<const UnifiedModel> SharedModel(const std::string& path, std::string& error)
{
	static std::map<std::string, std::weak_ptr<const UnifiedModel>> loaded;
	if (std::shared_ptr<const UnifiedModel> model = loaded[path].lock()) {
		return model;
	}
	const auto model = std::make_shared<UnifiedModel>();
	if (!model->Load(path, error)) {
		return nullptr;
	}
	loaded[path] = model;
	return model;
}

/* The player acts, then draws from the network how long it pauses. When the pause is
 * over and the action budget has room, it looks at the game as it is then and acts
 * again. It keeps no command for later: one that does not fit was never decided. A
 * gesture that can order nothing, as on a blocked building site, is no click: the
 * player looks again as soon as its hand allows and draws another. */
class UnifiedPlayer {
public:
	UnifiedPlayer(int ai, const SSkirmishAICallback* engine, std::shared_ptr<const UnifiedModel> model)
		: ai(ai), engine(engine), model(std::move(model)), team(engine->SkirmishAI_getTeamId(ai)),
		  allyTeam(engine->Game_getMyAllyTeam(ai)), mayPing(!IsOff("team_pings")), ground(engine, ai), reader(engine, ai),
		  sender(engine, ai, ground), types(ReadUnitTypes(engine, ai)), book(types, Contract().unitDefIds),
		  state(ReadMap(), book, Contract().difficulty.skillInput), random(std::random_device{}())
	{
		++news::Of(allyTeam).subscribers;
		nextPing = news::Of(allyTeam).Next();
	}

	~UnifiedPlayer()
	{
		// A next game in the same process must not hear this one's pings.
		if (--news::Of(allyTeam).subscribers <= 0) {
			news::Boards().erase(allyTeam);
		}
	}

	UnifiedPlayer(const UnifiedPlayer&) = delete;
	UnifiedPlayer& operator=(const UnifiedPlayer&) = delete;

	void Handle(int topic, const void* data)
	{
		switch (topic) {
			case EVENT_UPDATE: Update(static_cast<const SUpdateEvent*>(data)->frame); break;
			case EVENT_UNIT_CREATED: {
				const int unit = static_cast<const SUnitCreatedEvent*>(data)->unit;
				dying.Forget(unit);
				ForgetUnit(unit);
				break;
			}
			case EVENT_UNIT_FINISHED: KeepTurretAtWork(static_cast<const SUnitFinishedEvent*>(data)->unit); break;
			case EVENT_UNIT_IDLE: KeepTurretAtWork(static_cast<const SUnitIdleEvent*>(data)->unit); break;
			case EVENT_UNIT_DAMAGED: Damaged(*static_cast<const SUnitDamagedEvent*>(data)); break;
			case EVENT_UNIT_DESTROYED: {
				const int unit = static_cast<const SUnitDestroyedEvent*>(data)->unit;
				dying.Destroyed(unit, Frame());
				ForgetUnit(unit);
				break;
			}
			case EVENT_UNIT_GIVEN: Given(*static_cast<const SUnitGivenEvent*>(data)); break;
			case EVENT_UNIT_CAPTURED: {
				const auto& captured = *static_cast<const SUnitCapturedEvent*>(data);
				if (captured.oldTeamId == team) {
					ForgetUnit(captured.unitId);
				}
				break;
			}
			case EVENT_ENEMY_DESTROYED:
				dying.Destroyed(static_cast<const SEnemyDestroyedEvent*>(data)->enemy, Frame());
				break;
			case EVENT_ENEMY_ENTER_LOS: EnemySeen(static_cast<const SEnemyEnterLOSEvent*>(data)->enemy); break;
			default: break;
		}
	}

	void WriteStart() const
	{
		const Difficulty& difficulty = Contract().difficulty;
		events::Event(ai, team, Frame(), events::Kind::unified_model)
			.Str("tag", Contract().tag)
			.Str("sha256", Contract().onnxSha256)
			.Str("difficulty", difficulty.name)
			.Num("skill", difficulty.skillInput)
			.Num("temperature", difficulty.samplingTemperature)
			.Int("cap_1s", difficulty.capPerSecond)
			.Int("cap_10s", difficulty.capPer10Seconds)
			.Int("cap_60s_opening", difficulty.capPerMinuteOpening)
			.Int("cap_60s", difficulty.capPerMinute)
			.Int("cap_5m", difficulty.capPer5Minutes);
	}

	void WriteTotals() const
	{
		events::Event(ai, team, Frame(), events::Kind::unified_times)
			.Int("decisions", decisions)
			.Int("empty", blockedTries)
			.Int("orders", ordersGiven)
			.Int("refused", ordersRefused)
			.Int("pauses", pauses)
			.Int("failed_runs", failedRuns)
			.Num("median_ms", times.Quantile(0.5))
			.Num("p99_ms", times.Quantile(0.99))
			.Num("max_ms", times.Largest());
	}

private:
	const Manifest& Contract() const { return model->Contract(); }
	int Frame() const { return engine->Game_getCurrentFrame(ai); }

	bool IsOff(const char* option) const
	{
		const char* value = engine->SkirmishAI_OptionValues_getValueByKey(ai, option);
		return value != nullptr && std::string_view(value) == "off";
	}

	MapInfo ReadMap() const
	{
		constexpr float square = 8.f;
		const char* name = engine->Map_getName(ai);
		return {.width = square * engine->Map_getWidth(ai), .height = square * engine->Map_getHeight(ai),
			.id = Contract().MapId(name == nullptr ? "" : name)};
	}

	void Update(int frame)
	{
		dying.Expire(frame);
		HearPings();
		int anyUnit = 0;
		if (engine->getTeamUnits(ai, &anyUnit, 1) <= 0 || !PlayerHasRoom(ai, frame)) {
			return;
		}
		if (!due || (!isRetry && frame < *due && state.LastCall() > pauseDrawnAt)) {
			DrawNextPause(frame);
		}
		if (frame >= *due) {
			Act(frame);
		}
	}

	/* How long the player waits, from the last gesture on. News that calls the player
	 * draws the rest of the pause again: the network knows how soon people answer. The
	 * frames the budget held the player back are no sign that it chose a long pause. */
	void DrawNextPause(int frame)
	{
		const Clock::time_point start = Clock::now();
		const Board board = ReadBoard(frame);
		inputs.chosenSeed = -1;
		std::ranges::fill(inputs.chosenSelection, -1.f);
		inputs.chosenAction = -1;
		inputs.chosenBuilt = -1;
		state.FillOverview(board, inputs);
		if (!Run(frame)) {
			LookAgain(frame);
			return;
		}
		const int waited = due ? std::max(0, frame - state.LastFrame()) : 0;
		due = state.LastFrame()
			+ DrawPause(outputs.delay, Contract().delayEdges, Contract().difficulty.samplingTemperature, waited, random);
		pauseDrawnAt = frame;
		isRetry = false;
		++pauses;
		times.Add(MillisecondsSince(start));
	}

	void Act(int frame)
	{
		const Clock::time_point start = Clock::now();
		const Board board = ReadBoard(frame);
		inputs.chosenSeed = -1;
		std::ranges::fill(inputs.chosenSelection, -1.f);
		inputs.chosenAction = -1;
		inputs.chosenBuilt = -1;
		state.FillOverview(board, inputs);
		Camera view = state.LastCamera();
		Slots slots = state.FillCloseUp(board, view, inputs);
		if (slots.units.empty() || !Run(frame)) {
			LookAgain(frame);
			return;
		}
		const float temp = Contract().difficulty.samplingTemperature;
		const std::optional<Camera> jump = DrawCameraJump(outputs, Contract().distanceEdges, state.Map(), view, temp, random);
		if (jump) {
			view = *jump;
			slots = state.FillCloseUp(board, view, inputs);
			if (!Run(frame)) {
				LookAgain(frame);
				return;
			}
		}
		SampledSelection sampledSel = DecisionReader(outputs, slots, board, state, book, view).SampleSelection(temp, random);
		if (sampledSel.needsSeedPass) {
			inputs.chosenSeed = static_cast<std::int64_t>(sampledSel.seedSlot);
			if (!Run(frame)) {
				LookAgain(frame);
				return;
			}
			sampledSel = DecisionReader(outputs, slots, board, state, book, view).ExpandSeedSelection(sampledSel.seedSlot);
		}
		if (sampledSel.needsRecondition) {
			inputs.chosenSelection = sampledSel.slotMask;
			if (!Run(frame)) {
				LookAgain(frame);
				return;
			}
		}
		const ActionKind argmaxAction = static_cast<ActionKind>(Likeliest(outputs.action));
		const ActionKind sampledAction = DrawAction(outputs.action, temp, random);
		if (sampledAction != argmaxAction) {
			inputs.chosenAction = static_cast<std::int64_t>(sampledAction);
			if (!Run(frame)) {
				LookAgain(frame);
				return;
			}
		}
		int sampledBuilt = 0;
		const bool isBuildAction = sampledAction == ActionKind::BUILD_STRUCTURE || sampledAction == ActionKind::BUILD_DRAG;
		if (isBuildAction || sampledAction == ActionKind::PRODUCE_UNIT) {
			sampledBuilt = SampleBuiltChoice(
				board, book, Rules(), sampledSel.units, outputs.built, isBuildAction, temp, random);
			const int graphArgmaxBuilt = static_cast<int>(Likeliest(outputs.built));
			if (sampledBuilt > 0 && sampledBuilt != graphArgmaxBuilt) {
				inputs.chosenBuilt = static_cast<std::int64_t>(sampledBuilt);
				if (!Run(frame)) {
					LookAgain(frame);
					return;
				}
			}
		}
		if (isBlocked) {
			DrawAnswers(outputs, temp, random);
		}
		const bool sampledShift = DrawBernoulli(outputs.shift.front(), temp > 0.f ? 1.f : 0.f, random);
		const std::optional<int> structure
			= sampledAction == ActionKind::BUILD_STRUCTURE ? book.TypeOf(sampledBuilt) : std::nullopt;
		const int sampledCell = structure && !Rules().IsExtractor(*structure)
			? SampleBuildCell(outputs, *structure, view, state.Map(), Rules(), board, temp, random)
			: static_cast<int>(DrawCategory(outputs.pointGrid, temp, random));
		Decision decision = DecisionReader(outputs, slots, board, state, book, view)
								.Read(sampledAction, &sampledSel, sampledShift, sampledCell, sampledBuilt);
		const Plan plan = MakePlan(board, decision);
		if (!plan.orders.empty() && plan.orders.front().kind == OrderKind::BUILD) {
			decision.point = plan.orders.front().place;
		}
		const int given = plan.IsEmpty() || !StartGesture(ai) ? 0 : Give(plan, frame);
		const double milliseconds = MillisecondsSince(start);
		times.Add(milliseconds);
		// Trying a blocked place again and again is worth one line in the log.
		if (!plan.IsEmpty() || plan.nothing != blockedBy) {
			WriteDecision(frame, decision, plan, view, jump.has_value(), given, milliseconds);
		}
		decisions += !plan.IsEmpty();
		blockedTries += plan.IsEmpty();
		blockedBy = plan.nothing;
		isBlocked = given == 0;
		if (isBlocked) {
			LookAgain(frame);
			return;
		}
		state.Remember({.frame = frame, .action = decision.action, .shift = decision.shift, .camera = view,
						   .selection = decision.units, .point = decision.point, .logRadius = decision.logRadius},
			board, inputs);
		due.reset();
		isRetry = false;
	}

	/* The player's next chance to act, not a pause it chose. */
	void LookAgain(int frame)
	{
		due = frame + FramesPerClick(Contract().difficulty);
		pauseDrawnAt = frame;
		isRetry = true;
	}

	const EngineRules& Rules()
	{
		if (!rules) {
			rules.emplace(engine, ai, types, ground);
		}
		return *rules;
	}

	Board ReadBoard(int frame)
	{
		const int cutoff = frame - 45;
		std::erase_if(recentExtractors, [cutoff](const PendingBuild& entry) { return entry.frame < cutoff; });
		std::erase_if(recentBuilds, [cutoff](const PendingBuild& entry) { return entry.frame < cutoff; });
		const int orderCutoff = frame - 35;
		std::erase_if(recentOrderedUnits, [orderCutoff](const auto& entry) { return entry.first < orderCutoff; });
		std::vector<Point> pendingExt;
		pendingExt.reserve(recentExtractors.size());
		for (const PendingBuild& entry : recentExtractors) {
			pendingExt.push_back(entry.place);
		}
		std::vector<Point> pendingBuilds;
		pendingBuilds.reserve(recentBuilds.size());
		for (const PendingBuild& entry : recentBuilds) {
			pendingBuilds.push_back(entry.place);
		}
		std::unordered_map<int, int> inFlightByUnit;
		for (const auto& [orderedAt, unitId] : recentOrderedUnits) {
			(void)orderedAt;
			++inFlightByUnit[unitId];
		}
		Board board = reader.Read(frame, dying);
		const EngineRules& gameRules = Rules();
		for (SeenUnit& unit : board.own) {
			if (const auto found = inFlightByUnit.find(unit.id); found != inFlightByUnit.end()) {
				unit.queueLen = std::max(unit.queueLen, found->second);
			}
			if (book.Of(unit.type).isFactory) {
				unit.isRepeating = gameRules.Repeats(unit.id).value_or(false);
			}
		}
		board.pendingExtractors = gameRules.PendingExtractorSites(board, pendingExt);
		board.freeMetalSpots = gameRules.FreeMetalSpotsFromPending(board, board.pendingExtractors);
		board.queuedBuilds = gameRules.QueuedBuildSites(board, pendingBuilds);
		return board;
	}

	Plan MakePlan(const Board& board, const Decision& decision)
	{
		Plan plan = OrderPlanner(board, book, state.Map(), Rules()).Make(decision, outputs);
		if (plan.ping && !mayPing) {
			plan = {};
			plan.nothing = "pings are off";
		}
		return plan;
	}

	/* Returns how many commands the engine took. */
	int Give(const Plan& plan, int frame)
	{
		int given = 0;
		for (const Order& order : plan.orders) {
			const bool taken = sender.Send(order);
			++(taken ? given : ordersRefused);
			if (!taken) {
				continue;
			}
			const bool isToggle = order.kind == OrderKind::SET_REPEAT || order.kind == OrderKind::WAIT
				|| order.kind == OrderKind::SELF_DESTRUCT;
			if (order.kind == OrderKind::STOP || (!order.queued && !isToggle)) {
				DropPendingBuilds(order.unitId);
			}
			if (order.kind == OrderKind::STOP) {
				std::erase_if(recentOrderedUnits, [id = order.unitId](const auto& entry) { return entry.second == id; });
			} else if (!isToggle) {
				recentOrderedUnits.emplace_back(frame, order.unitId);
			}
			if (order.kind == OrderKind::BUILD) {
				recentBuilds.push_back({.frame = frame, .unitId = order.unitId, .place = order.place});
				if (Rules().IsExtractor(order.builtType)) {
					recentExtractors.push_back({.frame = frame, .unitId = order.unitId, .place = order.place});
				}
			}
		}
		if (plan.ping) {
			const bool taken = sender.Ping(*plan.ping);
			if (taken) {
				news::Point point{.team = team, .frame = frame, .x = plan.ping->x, .z = plan.ping->z, .label = ""};
				if (point.ClampToMap(engine->Map_getWidth(ai), engine->Map_getHeight(ai))) {
					news::Of(allyTeam).Sent(std::move(point));
				}
				++given;
			} else {
				++ordersRefused;
			}
		}
		ordersGiven += given;
		return given;
	}

	bool Run(int frame)
	{
		std::string error;
		if (model->Run(inputs, outputs, error)) {
			return true;
		}
		if (++failedRuns == 1) {
			events::Event(ai, team, frame, events::Kind::notice).Str("code", "unified_player_run_failed").Str("text", error);
		}
		return false;
	}

	void Damaged(const SUnitDamagedEvent& event)
	{
		// Weapons have a number; what else hurts a unit (falling, water, its own decay) has none.
		if (event.damage <= 0.f || event.weaponDefId < 0 || event.paralyzer || engine->Unit_getTeam(ai, event.unit) != team) {
			return;
		}
		if (event.attacker >= 0 && engine->Unit_getAllyTeam(ai, event.attacker) == allyTeam) {
			return;
		}
		state.Hit(Frame(), event.unit, engine->Unit_getDef(ai, event.unit), reader.PlaceOf(event.unit));
	}

	void DropPendingBuilds(int unitId)
	{
		std::erase_if(recentBuilds, [unitId](const PendingBuild& entry) { return entry.unitId == unitId; });
		std::erase_if(recentExtractors, [unitId](const PendingBuild& entry) { return entry.unitId == unitId; });
	}

	void ForgetUnit(int unitId)
	{
		state.Forget(unitId);
		DropPendingBuilds(unitId);
		std::erase_if(recentOrderedUnits, [unitId](const auto& entry) { return entry.second == unitId; });
	}

	/* Every AI of the receiving side is told of a unit that comes from another side. */
	void Given(const SUnitGivenEvent& event)
	{
		if (event.newTeamId == team || event.oldTeamId == team) {
			ForgetUnit(event.unitId);
		}
		if (event.newTeamId == team) {
			dying.Forget(event.unitId);
			KeepTurretAtWork(event.unitId);
		}
	}

	void EnemySeen(int enemy)
	{
		if (!InSight(engine, ai, enemy) || IsGaiaInSight(engine, ai, enemy)
			|| !IsAliveEnemy(engine, ai, enemy, Frame(), dying)) {
			return;
		}
		state.EnemySpotted(Frame(), engine->Unit_getDef(ai, enemy), reader.PlaceOf(enemy));
	}

	void HearPings()
	{
		const news::Board& board = news::Of(allyTeam);
		for (const news::Ping& ping : board.pings) {
			if (ping.id >= nextPing && ping.team != team) {
				state.TeammatePinged(ping.frame, {ping.x, ping.z});
			}
		}
		nextPing = board.Next();
	}

	/* A finished construction turret with nothing to do works on what is around it. */
	void KeepTurretAtWork(int unit)
	{
		if (engine->Unit_getTeam(ai, unit) != team || !book.Of(engine->Unit_getDef(ai, unit)).isTurret
			|| engine->Unit_isBeingBuilt(ai, unit) || engine->Unit_getCurrentCommands(ai, unit) > 0) {
			return;
		}
		sender.KeepAtWork(unit, reader.PlaceOf(unit), state.Map());
	}

	void WriteDecision(int frame, const Decision& decision, const Plan& plan, const Camera& view, bool jumped, int given,
		double milliseconds) const
	{
		events::Event event(ai, team, frame, events::Kind::unified_decision);
		event.Str("action", NameOf(decision.action))
			.Bool("shift", decision.shift)
			.Bool("keeps_selection", decision.keepsSelection)
			.Items("units", decision.units)
			.Num("camera_x", view.place.x)
			.Num("camera_z", view.place.z)
			.Num("camera_distance", view.distance)
			.Bool("camera_jumped", jumped);
		if (HasPlace(decision.action)) {
			event.Num("x", decision.point.x).Num("z", decision.point.z);
		}
		if (HasRadius(decision.action)) {
			event.Num("radius", decision.radius);
		}
		if (plan.builtType != 0) {
			event.Str("built", book.Of(plan.builtType).name);
		}
		if (!plan.orders.empty() && plan.orders.front().target != 0) {
			event.Int("target", plan.orders.front().target);
		}
		event.Int("orders", plan.orders.size() + (plan.ping ? 1 : 0)).Int("given", given);
		if (plan.IsEmpty()) {
			event.Str("nothing", plan.nothing);
		}
		event.Num("decision_ms", milliseconds);
	}

	int ai;
	const SSkirmishAICallback* engine;
	std::shared_ptr<const UnifiedModel> model;
	int team;
	int allyTeam;
	bool mayPing;
	KnownGround ground;
	BoardReader reader;
	OrderSender sender;
	std::vector<UnitType> types;
	UnitBook book;
	PlayerState state;
	struct PendingBuild {
		int frame = 0;
		int unitId = 0;
		Point place;
	};

	std::vector<PendingBuild> recentExtractors;
	std::vector<PendingBuild> recentBuilds;
	std::vector<std::pair<int, int>> recentOrderedUnits;
	std::optional<EngineRules> rules;  // from the first decision on, when the game has placed the metal
	DyingUnits dying;
	Random random;
	Inputs inputs;
	Outputs outputs;
	std::optional<int> due;  // the frame the pause is over; none before it is drawn
	int pauseDrawnAt = -1;
	bool isRetry = false;    // `due` is a blocked/failed retry, not a player-chosen pause
	bool isBlocked = false;  // the last gesture ordered nothing
	std::string blockedBy;   // why; empty when the engine refused it
	long nextPing = 0;       // the news board's first ping the player has not heard

	TimeHistogram times;
	int decisions = 0;
	int blockedTries = 0;
	int ordersGiven = 0;
	int ordersRefused = 0;
	int pauses = 0;
	int failedRuns = 0;
};

/* A player leaves the news board as it goes. The board is made first here, so that it
 * outlasts players the engine never released. */
std::unordered_map<int, std::unique_ptr<UnifiedPlayer>>& Players()
{
	news::Boards();
	static std::unordered_map<int, std::unique_ptr<UnifiedPlayer>> players;
	return players;
}

/* An AI whose player is asked for and cannot play: the other models play instead. */
void WriteFailure(int ai, const SSkirmishAICallback* engine, const std::string& why)
{
	const int team = engine->SkirmishAI_getTeamId(ai);
	engine->Log_log(ai, ("Reason8 unified player: team " + std::to_string(team) + ": " + why).c_str());
	events::Event(ai, team, engine->Game_getCurrentFrame(ai), events::Kind::notice)
		.Str("code", "unified_player_failed")
		.Str("text", why);
}

}  // namespace

void InstallUnifiedPlayer(int skirmishAIId)
{
	const SSkirmishAICallback* engine = EngineCallback(skirmishAIId);
	const char* option = engine->SkirmishAI_OptionValues_getValueByKey(skirmishAIId, "unified_player");
	std::string_view asked = (option == nullptr || *option == '\0') ? "auto" : option;
	if (asked != "auto" && asked != "on" && asked != "off") {
		const int team = engine->SkirmishAI_getTeamId(skirmishAIId);
		const std::string text
			= "unknown value of the AI option unified_player: " + std::string(asked) + "; playing as auto";
		engine->Log_log(skirmishAIId, ("Reason8 unified player: team " + std::to_string(team) + ": " + text).c_str());
		events::Event(skirmishAIId, team, engine->Game_getCurrentFrame(skirmishAIId), events::Kind::notice)
			.Str("code", "unified_player_unknown")
			.Str("text", text);
		asked = "auto";
	}
	const char* folder = engine->SkirmishAI_Info_getValueByKey(skirmishAIId, SKIRMISH_AI_PROPERTY_DATA_DIR);
	if (asked == "off" || folder == nullptr) {
		return;
	}
	const std::string path = std::string(folder) + "/" + UNIFIED_PLAYER_MANIFEST;
	if (asked != "on" && !std::ifstream(path)) {
		return;
	}
	std::string error;
	const std::shared_ptr<const UnifiedModel> model = SharedModel(path, error);
	if (!model) {
		WriteFailure(skirmishAIId, engine, error);
		return;
	}
	auto player = std::make_unique<UnifiedPlayer>(skirmishAIId, engine, model);
	const Difficulty& difficulty = model->Contract().difficulty;
	GiveSoleControl(skirmishAIId, difficulty.band, WindowsOf(difficulty));
	player->WriteStart();
	Players()[skirmishAIId] = std::move(player);
}

bool UnifiedPlayerOn(int skirmishAIId) { return Players().contains(skirmishAIId); }

void UnifiedPlayerEvent(int skirmishAIId, int topic, const void* data)
{
	auto& players = Players();
	if (const auto found = players.find(skirmishAIId); found != players.end()) {
		found->second->Handle(topic, data);
	}
}

void ReleaseUnifiedPlayer(int skirmishAIId)
{
	auto& players = Players();
	const auto found = players.find(skirmishAIId);
	if (found == players.end()) {
		return;
	}
	found->second->WriteTotals();
	players.erase(found);
}

}  // namespace reason8
