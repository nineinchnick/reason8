/* The unified player in the engine (UnifiedController.cpp, UnifiedEngine.h): what it sees,
 * what it sends and when it plays. ai/native/test.sh compiles and runs it:
 *
 *   test_unified_controller scripted.json
 *
 * GPL-2.0-or-later. */

#include "UnifiedWorld.h"

#include "TeamNews.h"

#include <optional>

namespace {

// ---- the board and the commands ------------------------------------------------------

/* The actions the network does not say enough about to order anything. */
constexpr ActionKind WITHOUT_AN_ORDER[]
	= {ActionKind::AREA_GUARD, ActionKind::SHARE_UNITS, ActionKind::OTHER_SPECIAL};

/* Every other action reaches the engine through the struct of its own topic, with what the
 * player chose in it. */
void TestCommands()
{
	const std::set<int> everyone = {COM, LAB, SOLDIER, ENGINEER, REZ};
	const std::set<int> workers = {COM, ENGINEER, REZ};
	struct Case {
		ActionKind action;
		int topic;
		std::set<int> units;
		int target = -1;
		float radius = 0.f;
	};
	const Case cases[] = {
		{ActionKind::MOVE, COMMAND_UNIT_MOVE, everyone},
		{ActionKind::MOVE_FORMATION, COMMAND_UNIT_MOVE, everyone},
		{ActionKind::FIGHT, COMMAND_UNIT_FIGHT, everyone},
		{ActionKind::FIGHT_FORMATION, COMMAND_UNIT_FIGHT, everyone},
		{ActionKind::PATROL, COMMAND_UNIT_PATROL, everyone},
		{ActionKind::ATTACK_TARGET, COMMAND_UNIT_ATTACK, {COM, SOLDIER}, FOE},
		{ActionKind::ATTACK_GROUND, COMMAND_UNIT_CUSTOM, {COM, SOLDIER}, CMD_ATTACK},
		{ActionKind::AREA_ATTACK, COMMAND_UNIT_ATTACK_AREA, {COM, SOLDIER}, -1, 1000.f},
		{ActionKind::BUILD_STRUCTURE, COMMAND_UNIT_BUILD, {COM, ENGINEER}, BOT_LAB},
		{ActionKind::BUILD_DRAG, COMMAND_UNIT_BUILD, {COM, ENGINEER}, BOT_LAB},
		{ActionKind::PRODUCE_UNIT, COMMAND_UNIT_BUILD, {LAB}, PAWN},
		{ActionKind::FACTORY_REPEAT, COMMAND_UNIT_SET_REPEAT, {LAB}, 1},
		{ActionKind::AREA_REPAIR, COMMAND_UNIT_CUSTOM, workers, CMD_REPAIR, 1000.f},
		{ActionKind::AREA_RECLAIM, COMMAND_UNIT_RECLAIM_AREA, workers, -1, 1000.f},
		{ActionKind::AREA_RESURRECT, COMMAND_UNIT_RESURRECT_AREA, {REZ}, -1, 1000.f},
		{ActionKind::AREA_RECLAIM_TYPE, COMMAND_UNIT_RECLAIM_UNIT, workers, SUN},
		{ActionKind::REPAIR_TARGET, COMMAND_UNIT_REPAIR, workers, SOLDIER},
		{ActionKind::RECLAIM_TARGET, COMMAND_UNIT_RECLAIM_FEATURE, workers, WRECK},
		{ActionKind::RECLAIM_OWN_BUILDING, COMMAND_UNIT_RECLAIM_UNIT, workers, SUN},
		{ActionKind::RESURRECT_TARGET, COMMAND_UNIT_RESURRECT, {REZ}, MOST_UNITS + WRECK},
		{ActionKind::GUARD_TARGET, COMMAND_UNIT_GUARD, {COM, LAB, ENGINEER, REZ}, SOLDIER},
		{ActionKind::STOP, COMMAND_UNIT_STOP, everyone},
		{ActionKind::WAIT, COMMAND_UNIT_WAIT, everyone},
		{ActionKind::SELF_DESTRUCT, COMMAND_UNIT_SELF_DESTROY, everyone},
		{ActionKind::PING, COMMAND_DRAWER_POINT_ADD, {-1}},
	};
	static_assert(std::size(cases) == unified::ACTION_KINDS - std::size(WITHOUT_AN_ORDER));
	for (const Case& expected : cases) {
		Game game;
		SetBase();
		world.units[FOE] = {.type = PAWN, .team = ENEMY, .x = 4200.f, .z = 4200.f};
		world.wrecks[WRECK] = {4050.f, 4050.f};
		const std::vector<Command> commands = game.FirstGesture(expected.action);
		bool isRight = UnitsOf(commands) == expected.units;
		for (const Command& command : commands) {
			isRight &= command.topic == expected.topic && command.radius == expected.radius;
			isRight &= command.target == expected.target;
			isRight &= command.frame == commands.front().frame;  // all at once
			if (unified::HasPlace(expected.action) && command.x >= 0.f) {
				isRight &= command.z == 4000.f && std::abs(command.x - 4000.f) <= 800.f;
			}
		}
		if (!isRight) {
			std::fprintf(stderr, "%s:\n", std::string(unified::NameOf(expected.action)).c_str());
			for (const Command& command : commands) {
				std::fprintf(stderr, "  topic %d unit %d target %d at %g, %g radius %g\n", command.topic, command.unit,
					command.target, command.x, command.z, command.radius);
			}
			++failures;
		}
		EXPECT(game.Total().actions == 1);  // however many units and orders
	}
}

/* The parameters tell the engine's commands apart: four are an area. */
void TestCustomCommands()
{
	Game game;
	SetBase();
	EXPECT(game.FirstGesture(ActionKind::ATTACK_GROUND).front().parameters == 3);
	EXPECT(game.FirstGesture(ActionKind::AREA_REPAIR).front().parameters == 4);
	world.repeats = true;
	EXPECT(game.FirstGesture(ActionKind::FACTORY_REPEAT).front().target == 0);
}

/* What the team has on radar alone has no type and no health, dead units are gone, and a frame the engine calls neutral is the team's. */
void TestTheBoard()
{
	Game game;
	SetBase();
	world.units[DOT] = {.type = COMMANDER, .team = ENEMY, .x = 4100.f, .z = 3900.f, .onRadarOnly = true};
	world.units[FOE] = {.type = PAWN, .team = ENEMY, .health = -20.f};
	std::vector<Command> commands = game.FirstGesture(ActionKind::ATTACK_TARGET);
	EXPECT(!commands.empty() && commands.front().target == DOT);
	EXPECT(world.asked.empty());
	const SEnemyEnterLOSEvent seen{DOT};
	world.asked.clear();
	game.Tell(EVENT_ENEMY_ENTER_LOS, seen);  // it is on radar only again by the time we are told
	EXPECT(world.asked.empty());

	world.units.erase(DOT);
	world.units.erase(FOE);
	world.units[LAB].beingBuilt = world.units[LAB].neutral = true;
	commands = game.FirstGesture(ActionKind::REPAIR_TARGET);
	EXPECT(UnitsOf(commands).contains(COM));
	commands = game.FirstGesture(ActionKind::PATROL);
	EXPECT(UnitsOf(commands).contains(LAB));
}

/* An enemy the engine still lists after it told of its end is no target, whatever its
 * health; one that falls out of the sky is still there to see. */
void TestDyingEnemies()
{
	const auto attacks = [](const WorldUnit& enemy, bool isDestroyed) {
		Game game;
		SetBase();
		world.units[FOE] = enemy;
		if (isDestroyed) {
			game.Tell(EVENT_ENEMY_DESTROYED, SEnemyDestroyedEvent{FOE, COM});
		}
		world.wind = static_cast<float>(ActionKind::ATTACK_TARGET);
		game.Play(200);
		return std::ranges::any_of(world.commands,
			[](const Command& command) { return command.topic == COMMAND_UNIT_ATTACK && command.target == FOE; });
	};
	const WorldUnit pawn = {.type = PAWN, .team = ENEMY, .x = 4200.f, .z = 4200.f};
	EXPECT(attacks(pawn, false) && !attacks(pawn, true));
	WorldUnit plane = {.type = PLANE, .team = ENEMY, .x = 4200.f, .z = 4200.f, .health = -20.f, .neutral = true};
	EXPECT(attacks(plane, false) && !attacks(plane, true));
	plane.neutral = false;
	EXPECT(!attacks(plane, false));
	const WorldUnit dot = {.type = PAWN, .team = ENEMY, .x = 4200.f, .z = 4200.f, .onRadarOnly = true};
	EXPECT(attacks(dot, false) && !attacks(dot, true));
}

/* The engine fills the room it is given and never says that there is more. */
void TestManyWrecks()
{
	for (const int others : {0, 1022, 1023, 1024, 5000}) {
		Game game;
		SetBase();
		for (int index = 0; index < others; ++index) {
			world.wrecks[100 + index] = {100.f, 100.f};
		}
		world.wrecks[100 + others] = {4050.f, 4050.f};
		const std::vector<Command> commands = game.FirstGesture(ActionKind::RECLAIM_TARGET);
		EXPECT(!commands.empty() && commands.front().target == 100 + others);
	}
}

// ---- places and sites ----------------------------------------------------------------

/* The engine tells of ground that changed out of sight. The player goes by what its team
 * saw: in the heights of its orders and in where it takes a building to fit. */
void TestGroundOutOfSight()
{
	for (const auto& [isSeen, height] : {std::pair(true, 500.f), std::pair(false, START_HEIGHT)}) {
		for (const ActionKind action : {ActionKind::MOVE, ActionKind::ATTACK_GROUND, ActionKind::AREA_REPAIR,
				 ActionKind::BUILD_STRUCTURE, ActionKind::PING}) {
			Game game;
			SetBase();
			world.isSeen = isSeen;
			world.height = 500.f;
			const std::vector<Command> commands = game.FirstGesture(action);
			EXPECT(!commands.empty() && std::ranges::all_of(commands, [&](const Command& command) { return command.y == height; }));
		}
		Game game;
		SetBase();
		world.isSeen = isSeen;
		world.height = 500.f;
		world.units[NANO] = {.type = TURRET, .x = 4000.f, .z = 4500.f};
		game.Tell(EVENT_UNIT_IDLE, SUnitIdleEvent{NANO});
		EXPECT(world.commands.size() == 1 && world.commands[0].y == height);
	}
	// what the engine says of a site out of sight is not the player's to know
	Game game;
	SetBase();
	world.isSeen = false;
	world.canBuild = false;
	EXPECT(game.FirstGesture(ActionKind::BUILD_STRUCTURE).front().topic == COMMAND_UNIT_BUILD);
	EXPECT(OfKind(game.Release(), "unified_decision")[0]["action"] == "BUILD_STRUCTURE");
}

/* What the player's first try with an action comes to. */
Json::Value FirstTry(ActionKind action, Game& game)
{
	game.FirstGesture(action);
	const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
	return decisions.empty() ? Json::Value() : decisions.front();
}

/* The game takes an extractor only on an eligible visible metal spot, never falling back
 * to raw coordinates or same-tier occupied spots, and reserves accepted in-flight sites
 * without creating phantom reservations when the engine refuses an order. */
void TestExtractors()
{
	// the scripted network wants the lowest id a builder can build: of these the extractor
	engine.UnitDef_getBuildOptions = [](int, int type, int* options, int) {
		if (options != nullptr && type == BUILDER) {
			options[0] = EXTRACTOR;
		}
		return type == BUILDER ? 1 : 0;
	};
	const auto firstTry = [](std::vector<std::pair<float, float>> spots, std::optional<float> standing) {
		Game game;
		SetBase();
		world.spots = std::move(spots);
		if (standing) {
			world.units[FRIEND] = {.type = EXTRACTOR, .team = ALLY, .x = *standing, .z = 4000.f};
		}
		return FirstTry(ActionKind::BUILD_STRUCTURE, game);
	};
	const auto isBuilt = [](const Json::Value& decision) { return decision["given"].asInt() == 1; };
	const auto isRefused = [](const Json::Value& decision) {
		return decision["given"].asInt() == 0 && decision["nothing"] == "no metal spot in view";
	};
	EXPECT(isBuilt(firstTry({{4000.f, 4000.f}}, std::nullopt)));
	EXPECT(isBuilt(firstTry({{4064.f, 4000.f}, {6000.f, 6000.f}}, std::nullopt)));
	// A visible free metal spot enters target slots so the network points right at it;
	// a far spot outside target reach, a spot covered by a standing static building
	// (SUN at 4100,4100 or LAB at 4200,4000), or an occupied same-tier spot is refused.
	EXPECT(isBuilt(firstTry({{4096.f, 4000.f}}, std::nullopt)));
	EXPECT(isRefused(firstTry({{4100.f, 4100.f}}, std::nullopt)));
	EXPECT(isRefused(firstTry({{4160.f, 4000.f}}, std::nullopt)));
	EXPECT(isRefused(firstTry({{7500.f, 4000.f}}, std::nullopt)));
	EXPECT(isRefused(firstTry({}, std::nullopt)));
	EXPECT(isRefused(firstTry({{4000.f, 4000.f}}, 4000.f)));
	EXPECT(isRefused(firstTry({{4000.f, 4000.f}}, 4016.f)));

	// Allied and visible-enemy static buildings hide covered metal spots; radar-only enemies do not.
	{
		Game game;
		SetBase();
		world.spots = {{4000.f, 4000.f}};
		world.units[FRIEND] = {.type = SOLAR, .team = ALLY, .x = 4000.f, .z = 4000.f};
		EXPECT(isRefused(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
	}
	{
		Game game;
		SetBase();
		world.spots = {{4000.f, 4000.f}};
		world.units[FOE] = {.type = SOLAR, .team = ENEMY, .x = 4000.f, .z = 4000.f};
		EXPECT(isRefused(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
	}
	{
		Game game;
		SetBase();
		world.spots = {{4000.f, 4000.f}};
		world.units[DOT] = {.type = SOLAR, .team = ENEMY, .x = 4000.f, .z = 4000.f, .onRadarOnly = true};
		EXPECT(isBuilt(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
		EXPECT(world.asked.empty());
	}
	// Rotated rectangular footprint swaps X/Z half-sides according to Unit_getBuildingFacing.
	{
		const auto defaultX = engine.UnitDef_getXSize;
		const auto defaultZ = engine.UnitDef_getZSize;
		const auto defaultFacing = engine.Unit_getBuildingFacing;
		engine.UnitDef_getXSize = [](int, int type) { return type == SOLAR ? 12 : 8; };  // half 48 along X when SOUTH
		engine.UnitDef_getZSize = [](int, int type) { return type == SOLAR ? 4 : 8; };   // half 16 along Z when SOUTH
		engine.Unit_getBuildingFacing = [](int, int) { return 1; };  // EAST: halfX=16 (+32=48), halfZ=48 (+32=80)
		{
			Game game;
			SetBase();
			world.units[SUN] = {.type = SOLAR, .team = TEAM, .x = 4000.f, .z = 4000.f};
			world.spots = {{4032.f, 4000.f}};  // dx=32 < 48 -> overlapping along X
			EXPECT(isRefused(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
		}
		{
			Game game;
			SetBase();
			world.units[SUN] = {.type = SOLAR, .team = TEAM, .x = 4000.f, .z = 4000.f};
			world.spots = {{4048.f, 4000.f}};  // dx=48 == 48 -> exact edge contact along X
			EXPECT(isBuilt(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
		}
		{
			Game game;
			SetBase();
			world.units[SUN] = {.type = SOLAR, .team = TEAM, .x = 4000.f, .z = 4000.f};
			world.spots = {{4000.f, 4064.f}};  // dz=64 < 80 -> overlapping along Z
			EXPECT(isRefused(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
		}
		{
			Game game;
			SetBase();
			world.units[SUN] = {.type = SOLAR, .team = TEAM, .x = 4000.f, .z = 4000.f};
			world.spots = {{4000.f, 4080.f}};  // dz=80 == 80 -> exact edge contact along Z
			EXPECT(isBuilt(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
		}
		// Spot at x=4040 (single metal square at col 252, center 4040) snaps via SiteFor to 4048 -> valid edge contact.
		{
			const auto defaultMetal = engine.Map_getResourceMapRaw;
			engine.Map_getResourceMapRaw = [](int, int, short* amounts, int most) {
				constexpr int columns = 500;
				if (amounts != nullptr) {
					std::fill_n(amounts, most, short{0});
					amounts[250 * columns + 252] = 40;  // center = (252.5*16, 250.5*16) = (4040, 4008)
				}
				return columns * columns;
			};
			Game game;
			SetBase();
			world.units[SUN] = {.type = SOLAR, .team = TEAM, .x = 4000.f, .z = 4000.f};
			EXPECT(isBuilt(FirstTry(ActionKind::BUILD_STRUCTURE, game)));
			engine.Map_getResourceMapRaw = defaultMetal;
		}
		engine.UnitDef_getXSize = defaultX;
		engine.UnitDef_getZSize = defaultZ;
		engine.Unit_getBuildingFacing = defaultFacing;
	}

	// An accepted extractor order reserves the spot for 45 frames and cannot be bypassed.
	{
		Game game;
		SetBase();
		world.spots = {{4000.f, 4000.f}};
		EXPECT(game.FirstGesture(ActionKind::BUILD_STRUCTURE).size() == 1);
		game.Play(15);
		const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
		EXPECT(decisions.size() >= 2 && isRefused(decisions[1]));
	}
	// A refused extractor order does not reserve the spot on the retry 4 frames later.
	{
		Game game;
		SetBase();
		world.spots = {{4000.f, 4000.f}};
		static int refusesLeft = 0;
		refusesLeft = 1;
		const auto defaultHandle = engine.Engine_handleCommand;
		engine.Engine_handleCommand = [](int, int, int, int topic, void* data) {
			if (topic == COMMAND_UNIT_BUILD && refusesLeft > 0) {
				--refusesLeft;
				return -1;
			}
			world.commands.push_back(ReadCommand(topic, data));
			return 0;
		};
		EXPECT(game.FirstGesture(ActionKind::BUILD_STRUCTURE).size() == 1);
		engine.Engine_handleCommand = defaultHandle;
		const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
		EXPECT(decisions.size() == 2 && decisions[0]["given"].asInt() == 0 && isBuilt(decisions[1]));
	}
	engine = Engine();
}

/* A building goes to the best cell of the viewport where it can stand as far as the team
 * sees, as the game shows a player a blueprint in red or green before the click. */
void TestBlockedCells()
{
	using Places = std::set<std::pair<float, float>>;
	const auto places = [](const std::vector<Command>& commands) {
		Places found;
		for (const Command& command : commands) {
			EXPECT(command.topic == COMMAND_UNIT_BUILD && command.target == BOT_LAB);
			found.emplace(command.x, command.z);
		}
		return found;
	};
	const auto isBuiltAt = [&](Game& game, std::pair<float, float> place) {
		const bool isThere = places(game.FirstGesture(ActionKind::BUILD_STRUCTURE)) == Places{place};
		const bool isOneClick = game.Total().actions == 1;
		const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
		return isThere && isOneClick && decisions.size() == 1 && !decisions[0].isMember("nothing");
	};
	const auto setViewport = [] {
		SetBase();
		world.energyExcess = PLACES_IN_VIEWPORT;
	};
	{
		Game game;
		setViewport();
		EXPECT(isBuiltAt(game, LIKED));
	}
	{
		Game game;
		setViewport();
		world.taken = {LIKED};
		EXPECT(isBuiltAt(game, NEXT_LIKED));
	}
	// with both taken, still in the viewport and not where the network's off-screen answer is
	{
		Game game;
		setViewport();
		world.taken = {LIKED, NEXT_LIKED};
		const Places found = places(game.FirstGesture(ActionKind::BUILD_STRUCTURE));
		EXPECT(found.size() == 1 && !found.contains(LIKED) && !found.contains(NEXT_LIKED));
		EXPECT(std::ranges::all_of(found, [](const auto& place) {
			return std::abs(place.first - 4000.f) < 1165.f && std::abs(place.second - 4000.f) < 1165.f;
		}));
		EXPECT(!found.contains({4000.f, 4000.f}));
	}
	// what stands out of sight is not the player's to know
	{
		Game game;
		setViewport();
		world.isSeen = false;
		world.taken = {LIKED};
		world.units[FOE] = {.type = SOLAR, .team = ENEMY, .x = LIKED.first, .z = LIKED.second, .onRadarOnly = true};
		EXPECT(isBuiltAt(game, LIKED));
		EXPECT(world.asked.empty());
	}
	// the ground out of sight is known from the start of the game
	{
		engine.Map_getCornersHeightMap = [](int, float* heights, int most) {
			for (int index = 0; heights != nullptr && index < most; ++index) {
				const bool isCliff = index % 1001 == 510 && index / 1001 == 510;  // at LIKED
				heights[index] = START_HEIGHT + (isCliff ? 400.f : 0.f);
			}
			return 1001 * 1001;
		};
		Game game;
		setViewport();
		world.isSeen = false;
		EXPECT(isBuiltAt(game, NEXT_LIKED));
		engine = Engine();
	}
	// nowhere to stand: no click, and no place the player did not look at
	{
		Game game;
		setViewport();
		world.canBuild = false;
		EXPECT(game.FirstGesture(ActionKind::BUILD_STRUCTURE).empty());
		EXPECT(game.Total().actions == 0);
		const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
		EXPECT(!decisions.empty() && std::ranges::all_of(decisions, [](const Json::Value& decision) {
			return decision["given"].asInt() == 0 && decision["nothing"] == "the building cannot stand there";
		}));
	}
}

/* An extractor goes to its metal spot, whatever stands in the cells of the viewport. */
void TestExtractorsIgnoreCells()
{
	engine.UnitDef_getBuildOptions = [](int, int type, int* options, int) {
		if (options != nullptr && type == BUILDER) {
			options[0] = EXTRACTOR;
		}
		return type == BUILDER ? 1 : 0;
	};
	const auto firstTry = [](std::vector<std::pair<float, float>> taken) {
		Game game;
		SetBase();
		world.energyExcess = PLACES_IN_VIEWPORT;
		world.taken = std::move(taken);
		const std::vector<Command> commands = game.FirstGesture(ActionKind::BUILD_STRUCTURE);
		const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
		return std::pair(commands, decisions.empty() ? Json::Value() : decisions.front());
	};
	static int siteChecks = 0;
	static decltype(engine.Map_isPossibleToBuildAt) baseCheck = nullptr;
	baseCheck = engine.Map_isPossibleToBuildAt;
	engine.Map_isPossibleToBuildAt = [](int ai, int type, float* pos, int facing) {
		++siteChecks;
		return baseCheck(ai, type, pos, facing);
	};
	for (const auto& taken : {std::vector<std::pair<float, float>>{}, {LIKED, NEXT_LIKED}}) {
		siteChecks = 0;
		const auto [commands, decision] = firstTry(taken);
		EXPECT(commands.size() == 1 && commands[0].target == EXTRACTOR && commands[0].x == 4000.f && commands[0].z == 4000.f);
		EXPECT(siteChecks == 1);
	}
	siteChecks = 0;
	const auto [commands, decision] = firstTry({{4000.f, 4000.f}});
	EXPECT(commands.empty() && decision["nothing"] == "the building cannot stand there");
	// FirstGesture retries across 200 frames when blocked; a viewport scan would make >256 checks per try.
	EXPECT(siteChecks > 0 && siteChecks < 100);
	engine = Engine();
}

/* The camera moves before the selection, the units there are the ones selected, and the
 * next gesture starts from it. */
void TestTheCamera()
{
	Game game;
	SetBase();
	world.metal = 1000.f;  // over a half of the storage: the network jumps
	game.FirstGesture(ActionKind::STOP);
	world.metal = 0.f;
	game.FirstGesture(ActionKind::STOP);
	const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
	if (EXPECT(decisions.size() >= 2)) {
		EXPECT(decisions[0]["camera_jumped"].asBool() && !decisions[1]["camera_jumped"].asBool());
		EXPECT(std::abs(decisions[0]["camera_x"].asDouble() - 1000.0) < 0.1);
		EXPECT(decisions[0]["camera_x"] == decisions[1]["camera_x"]);
		EXPECT(decisions[0]["camera_distance"].asDouble() == 2100.0);
	}
}

// ---- events --------------------------------------------------------------------------

/* The last selection is kept while the energy is over a half. What left the player is no
 * longer in it, also when the id comes back as another unit. */
void TestOwners()
{
	const auto selectsAfter = [](auto change) {
		Game game;
		SetBase();
		world.units.erase(LAB);
		game.FirstGesture(ActionKind::STOP);
		world.energy = 1000.f;
		change(game);
		return UnitsOf(game.FirstGesture(ActionKind::STOP));
	};
	const std::set<int> rest = {COM, ENGINEER, REZ};
	EXPECT(selectsAfter([](Game&) {}) == MOVERS);
	EXPECT(selectsAfter([](Game& game) { game.Tell(EVENT_UNIT_CREATED, SUnitCreatedEvent{SOLDIER, LAB}); }) == rest);
	EXPECT(selectsAfter([](Game& game) {
		game.Tell(EVENT_UNIT_DESTROYED, SUnitDestroyedEvent{SOLDIER, FOE, -1});
	}) == rest);
	EXPECT(selectsAfter([](Game& game) {
		game.Tell(EVENT_UNIT_CAPTURED, SUnitCapturedEvent{SOLDIER, TEAM, ENEMY});
		game.Tell(EVENT_UNIT_GIVEN, SUnitGivenEvent{SOLDIER, ENEMY, TEAM});
	}) == rest);
	// what changes hands between others is nothing to the player
	EXPECT(selectsAfter([](Game& game) {
		game.Tell(EVENT_UNIT_CAPTURED, SUnitCapturedEvent{SOLDIER, ALLY, TEAM});
		game.Tell(EVENT_UNIT_GIVEN, SUnitGivenEvent{SOLDIER, ENEMY, ALLY});
	}) == MOVERS);
}

/* An idle construction turret gets the upkeep fight a player's widget gives, for free. */
void TestTurrets()
{
	Game game;
	SetBase();
	world.units[NANO] = {.type = TURRET, .x = 4000.f, .z = 4500.f};
	world.commands.clear();
	game.Tell(EVENT_UNIT_IDLE, SUnitIdleEvent{NANO});
	EXPECT(world.commands.size() == 1 && world.commands[0].topic == COMMAND_UNIT_FIGHT);
	EXPECT(world.commands[0].options == FIGHT_ON_OPTION && game.Total().actions == 0);
	world.units[NANO].orders = 1;
	game.Tell(EVENT_UNIT_IDLE, SUnitIdleEvent{NANO});
	game.Tell(EVENT_UNIT_IDLE, SUnitIdleEvent{LAB});
	world.units[NANO] = {.type = TURRET, .team = ALLY};
	game.Tell(EVENT_UNIT_GIVEN, SUnitGivenEvent{NANO, ENEMY, ALLY});
	EXPECT(world.commands.size() == 1);
}

/* A teammate's ping reaches the player, its own does not; with the option off it sends none. */
void TestPings()
{
	{
		Game game;
		SetBase();
		const std::vector<Command> commands = game.FirstGesture(ActionKind::PING);
		EXPECT(commands.size() == 1 && commands[0].x == 4000.f && commands[0].z == 4000.f);
		EXPECT(news::Of(0).pings.size() == 1);
	}
	EXPECT(news::Boards().empty());
	Game game({{"team_pings", "off"}});
	SetBase();
	world.wind = static_cast<float>(ActionKind::PING);
	game.Play(200);
	EXPECT(std::ranges::none_of(
		world.commands, [](const Command& command) { return command.topic == COMMAND_DRAWER_POINT_ADD; }));
	const std::vector<Json::Value> decisions = OfKind(game.Release(), "unified_decision");
	EXPECT(!decisions.empty() && decisions[0]["nothing"] == "pings are off");
}

/* The last army model of the process clears the news as it goes: not the news a unified
 * player still reads. */
void TestNewsOfOthersThatLeave()
{
	Game game;
	SetBase();
	game.FirstGesture(ActionKind::PING);
	news::Of(7).Sent({.team = ENEMY, .frame = world.frame, .x = 1.f, .z = 1.f, .label = ""});
	news::Clear();
	EXPECT(news::Boards().size() == 1 && news::Of(0).subscribers == 1 && news::Of(0).pings.size() == 1);
}

// ---- when it plays -------------------------------------------------------------------

void TestWhenItPlays()
{
	const auto plays = [](std::map<std::string, std::string> options) {
		const Game game(std::move(options));
		return UnifiedPlayerOn(AI);
	};
	EXPECT(plays({}) && plays({{"unified_player", "auto"}}) && plays({{"unified_player", "on"}}));
	EXPECT(!plays({{"unified_player", "off"}}));
	EXPECT(!UnifiedPlayerOn(AI));

	// Without the file it stays out, and says so only when it was asked for.
	const fs::path manifest = Game::Folder() / "ai" / UNIFIED_PLAYER_MANIFEST;
	const fs::path aside = Game::Folder() / "aside.json";
	fs::rename(manifest, aside);
	const auto notices = [](std::map<std::string, std::string> options) {
		Game game(std::move(options));
		EXPECT(!UnifiedPlayerOn(AI));
		return OfKind(game.Release(), "notice");
	};
	EXPECT(notices({}).empty());
	std::vector<Json::Value> asked = notices({{"unified_player", "on"}});
	EXPECT(asked.size() == 1 && asked[0]["code"] == "unified_player_failed");
	std::ofstream(manifest) << "{}";
	asked = notices({});
	EXPECT(asked.size() == 1 && asked[0]["code"] == "unified_player_failed");
	fs::remove(manifest);
	fs::rename(aside, manifest);
}

/* An AI without units, or one whose units can take no command, gives none and lives. */
void TestWithoutUnits()
{
	Game game;
	world.wind = static_cast<float>(ActionKind::MOVE);
	game.Play(100);
	world.units[SUN] = {.type = SOLAR};
	game.Play(100);
	EXPECT(world.commands.empty());
}

/* The engine can end without releasing its AIs: the player goes with the process. */
void TestWithoutARelease()
{
	InstallGovernor(AI, &engine);
	InstallUnifiedPlayer(AI);
	EXPECT(UnifiedPlayerOn(AI));
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_unified_controller scripted.json\n");
		return 2;
	}
	return Run(argv[1],
		{TestCommands, TestCustomCommands, TestTheBoard, TestDyingEnemies, TestManyWrecks, TestGroundOutOfSight, TestExtractors,
			TestBlockedCells, TestExtractorsIgnoreCells, TestTheCamera, TestOwners, TestTurrets, TestPings, TestNewsOfOthersThatLeave, TestWhenItPlays, TestWithoutUnits,
			TestWithoutARelease});
}
