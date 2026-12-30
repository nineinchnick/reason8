--------------------------------------------------------------------------------
-- reason8_state_export.lua -- game state snapshots, written while a game or a
-- replay runs in spring-headless.
--
-- A replay records commands, not the world. Played back by the engine, with
-- this widget loaded as a full-view spectator, it writes what the world looked
-- like: every second one line with every team's resources and the wind, every
-- N seconds one line with the type, owner, position, health and build progress
-- of every unit that can move or is still being built, one line per unit
-- created / finished / destroyed / given, one when a factory or builder goes
-- idle, and the damage enemies do to each other. Finished buildings are not in
-- the snapshots: they do not move, and the unit lines say where and when each
-- one was made, finished, given and destroyed. The widget is unsynced and
-- gives no orders, so the replay stays valid.
--
-- Wrecks and other reclaimable features (format 6): one line per feature with
-- metal or energy when it appears (those of the map at the start), and when
-- it goes, with what was left and whether it was reclaimed away; the unit line
-- of a resurrected unit names its feature. What every builder works on (build,
-- repair, reclaim, resurrect, capture, restore) has no call-in a widget gets,
-- so it is sampled: every Reason8WorkFrames the widget asks each builder and
-- writes a line when the task or its target changed. The metal and energy a
-- feature gives up between two samples go to the teams reclaiming it, and
-- what it had left when reclaimed away to the builders working on it in that
-- frame, which the widget asks right then.
--
-- Sight and radar (format 7): a line each time an enemy unit enters or leaves an
-- ally team's sight ("los") or radar ("radar"), from the engine's call-ins. The
-- engine calls them once per ally team, but BAR's widget handler passes on only
-- the unit and its team, so the widget finds the ally team by reading the unit's
-- state for every ally team (Spring.GetUnitLosState) and writing the one that
-- changed: the engine updates the ally teams one after another and sets or
-- clears the state before each call-in. Radar is the engine's: a unit in sight
-- is on radar too.
--
-- The header also has the unit types as the game loaded them (format 7), after its
-- post-processing: build power, build options and what each can do.
--
-- Format 8 adds what the army and the late game need:
--   "dmg": every second, the damage of each attacking unit to each unit it damaged
--          (hits, damage, paralysis), with both units' types and teams; damage whose
--          attacker the engine no longer knows (it died before its shot landed) has
--          attacker -1. Friendly damage too; damage to the neutral team is left out
--   "hp": every second, the health of each finished unit that cannot move whose health
--          changed since it was written: written while it is below full, after a hit,
--          until it is full again (repair, regeneration) or destroyed
--   "p": every second (but on snapshot frames), the position and health of every
--          finished unit that can move (or, with Reason8PositionUnits 1, only of those
--          engaged: in sight of an enemy ally team, or hurt or shooting in the last
--          Reason8EngagedFrames)
--   "q": a builder's command queue (not factories), when it changed: the orders, or how
--          many were taken off its front ("drop")
--   "aq": an army unit's queue (finished, can move, not a builder) when it changed, as "q"
--   "us": every second, the units whose fire or move state, cloak, being on, being
--          paralysed or transporter changed
--   "tgt": every second, the units whose first weapon's target changed
--   "cov": every 5 s per ally team, the squares of a grid over the map in sight and radar
--   "stock": the stockpiles of silos when they changed
--   "stats": at the end, each team's statistics as the engine kept them (every 15 s:
--          resources produced, used, wasted, sent and received, damage, units)
-- and the resource line gets each team's metal and energy sent to and received from
-- other teams (by hand and by overflow) and wasted, over the last second, what its spending
-- asked for, its share levels, and the game's energy conversion (rules params).
--
-- Resource and snapshot lines are written in GameFramePost, after everything
-- that happened in the frame, so a line of frame F shows the world after the
-- unit lines of frames up to F. An engine without GameFramePost gets them in
-- GameFrame instead, at the start of the frame; the end line then says
-- "sampled":"frame_start".
--
-- The approach (spectator widget + headless playback at max speed) follows
-- Apex's barai_replay_export.lua (github.com/apexearth/bar-ai, GPL v2+); the
-- code here is our own.
--
-- Output: JSON lines in LuaUI/Config/reason8_state.jsonl under the write dir
-- (LuaUI/Config is one of the two folders BAR lets a user widget write to).
-- Settings come from springsettings.cfg, written by reason8/headless/run.py:
--   Reason8SnapshotFrames  frames between snapshots (default 150 = 5 s, 0 = off)
--   Reason8ResourceFrames  frames between resource lines (default 30 = 1 s)
--   Reason8Speed           game speed to ask for (default 0 = leave alone)
--   Reason8MaxFrame        quit at this frame (default 0 = only at game over)
--   Reason8Events          1 = also write per-unit event lines (default 1)
--   Reason8WorkFrames      frames between samples of builders' work (default 5,
--                          0 = off); only with events
--   Reason8Visibility      1 = sight and radar lines (default 1); only with events
--   Reason8DamageFrames    frames over which damage per unit pair is summed (default 30,
--                          0 = off); only with events
--   Reason8DamageEvents    1 = also every damage event ("dev" lines; to measure the cost)
--   Reason8HealthFrames    frames between health lines of structures (default 30, 0 = off)
--   Reason8PositionFrames  frames between position lines (default 30, 0 = off)
--   Reason8PositionUnits   1 = engaged units, 2 = every unit that can move (default),
--                          3 = both, the second as "pall" lines (to measure the cost)
--   Reason8EngagedFrames   frames a unit counts as engaged after a hit (default 300)
--   Reason8Queues          1 = builders' command queues (default 1); only with events
--   Reason8TeamStats       1 = the engine's team statistics at the end (default 1)
--   Reason8ArmyQueues      1 = army units' queues (default 1); only with events
--   Reason8ArmyQueueHeads  0 = without the engine's own changes of their first order
--   Reason8UnitStateFrames frames between unit state samples (default 30, 0 = off)
--   Reason8TargetFrames    frames between weapon target samples (default 30, 0 = off)
--   Reason8CoverageFrames  frames between coverage grids (default 150, 0 = off)
--   Reason8StockpileFrames frames between stockpile samples (default 30, 0 = off)
--   Reason8Timing          1 = log the widget's own time in its call-ins at the end
--
-- No player names are written: teams and players are numbers only.
--------------------------------------------------------------------------------

function widget:GetInfo()
	return {
		name = "Reason8 state export",
		desc = "Writes game state snapshots to LuaUI/Config/reason8_state.jsonl",
		author = "Reason8",
		date = "2026",
		license = "GNU GPL, v2",
		layer = 0,
		enabled = true,
	}
end

local OUT_PATH = "LuaUI/Config/reason8_state.jsonl"
-- 2: hit and damage lines, wind; 3: exact attacker; 4: idle; 5: resource lines every
-- second, snapshots at the end of the frame and without finished buildings; 6: features,
-- reclaim, builders' work, resurrected units' features, attacker of a destroyed unit;
-- 7: unit types as loaded, sight and radar per ally team; 8: damage per unit pair, health
-- of structures, positions of engaged units every second, builders' queues, resources
-- sent, received and wasted, the engine's team statistics
local FORMAT_VERSION = 8

local spGetGameFrame = Spring.GetGameFrame
local spGetAllUnits = Spring.GetAllUnits
local spGetUnitDefID = Spring.GetUnitDefID
local spGetUnitTeam = Spring.GetUnitTeam
local spGetUnitPosition = Spring.GetUnitPosition
local spGetUnitHealth = Spring.GetUnitHealth
local spGetUnitIsDead = Spring.GetUnitIsDead
local spGetTeamResources = Spring.GetTeamResources
local spGetUnitLastAttacker = Spring.GetUnitLastAttacker
local spGetWind = Spring.GetWind
local spGetUnitWorkerTask = Spring.GetUnitWorkerTask
local spGetFeatureDefID = Spring.GetFeatureDefID
local spGetFeaturePosition = Spring.GetFeaturePosition
local spGetFeatureResources = Spring.GetFeatureResources
local spGetFeatureResurrect = Spring.GetFeatureResurrect
local spGetFeatureRadius = Spring.GetFeatureRadius
local spGetUnitsInCylinder = Spring.GetUnitsInCylinder
local spGetUnitLosState = Spring.GetUnitLosState
local spGetUnitCommands = Spring.GetUnitCommands
local floor = math.floor
local format = string.format
local concat = table.concat

local snapshotFrames = Spring.GetConfigInt("Reason8SnapshotFrames", 150)
local resourceFrames = Spring.GetConfigInt("Reason8ResourceFrames", 30)
local wantedSpeed = Spring.GetConfigInt("Reason8Speed", 0)
local maxFrame = Spring.GetConfigInt("Reason8MaxFrame", 0)
local writeEvents = Spring.GetConfigInt("Reason8Events", 1) ~= 0
local workFrames = writeEvents and Spring.GetConfigInt("Reason8WorkFrames", 5) or 0
local writeVisibility = writeEvents and Spring.GetConfigInt("Reason8Visibility", 1) ~= 0
local damageFrames = writeEvents and Spring.GetConfigInt("Reason8DamageFrames", 30) or 0
local writeDamageEvents = writeEvents and Spring.GetConfigInt("Reason8DamageEvents", 0) ~= 0
local healthFrames = writeEvents and Spring.GetConfigInt("Reason8HealthFrames", 30) or 0
local positionFrames = Spring.GetConfigInt("Reason8PositionFrames", 30)
local positionUnits = Spring.GetConfigInt("Reason8PositionUnits", 2)
local engagedFrames = Spring.GetConfigInt("Reason8EngagedFrames", 300)
local writeQueues = writeEvents and Spring.GetConfigInt("Reason8Queues", 1) ~= 0
local writeTeamStats = Spring.GetConfigInt("Reason8TeamStats", 1) ~= 0
local timing = Spring.GetConfigInt("Reason8Timing", 0) ~= 0
local writeArmyQueues = writeEvents and Spring.GetConfigInt("Reason8ArmyQueues", 1) ~= 0
-- 0 = leave out the engine's own rewrites of the first order of an army unit's queue (no
-- order given since): 2 to 6% of the army queues' size (docs/research/state-extraction.md)
local armyQueueHeads = Spring.GetConfigInt("Reason8ArmyQueueHeads", 1) ~= 0
local stateFrames = writeEvents and Spring.GetConfigInt("Reason8UnitStateFrames", 30) or 0
local targetFrames = writeEvents and Spring.GetConfigInt("Reason8TargetFrames", 30) or 0
local coverageFrames = writeEvents and Spring.GetConfigInt("Reason8CoverageFrames", 150) or 0
local stockpileFrames = writeEvents and Spring.GetConfigInt("Reason8StockpileFrames", 30) or 0

local DAMAGE_FRAMES = 30 -- damage between teams is summed over this many frames

local outputFile
local widgetSeconds = 0 -- the widget's own time in its call-ins, with Reason8Timing

-- With Reason8Timing, the time of each kind of line on its own, logged at the end.
local partSeconds = {}
local function timed(name, callIn, ...)
	if not timing then
		return callIn(...)
	end
	local started = Spring.GetTimer()
	callIn(...)
	partSeconds[name] = (partSeconds[name] or 0) + Spring.DiffTimers(Spring.GetTimer(), started)
end
local teams = {}
local allyTeamOfTeam = {}
local gaiaTeam = Spring.GetGaiaTeamID()
local finished = false
local isStatic = {} -- [unitDefID] = true for units that cannot move
local lastResourceFrame, lastSnapshotFrame = -1, -1
local framePostSeen = false -- the engine calls GameFramePost
local sampleAtFrameStart = false -- it doesn't: sample in GameFrame instead
-- damage by enemies: who has hit which unit already, and the sums not yet written
local hitBefore = {} -- [unitID] = { [attackerTeam] = true }
local damageSums = {} -- [victimTeam * 256 + attackerTeam] = { hits, damage }

-- features and builders' work (format 6)
local MAX_UNITS = Game.maxUnits -- a builder's target above this is a feature: id + MAX_UNITS
local CMD_RECLAIM, CMD_RESURRECT = CMD.RECLAIM, CMD.RESURRECT
local TASK_NAMES = { [CMD.REPAIR] = "repair", [CMD.RECLAIM] = "reclaim", [CMD.RESURRECT] = "resurrect" }
if CMD.CAPTURE then
	TASK_NAMES[CMD.CAPTURE] = "capture"
end
if CMD.RESTORE then
	TASK_NAMES[CMD.RESTORE] = "restore"
end
-- [unitDefID] = how fast it reclaims, for units that can build, assist or reclaim, not factories
local isBuilder = {}
local maxBuildDistance = 0
local features = {} -- [featureID] = { metal, energy, reclaimLeft } as last seen, for the features written
local featureDefSeen = {} -- [featureDefID] = true once its "fdef" line is written
local builders, builderList, builderListDirty = {}, {}, false
local lastTask = {} -- [builderID] = "task target" as last written
local reclaimersBefore = {} -- [featureID] = { [team] = reclaim speed } at the last sample
local reclaimSums = {} -- [featureID] = { [team] = { metal, energy, firstFrame } } not yet written

-- sight and radar (format 7)
local LOS_INLOS, LOS_INRADAR = 1, 2 -- bits of the engine's raw state of a unit for an ally team
local allyTeams = {} -- every ally team but the neutral team's
local gaiaAllyTeam
local inSight, onRadar = {}, {} -- [unitID] = { [allyTeam] = true } as last written
local ownerOf = {} -- [unitID] = its team as of its last "created" or "given" call-in
-- call-ins in which no ally team's state had changed, or more than one: both should be 0
local visibilityUnmatched, visibilityMultiple = 0, 0

-- format 8
-- damage per victim and attacker not yet written: [victimID] = { [attackerID or -1] =
-- { victimDefID, victimTeam, attackerDefID, attackerTeam, hits, damage, paralysis } }
local pairSums = {}
local damageEvents = {} -- this frame's damage events, for "dev" lines
local hurtFrame, shotFrame = {}, {} -- [unitID] = the last frame it was hurt, or hurt another
local mobile = {} -- [unitID] = true for finished units that can move
local healthWatched = {} -- [unitID] = true for structures that may be below full health
local healthWritten = {} -- [unitID] = health % as last written
local queueChanged = {} -- [unitID] = true for builders whose queue may have changed
local queueWritten = {} -- [unitID] = the orders of its queue as last written, as strings
local finishedUnits = {} -- [unitID] = true for every finished unit
local stockpilers = {} -- [unitID] = true for finished units that stockpile
local unitStateWritten, targetWritten, stockWritten = {}, {}, {} -- [unitID] = as last written
local isArmed, canStockpile = {}, {} -- [unitDefID] = true
for unitDefID, unitDef in pairs(UnitDefs) do
	if unitDef.weapons and #unitDef.weapons > 0 then
		isArmed[unitDefID] = true
	end
	if unitDef.canStockpile then
		canStockpile[unitDefID] = true
	end
end

local function abortExport(message)
	finished = true
	local file = outputFile
	outputFile = nil
	if file then
		file:close()
	end
	Spring.Echo(message)
	Spring.SendCommands("quitforce")
	error(message)
end

local function write(line)
	if not outputFile then
		abortExport("[R8] ERROR: state export output file is not open")
	end
	local ok, writeErr = outputFile:write(line, "\n")
	if not ok then
		abortExport(format("[R8] ERROR: failed to write %s: %s", OUT_PATH, tostring(writeErr or "unknown error")))
	end
end

local function jsonString(value)
	return '"' .. tostring(value):gsub('[%c"\\]', function(character)
		return format("\\u%04x", character:byte())
	end) .. '"'
end

-- A unit type as the game loaded it, after its post-processing of the unit files, which
-- changes build lists, build power and what a unit can do:
--   "<unitDefID>": { "bp": build power (workertime), "options": the unit types it can
--                   build, by id, "can": what it can do: "m" move, "a" assist,
--                   "p" repair, "r" reclaim, "z" resurrect }
local JOB_FLAGS = {
	{ "canMove", "m" },
	{ "canAssist", "a" },
	{ "canRepair", "p" },
	{ "canReclaim", "r" },
	{ "canResurrect", "z" },
}

local function loadedUnitDef(unitDefID, unitDef)
	local options = {}
	for _, optionID in ipairs(unitDef.buildOptions or {}) do
		options[#options + 1] = optionID
	end
	table.sort(options) -- the engine lists them in no fixed order
	local flags = {}
	for i = 1, #JOB_FLAGS do
		if unitDef[JOB_FLAGS[i][1]] then
			flags[#flags + 1] = JOB_FLAGS[i][2]
		end
	end
	return format(
		'"%d":{"bp":%.10g,"options":[%s],"can":"%s"}',
		unitDefID,
		unitDef.buildSpeed or 0,
		concat(options, ","),
		concat(flags)
	)
end

local function writeHeader()
	-- pairs() has no fixed order; the file must not depend on it
	local unitDefIDs = {}
	for unitDefID in pairs(UnitDefs) do
		unitDefIDs[#unitDefIDs + 1] = unitDefID
	end
	table.sort(unitDefIDs)
	local unitDefNames, staticIDs, builderIDs, loadedParts = {}, {}, {}, {}
	for i = 1, #unitDefIDs do
		local unitDefID = unitDefIDs[i]
		local unitDef = UnitDefs[unitDefID]
		unitDefNames[#unitDefNames + 1] = format("%s:%s", jsonString(unitDefID), jsonString(unitDef.name))
		local immobile = unitDef.isImmobile
		if immobile == nil then
			immobile = (unitDef.speed or 0) <= 0 and not unitDef.canFly
		end
		if immobile then
			isStatic[unitDefID] = true
			staticIDs[#staticIDs + 1] = unitDefID
		end
		if (unitDef.isBuilder or unitDef.canReclaim or unitDef.canResurrect) and not unitDef.isFactory then
			isBuilder[unitDefID] = math.max(unitDef.reclaimSpeed or unitDef.buildSpeed or 0, 1)
			builderIDs[#builderIDs + 1] = unitDefID
			maxBuildDistance = math.max(maxBuildDistance, unitDef.buildDistance or 0)
		end
		loadedParts[#loadedParts + 1] = loadedUnitDef(unitDefID, unitDef)
	end
	local teamParts = {}
	for _, team in ipairs(Spring.GetTeamList()) do
		local _, _, _, isAI, side, allyTeam = Spring.GetTeamInfo(team, false)
		teams[#teams + 1] = team
		allyTeamOfTeam[team] = allyTeam
		if team == gaiaTeam then
			gaiaAllyTeam = allyTeam
		end
		teamParts[#teamParts + 1] = format(
			'{"team":%d,"ally":%d,"ai":%s,"side":%s,"gaia":%s}',
			team,
			allyTeam or -1,
			isAI and "true" or "false",
			jsonString(side or ""),
			team == gaiaTeam and "true" or "false"
		)
	end
	for _, allyTeam in ipairs(Spring.GetAllyTeamList()) do
		if allyTeam ~= gaiaAllyTeam then
			allyTeams[#allyTeams + 1] = allyTeam
		end
	end
	table.sort(allyTeams)
	write(
		format(
			'{"t":"header","v":%d,"game":%s,"map":%s,"engine":%s,"mapx":%d,"mapz":%d,'
				.. '"replay":%s,"snapshot_frames":%d,"resource_frames":%d,"work_frames":%d,'
				.. '"wind_min":%.1f,"wind_max":%.1f,"tidal":%.1f,'
				.. '"visibility":%s,"damage_frames":%d,"health_frames":%d,"position_frames":%d,'
				.. '"position_units":%s,"engaged_frames":%d,"queues":%s,"feature_visibility":%d,'
				.. '"army_queues":%s,"unit_state_frames":%d,"target_frames":%d,"coverage_frames":%d,'
				.. '"stockpile_frames":%d,'
				.. '"teams":[%s],"unitdefs":{%s},"static":[%s],"builders":[%s],"loaded":{%s}}',
			FORMAT_VERSION,
			jsonString(Game.gameName .. " " .. Game.gameVersion),
			jsonString(Game.mapName),
			jsonString(Engine.version),
			Game.mapSizeX,
			Game.mapSizeZ,
			Spring.IsReplay() and "true" or "false",
			snapshotFrames,
			resourceFrames,
			workFrames,
			Game.windMin or -1,
			Game.windMax or -1,
			Game.tidal or -1,
			writeVisibility and "true" or "false",
			damageFrames,
			healthFrames,
			positionFrames,
			jsonString(positionUnits == 2 and "all" or "engaged"),
			engagedFrames,
			writeQueues and "true" or "false",
			tonumber(Game.featureVisibility) or -1,
			writeArmyQueues and "true" or "false",
			stateFrames,
			targetFrames,
			coverageFrames,
			stockpileFrames,
			concat(teamParts, ","),
			concat(unitDefNames, ","),
			concat(staticIDs, ","),
			concat(builderIDs, ","),
			concat(loadedParts, ",")
		)
	)
end

-- One line per second with every team's resources and the wind strength at
-- that moment (it changes all the time, and with it what a wind turbine
-- makes). Arrays, not objects, to keep it small:
--   teams: [team, metal, metalStorage, metalIncome, metalExpense,
--           energy, energyStorage, energyIncome, energyExpense,
--           metalSent, metalReceived, metalExcess, energySent, energyReceived, energyExcess,
--           metalPull, energyPull, metalShare, energyShare, convertCapacity, convertUse]
-- The last six (format 8) are the engine's figures of the last second: what the team sent
-- to and received from other teams, by hand or because its storage overflowed into its
-- allies', and what it wasted with full storage.
local function writeResources(frame)
	lastResourceFrame = frame
	local teamParts = {}
	for i = 1, #teams do
		local team = teams[i]
		local metal, metalStorage, metalPull, metalIncome, metalExpense, metalShare, metalSent, metalReceived, metalExcess =
			spGetTeamResources(team, "metal")
		local energy, energyStorage, energyPull, energyIncome, energyExpense, energyShare, energySent, energyReceived, energyExcess =
			spGetTeamResources(team, "energy")
		-- the game's energy conversion: what its metal makers could convert, and convert now
		local convertCapacity = tonumber(Spring.GetTeamRulesParam(team, "mmCapacity"))
		local convertUse = tonumber(Spring.GetTeamRulesParam(team, "mmUse"))
		if metal then
			teamParts[#teamParts + 1] = format(
				"[%d,%d,%d,%.1f,%.1f,%d,%d,%.0f,%.0f,%.1f,%.1f,%.1f,%.0f,%.0f,%.0f,%.1f,%.0f,%.2f,%.2f,%.0f,%.0f]",
				team,
				metal,
				metalStorage,
				metalIncome,
				metalExpense,
				energy,
				energyStorage,
				energyIncome,
				energyExpense,
				metalSent or -1,
				metalReceived or -1,
				metalExcess or -1,
				energySent or -1,
				energyReceived or -1,
				energyExcess or -1,
				metalPull or -1,
				energyPull or -1,
				metalShare or -1,
				energyShare or -1,
				convertCapacity or -1,
				convertUse or -1
			)
		end
	end
	local _, _, _, windStrength = spGetWind()
	write(format('{"t":"r","f":%d,"wind":%.2f,"teams":[%s]}', frame, windStrength or -1, concat(teamParts, ",")))
end

-- One line per snapshot with every unit that can move or is still being built,
-- by unit id. A unit that was destroyed and is still dying (its death
-- animation) is left out: it had its "destroyed" line already.
--   units: [unitID, unitDefID, team, x, z, health%, build%]
local function writeSnapshot(frame)
	lastSnapshotFrame = frame
	local unitParts = {}
	local units = spGetAllUnits()
	table.sort(units)
	for i = 1, #units do
		local unitID = units[i]
		local unitDefID = spGetUnitDefID(unitID)
		if unitDefID and not spGetUnitIsDead(unitID) then
			local health, maxHealth, _, _, buildProgress = spGetUnitHealth(unitID)
			buildProgress = buildProgress or 1
			if not (isStatic[unitDefID] and buildProgress >= 1) then
				local x, _, z = spGetUnitPosition(unitID)
				if x then
					local healthPercent = (health and maxHealth and maxHealth > 0) and floor(100 * health / maxHealth) or 0
					unitParts[#unitParts + 1] = format(
						"[%d,%d,%d,%d,%d,%d,%d]",
						unitID,
						unitDefID,
						spGetUnitTeam(unitID) or -1,
						x,
						z,
						healthPercent < 0 and 0 or healthPercent,
						floor(100 * buildProgress)
					)
				end
			end
		end
	end
	write(format('{"t":"s","f":%d,"units":[%s]}', frame, concat(unitParts, ",")))
end

local function writeEvent(kind, unitID, unitDefID, unitTeam, extra)
	if not writeEvents or finished then
		return
	end
	local x, _, z = spGetUnitPosition(unitID)
	write(
		format(
			'{"t":"%s","f":%d,"u":%d,"d":%d,"team":%d,"x":%d,"z":%d%s}',
			kind,
			spGetGameFrame(),
			unitID,
			unitDefID or -1,
			unitTeam or -1,
			x or -1,
			z or -1,
			extra or ""
		)
	)
end

-- Sight and radar: a line when an enemy unit enters or leaves an ally team's sight
-- ("los") or radar ("radar"), with where it is:
--   {"t":"los","f":frame,"u":unit,"ally":the ally team that sees it,"in":true or false,
--    "x":x,"z":z}
-- The call-in does not say which ally team, so every ally team's state is read and the
-- ones that changed since the last line are written: one per call-in (the counts of
-- call-ins with none or several go to the end line). A unit given to another team is
-- announced again to every ally team that sees it, before the "given" call-in; that is
-- not counted as a call-in without a change. A unit's own ally team is left out;
-- a unit given to another ally team stops being an enemy of it without a line (the
-- "given" line says so), and a unit destroyed gets no "leave" lines.
local function visibilityChanged(unitID, unitTeam, bit, written, kind)
	if finished then
		return
	end
	local unitAllyTeam = allyTeamOfTeam[unitTeam]
	if unitAllyTeam == nil or unitTeam == gaiaTeam or spGetUnitIsDead(unitID) ~= false then
		return -- the neutral team's, or dying: its "destroyed" line is written
	end
	local seen = written[unitID]
	local changes = 0
	for i = 1, #allyTeams do
		local allyTeam = allyTeams[i]
		if allyTeam ~= unitAllyTeam then
			local state = spGetUnitLosState(unitID, allyTeam, true) or 0
			local now = state % (2 * bit) >= bit
			local before = seen ~= nil and seen[allyTeam] == true
			if now ~= before then
				changes = changes + 1
				if not seen then
					seen = {}
					written[unitID] = seen
				end
				seen[allyTeam] = now or nil
				local x, _, z = spGetUnitPosition(unitID)
				write(
					format(
						'{"t":"%s","f":%d,"u":%d,"ally":%d,"in":%s,"x":%d,"z":%d}',
						kind,
						spGetGameFrame(),
						unitID,
						allyTeam,
						now and "true" or "false",
						x or -1,
						z or -1
					)
				)
			end
		end
	end
	if changes == 0 and ownerOf[unitID] == unitTeam then
		visibilityUnmatched = visibilityUnmatched + 1
	elseif changes > 1 then
		visibilityMultiple = visibilityMultiple + 1
	end
end

function widget:UnitEnteredLos(unitID, unitTeam)
	if writeVisibility then
		visibilityChanged(unitID, unitTeam, LOS_INLOS, inSight, "los")
	end
end

function widget:UnitLeftLos(unitID, unitTeam)
	if writeVisibility then
		visibilityChanged(unitID, unitTeam, LOS_INLOS, inSight, "los")
	end
end

function widget:UnitEnteredRadar(unitID, unitTeam)
	if writeVisibility then
		visibilityChanged(unitID, unitTeam, LOS_INRADAR, onRadar, "radar")
	end
end

function widget:UnitLeftRadar(unitID, unitTeam)
	if writeVisibility then
		visibilityChanged(unitID, unitTeam, LOS_INRADAR, onRadar, "radar")
	end
end

-- Features: wrecks, heaps, rocks and trees, the ones with metal or energy to reclaim.
--   "fdef": a feature type, the first time one is written: its name, metal, energy
--          and reclaim time
--   "fcreated": a feature that appeared, with its type, position, metal and energy,
--          and for a wreck the unit type it can be resurrected as ("rez"); the map's
--          own at the frame the widget starts
--   "fdestroyed": a feature gone, with the metal and energy it had left and how
--          much of its reclaim was left (0: reclaimed away)
--   "reclaim": metal and energy a team took from a feature, from frame "from"
--          to frame "f": written when the team stops reclaiming it, when it is
--          gone, and at the end
local function writeFeatureDef(featureDefID)
	featureDefSeen[featureDefID] = true
	local featureDef = FeatureDefs[featureDefID]
	write(
		format(
			'{"t":"fdef","d":%d,"name":%s,"metal":%.0f,"energy":%.0f,"reclaim_time":%.0f}',
			featureDefID,
			jsonString(featureDef and featureDef.name or ""),
			featureDef and featureDef.metal or 0,
			featureDef and featureDef.energy or 0,
			featureDef and featureDef.reclaimTime or 0
		)
	)
end

local function addFeature(featureID)
	if features[featureID] or finished then
		return
	end
	local featureDefID = spGetFeatureDefID(featureID)
	local featureDef = featureDefID and FeatureDefs[featureDefID]
	if not featureDef or featureDef.reclaimable == false then
		return
	end
	local metal, _, energy, _, reclaimLeft = spGetFeatureResources(featureID)
	if not metal or (metal <= 0 and energy <= 0) then
		return
	end
	features[featureID] = { metal, energy, reclaimLeft }
	if not featureDefSeen[featureDefID] then
		writeFeatureDef(featureDefID)
	end
	local resurrectAs = spGetFeatureResurrect(featureID)
	local resurrectDef = resurrectAs and resurrectAs ~= "" and UnitDefNames[resurrectAs]
	local x, _, z = spGetFeaturePosition(featureID)
	write(
		format(
			'{"t":"fcreated","f":%d,"id":%d,"d":%d,"x":%d,"z":%d,"metal":%.1f,"energy":%.1f%s}',
			spGetGameFrame(),
			featureID,
			featureDefID,
			x or -1,
			z or -1,
			metal,
			energy,
			resurrectDef and format(',"rez":%d', resurrectDef.id) or ""
		)
	)
end

local function writeReclaim(featureID, team, sums, frame)
	if sums[1] > 0.05 or sums[2] > 0.05 then
		write(
			format(
				'{"t":"reclaim","f":%d,"id":%d,"team":%d,"from":%d,"metal":%.1f,"energy":%.1f}',
				frame,
				featureID,
				team,
				sums[3],
				sums[1],
				sums[2]
			)
		)
	end
end

-- What a feature gave up to reclaim since it was last seen goes to `teams` ({ [team] =
-- reclaim speed of its builders on it }), split by that speed. Only what went with its reclaim
-- progress, while a builder was seen on it, counts: the game takes the metal and energy
-- of a tree that an explosion fells, and its reclaim progress with it.
local function creditReclaim(featureID, metal, energy, reclaimLeft, teams, frame)
	local seen = features[featureID]
	if not seen or not metal then
		return
	end
	local metalTaken, energyTaken = seen[1] - metal, seen[2] - energy
	local reclaimed = reclaimLeft < seen[3]
	seen[1], seen[2], seen[3] = metal, energy, reclaimLeft
	if not reclaimed or (metalTaken <= 0 and energyTaken <= 0) then
		return -- repaired before it is resurrected, taken by the game, or nothing taken
	end
	metalTaken, energyTaken = math.max(metalTaken, 0), math.max(energyTaken, 0)
	local total = 0
	for _, speed in pairs(teams or {}) do
		total = total + speed
	end
	if total == 0 then
		return
	end
	local sums = reclaimSums[featureID]
	if not sums then
		sums = {}
		reclaimSums[featureID] = sums
	end
	for team, speed in pairs(teams) do
		local teamSums = sums[team]
		if not teamSums then
			teamSums = { 0, 0, frame }
			sums[team] = teamSums
		end
		teamSums[1] = teamSums[1] + metalTaken * speed / total
		teamSums[2] = teamSums[2] + energyTaken * speed / total
	end
end

-- Write a feature's reclaim sums: of every team, or of the teams no longer on it.
local function flushReclaim(featureID, frame, teamsStillOn)
	local sums = reclaimSums[featureID]
	if not sums then
		return
	end
	local teamIDs = {}
	for team in pairs(sums) do
		if not (teamsStillOn and teamsStillOn[team]) then
			teamIDs[#teamIDs + 1] = team
		end
	end
	table.sort(teamIDs)
	for i = 1, #teamIDs do
		writeReclaim(featureID, teamIDs[i], sums[teamIDs[i]], frame)
		sums[teamIDs[i]] = nil
	end
	if next(sums) == nil then
		reclaimSums[featureID] = nil
	end
end

-- The builders reclaiming a feature right now, by team: asked when it is reclaimed away,
-- while the builders that took its last step still point at it.
local function reclaimersNow(featureID)
	local x, _, z = spGetFeaturePosition(featureID)
	if not x then
		return nil
	end
	local radius = maxBuildDistance + (spGetFeatureRadius(featureID) or 0) + 100
	local teams
	local units = spGetUnitsInCylinder(x, z, radius)
	for i = 1, #units do
		local unitID = units[i]
		if builders[unitID] then
			local task, target = spGetUnitWorkerTask(unitID)
			if task == CMD_RECLAIM and target == featureID + MAX_UNITS then
				local team = spGetUnitTeam(unitID)
				teams = teams or {}
				teams[team] = (teams[team] or 0) + builders[unitID]
			end
		end
	end
	return teams
end

function widget:FeatureCreated(featureID)
	if writeEvents then
		addFeature(featureID)
	end
end

function widget:FeatureDestroyed(featureID)
	if not features[featureID] or finished then
		return
	end
	local frame = spGetGameFrame()
	local metal, _, energy, _, reclaimLeft = spGetFeatureResources(featureID)
	if metal then
		local teams = reclaimersBefore[featureID]
		if reclaimLeft and reclaimLeft <= 0 then
			teams = reclaimersNow(featureID) or teams
		end
		creditReclaim(featureID, metal, energy, reclaimLeft, teams, frame)
	end
	flushReclaim(featureID, frame)
	write(
		format(
			'{"t":"fdestroyed","f":%d,"id":%d,"metal":%.1f,"energy":%.1f,"reclaim_left":%.3f}',
			frame,
			featureID,
			metal or -1,
			energy or -1,
			reclaimLeft or -1
		)
	)
	features[featureID] = nil
	reclaimersBefore[featureID] = nil
end

-- What every builder works on, written when it changed since the last sample:
--   "work": builder, its team, the task (build, repair, reclaim, resurrect, capture,
--          restore, or none) and its target, a unit ("unit") or a feature ("feature").
--          Building a unit someone else started is assisting it
-- and the metal and energy that the features being reclaimed gave up since the sample before.
local function addBuilder(unitID, unitDefID)
	if workFrames > 0 and isBuilder[unitDefID] and not builders[unitID] then
		builders[unitID] = isBuilder[unitDefID]
		builderListDirty = true
	end
end

local function removeBuilder(unitID)
	if builders[unitID] then
		builders[unitID] = nil
		lastTask[unitID] = nil
		builderListDirty = true
	end
end

local function sampleWork(frame)
	if builderListDirty then
		builderList = {}
		for unitID in pairs(builders) do
			builderList[#builderList + 1] = unitID
		end
		table.sort(builderList) -- the file must not depend on the order of pairs()
		builderListDirty = false
	end
	local reclaimers = {} -- [featureID] = { [team] = reclaim speed }
	for i = 1, #builderList do
		local unitID = builderList[i]
		local task, target = spGetUnitWorkerTask(unitID)
		local name, targetField = "none", ""
		if task then
			if task < 0 then
				name = "build"
			else
				name = TASK_NAMES[task] or tostring(task)
			end
			if target then
				if target >= MAX_UNITS then
					local featureID = target - MAX_UNITS
					targetField = format(',"feature":%d', featureID)
					if task == CMD_RECLAIM then
						local team = spGetUnitTeam(unitID) or -1
						local teams = reclaimers[featureID]
						if not teams then
							teams = {}
							reclaimers[featureID] = teams
						end
						teams[team] = (teams[team] or 0) + builders[unitID]
					end
				else
					targetField = format(',"unit":%d', target)
				end
			end
		end
		local key = name .. targetField
		if lastTask[unitID] ~= key then
			if not (lastTask[unitID] == nil and name == "none") then
				write(
					format(
						'{"t":"work","f":%d,"u":%d,"team":%d,"task":"%s"%s}',
						frame,
						unitID,
						spGetUnitTeam(unitID) or -1,
						name,
						targetField
					)
				)
			end
			lastTask[unitID] = key
		end
	end
	-- features reclaimed now or at the last sample: what they gave up since, and the
	-- sums of the teams that left them
	local featureIDs = {}
	for featureID in pairs(reclaimers) do
		featureIDs[#featureIDs + 1] = featureID
	end
	for featureID in pairs(reclaimersBefore) do
		if not reclaimers[featureID] then
			featureIDs[#featureIDs + 1] = featureID
		end
	end
	table.sort(featureIDs)
	for i = 1, #featureIDs do
		local featureID = featureIDs[i]
		if features[featureID] then
			local metal, _, energy, _, reclaimLeft = spGetFeatureResources(featureID)
			creditReclaim(
				featureID,
				metal,
				energy,
				reclaimLeft,
				reclaimers[featureID] or reclaimersBefore[featureID],
				frame
			)
			flushReclaim(featureID, frame, reclaimers[featureID])
		end
	end
	reclaimersBefore = reclaimers
end

-- Damage one side does to the other, in two kinds of lines:
--   "hit": the first time a team's unit damages a given enemy unit, with both
--          units' types, so that who met whom, and when, can be told apart
--   "damage": hits and damage per victim team and attacking team, summed over
--          DAMAGE_FRAMES frames, so that a poke can be told from a fight
-- Damage from or to the neutral team is not written.
local function recordDamage(unitID, unitDefID, unitTeam, damage, paralyzer, attackerID, attackerDefID, attackerTeam)
	if finished or not attackerTeam or not unitTeam then
		return
	end
	local victimAllyTeam, attackerAllyTeam = allyTeamOfTeam[unitTeam], allyTeamOfTeam[attackerTeam]
	if victimAllyTeam == attackerAllyTeam or unitTeam == gaiaTeam or attackerTeam == gaiaTeam then
		return
	end
	local key = unitTeam * 256 + attackerTeam
	local sums = damageSums[key]
	if not sums then
		sums = { 0, 0 }
		damageSums[key] = sums
	end
	sums[1] = sums[1] + 1
	sums[2] = sums[2] + (damage or 0)
	local attackers = hitBefore[unitID]
	if not attackers then
		attackers = {}
		hitBefore[unitID] = attackers
	end
	if not attackers[attackerTeam] then
		attackers[attackerTeam] = true
		writeEvent(
			"hit",
			unitID,
			unitDefID,
			unitTeam,
			format(
				',"by":%d,"by_d":%d,"by_team":%d,"damage":%.0f,"paralyzer":%s',
				attackerID or -1,
				attackerDefID or -1,
				attackerTeam,
				damage or 0,
				paralyzer and "true" or "false"
			)
		)
	end
end

-- Who did the damage. BAR's widget handler gives a widget only the first five
-- arguments of UnitDamaged, so the attacker is asked from the engine instead:
-- Spring.GetUnitLastAttacker returns the unit that last damaged the unit. It
-- works the same in every game version, needs no access to the handler, and is
-- left out when there is no attacker (debris, fire, terrain). It doesn't say
-- when that attack happened, so damage without an attacker of its own can be
-- put down to the unit's previous attacker; a unit's first hit is always right.
local attackerSource = "none"

-- Every damage (format 8): summed per victim and attacker over damageFrames, with the
-- types and teams of both as they are now (a unit id is used again after its unit dies).
-- The engine forgets an attacker that died, so damage from its shots still in the air
-- has attacker -1, or the victim's previous attacker when that one is alive.
local function recordPair(frame, unitID, unitDefID, unitTeam, damage, paralyzer, attackerID, attackerDefID, attackerTeam)
	hurtFrame[unitID] = frame
	if attackerID then
		shotFrame[attackerID] = frame
	end
	if healthFrames > 0 and isStatic[unitDefID] and not healthWatched[unitID] then
		local _, _, _, _, buildProgress = spGetUnitHealth(unitID)
		if (buildProgress or 0) >= 1 then
			healthWatched[unitID] = true
		end
	end
	if finished then
		return
	end
	local attackerKey = attackerID or -1
	if writeDamageEvents then
		damageEvents[#damageEvents + 1] = format(
			"[%d,%d,%d,%d,%d,%d,%.1f,%d]",
			unitID,
			unitDefID or -1,
			unitTeam,
			attackerKey,
			attackerDefID or -1,
			attackerTeam or -1,
			damage or 0,
			paralyzer and 1 or 0
		)
	end
	if damageFrames <= 0 then
		return
	end
	local byAttacker = pairSums[unitID]
	if not byAttacker then
		byAttacker = {}
		pairSums[unitID] = byAttacker
	end
	local sums = byAttacker[attackerKey]
	if not sums then
		sums = { unitDefID or -1, unitTeam, attackerDefID or -1, attackerTeam or -1, 0, 0, 0 }
		byAttacker[attackerKey] = sums
	end
	sums[5] = sums[5] + 1
	if paralyzer then
		sums[7] = sums[7] + (damage or 0)
	else
		sums[6] = sums[6] + (damage or 0)
	end
end

function widget:UnitDamaged(unitID, unitDefID, unitTeam, damage, paralyzer)
	if not writeEvents or not unitTeam or unitTeam == gaiaTeam then
		return
	end
	local attackerID = spGetUnitLastAttacker(unitID)
	local attackerTeam = attackerID and spGetUnitTeam(attackerID)
	if not attackerTeam then
		attackerID = nil
	end
	local attackerDefID = attackerID and spGetUnitDefID(attackerID)
	recordPair(spGetGameFrame(), unitID, unitDefID, unitTeam, damage, paralyzer, attackerID, attackerDefID, attackerTeam)
	if not attackerID then
		return
	end
	attackerSource = "last_attacker"
	recordDamage(unitID, unitDefID, unitTeam, damage, paralyzer, attackerID, attackerDefID, attackerTeam)
end

--   "dmg": rows [victim, victimDefID, victimTeam, attacker, attackerDefID, attackerTeam,
--          hits, damage, paralysis], by victim and attacker
local function writePairSums(frame)
	local victims = {}
	for unitID in pairs(pairSums) do
		victims[#victims + 1] = unitID
	end
	if #victims == 0 then
		return
	end
	table.sort(victims)
	local rows = {}
	for i = 1, #victims do
		local byAttacker = pairSums[victims[i]]
		local attackers = {}
		for attackerID in pairs(byAttacker) do
			attackers[#attackers + 1] = attackerID
		end
		table.sort(attackers)
		for j = 1, #attackers do
			local sums = byAttacker[attackers[j]]
			rows[#rows + 1] = format(
				"[%d,%d,%d,%d,%d,%d,%d,%.1f,%.1f]",
				victims[i],
				sums[1],
				sums[2],
				attackers[j],
				sums[3],
				sums[4],
				sums[5],
				sums[6],
				sums[7]
			)
		end
	end
	pairSums = {}
	write(format('{"t":"dmg","f":%d,"rows":[%s]}', frame, concat(rows, ",")))
end

--   "hp": units [unitID, health %] of the structures whose health changed
local function writeHealth(frame)
	local unitIDs = {}
	for unitID in pairs(healthWatched) do
		unitIDs[#unitIDs + 1] = unitID
	end
	if #unitIDs == 0 then
		return
	end
	table.sort(unitIDs)
	local parts = {}
	for i = 1, #unitIDs do
		local unitID = unitIDs[i]
		local health, maxHealth = spGetUnitHealth(unitID)
		if not health or spGetUnitIsDead(unitID) ~= false then
			healthWatched[unitID], healthWritten[unitID] = nil, nil
		else
			local percent = (maxHealth and maxHealth > 0) and floor(100 * health / maxHealth) or 0
			percent = percent < 0 and 0 or percent
			if percent ~= (healthWritten[unitID] or 100) then
				parts[#parts + 1] = format("[%d,%d]", unitID, percent)
				healthWritten[unitID] = percent
			end
			if health >= maxHealth then
				healthWatched[unitID], healthWritten[unitID] = nil, nil
			end
		end
	end
	if #parts > 0 then
		write(format('{"t":"hp","f":%d,"units":[%s]}', frame, concat(parts, ",")))
	end
end

--   "p": units [unitID, x, z, health %] of the units that can move and are engaged
--   "pall": the same for every unit that can move (Reason8PositionUnits 3, to measure)
local function writePositions(frame, kind, everyUnit)
	local unitIDs = {}
	if everyUnit then
		for unitID in pairs(mobile) do
			unitIDs[#unitIDs + 1] = unitID
		end
	else
		local since = frame - engagedFrames
		local candidates = {}
		for unitID, seen in pairs(inSight) do
			if next(seen) then
				candidates[unitID] = true
			end
		end
		for unitID, hurt in pairs(hurtFrame) do
			if hurt >= since then
				candidates[unitID] = true
			else
				hurtFrame[unitID] = nil
			end
		end
		for unitID, shot in pairs(shotFrame) do
			if shot >= since then
				candidates[unitID] = true
			else
				shotFrame[unitID] = nil
			end
		end
		for unitID in pairs(candidates) do
			if mobile[unitID] then
				unitIDs[#unitIDs + 1] = unitID
			end
		end
	end
	table.sort(unitIDs)
	local parts = {}
	for i = 1, #unitIDs do
		local unitID = unitIDs[i]
		if spGetUnitIsDead(unitID) == false then
			local x, _, z = spGetUnitPosition(unitID)
			local health, maxHealth = spGetUnitHealth(unitID)
			if x then
				local percent = (health and maxHealth and maxHealth > 0) and floor(100 * health / maxHealth) or 0
				parts[#parts + 1] = format("[%d,%d,%d,%d]", unitID, x, z, percent < 0 and 0 or percent)
			end
		end
	end
	write(format('{"t":"%s","f":%d,"units":[%s]}', kind, frame, concat(parts, ",")))
end

-- Drop as few orders as possible so the old queue ends where the new one begins.
-- Zero drops and no additions mean the queue did not change.
local function droppedOrders(before, orders)
	for drop = math.max(0, #before - #orders), #before - 1 do
		local kept = #before - drop
		local matches = true
		for index = 1, kept do
			if orders[index] ~= before[index + drop] then
				matches = false
				break
			end
		end
		if matches then
			return drop
		end
	end
	return nil
end

--   "q": a builder's queue: {"t":"q","f":frame,"u":unit,"team":team,"q":[[command id,
--        parameters...],...]} (build orders have the negative unit type id, then x, y, z
--        and facing), or, when the queue is the one written before without its first n
--        orders and with orders added at its end, {"drop":n,"add":[the orders added]}
--        ("add" left out when none were added), or {"head":order} when only its first
--        order changed (the engine rewrites the order it carries out: a move's next point,
--        the feature an area reclaim works on)
local function flushQueueSet(frame, changed, written, kind, eligible, skipHeads, commanded)
	local unitIDs = {}
	for unitID in pairs(changed) do
		unitIDs[#unitIDs + 1] = unitID
		changed[unitID] = nil
	end
	table.sort(unitIDs)
	for i = 1, #unitIDs do
		local unitID = unitIDs[i]
		if eligible[unitID] and spGetUnitIsDead(unitID) == false then
			local commands = spGetUnitCommands(unitID, -1) or {}
			local orders = {}
			for j = 1, #commands do
				local command = commands[j]
				local parts = { tostring(command.id) }
				local params = command.params or {}
				for k = 1, #params do
					parts[#parts + 1] = format("%.0f", params[k])
				end
				orders[j] = "[" .. concat(parts, ",") .. "]"
			end
			local before = written[unitID] or {}
			local dropped = droppedOrders(before, orders)
			if #orders + #before > 0 and not (dropped == 0 and #orders == #before) then
				local body
				local headOnly = not dropped and #orders == #before and #orders > 0
				for j = 2, #orders do
					if headOnly and orders[j] ~= before[j] then
						headOnly = false
					end
				end
				if headOnly and skipHeads and not (commanded and commanded[unitID]) then
					body = nil -- left as written: the reader's queue stays the one before
				elseif headOnly then
					body = format('"head":%s', orders[1])
				elseif dropped then
					local added = {}
					for j = #before - dropped + 1, #orders do
						added[#added + 1] = orders[j]
					end
					body = format('"drop":%d', dropped)
					if #added > 0 then
						body = body .. format(',"add":[%s]', concat(added, ","))
					end
				else
					body = format('"q":[%s]', concat(orders, ","))
				end
				if body then
					write(format('{"t":"%s","f":%d,"u":%d,"team":%d,%s}', kind, frame, unitID, spGetUnitTeam(unitID) or -1, body))
					written[unitID] = orders
				end
			end
		end
	end
end

-- the queues of units that can move and are not builders ("aq", Reason8ArmyQueues)
local armyQueueChanged, armyQueueWritten = {}, {}
-- [unitID] = true for army units that got an order since their queue was last looked at: a
-- change of their first order is then the player's (a new move), not the engine's
local armyCommanded = {}
local armyUnits = {} -- [unitID] = true for finished units that can move and do not build

local function flushQueues(frame)
	if next(queueChanged) then
		timed("q", flushQueueSet, frame, queueChanged, queueWritten, "q", builders)
	end
	if next(armyQueueChanged) then
		timed(
			"aq",
			flushQueueSet,
			frame,
			armyQueueChanged,
			armyQueueWritten,
			"aq",
			armyUnits,
			not armyQueueHeads,
			armyCommanded
		)
		armyCommanded = {}
	end
end

local function queueMayHaveChanged(unitID)
	if writeQueues and builders[unitID] then
		queueChanged[unitID] = true
	elseif writeArmyQueues and armyUnits[unitID] then
		armyQueueChanged[unitID] = true
	end
end

function widget:UnitCommand(unitID)
	queueMayHaveChanged(unitID)
	if writeArmyQueues and armyUnits[unitID] then
		armyCommanded[unitID] = true
	end
end

function widget:UnitCmdDone(unitID)
	queueMayHaveChanged(unitID)
end

-- The engine's statistics of every team, kept every 15 s (format 8):
--   {"t":"stats","team":team,"rows":[[frame, metalUsed, metalProduced, metalExcess,
--     metalReceived, metalSent, energyUsed, energyProduced, energyExcess, energyReceived,
--     energySent, damageDealt, damageReceived, unitsProduced, unitsDied, unitsReceived,
--     unitsSent, unitsCaptured, unitsOutCaptured, unitsKilled],...]}
local STAT_FIELDS = {
	"metalUsed",
	"metalProduced",
	"metalExcess",
	"metalReceived",
	"metalSent",
	"energyUsed",
	"energyProduced",
	"energyExcess",
	"energyReceived",
	"energySent",
	"damageDealt",
	"damageReceived",
	"unitsProduced",
	"unitsDied",
	"unitsReceived",
	"unitsSent",
	"unitsCaptured",
	"unitsOutCaptured",
	"unitsKilled",
}

local function writeTeamStatistics()
	for i = 1, #teams do
		local team = teams[i]
		local count = Spring.GetTeamStatsHistory(team)
		local history = count and count > 0 and Spring.GetTeamStatsHistory(team, 0, count) or {}
		local rows = {}
		for j = 1, #history do
			local entry = history[j]
			local parts = { format("%d", entry.frame or -1) }
			for k = 1, #STAT_FIELDS do
				parts[#parts + 1] = format("%.1f", entry[STAT_FIELDS[k]] or -1)
			end
			rows[#rows + 1] = "[" .. concat(parts, ",") .. "]"
		end
		write(format('{"t":"stats","team":%d,"rows":[%s]}', team, concat(rows, ",")))
	end
end

local function writeDamageSums(frame)
	local keys = {}
	for key in pairs(damageSums) do
		keys[#keys + 1] = key
	end
	table.sort(keys) -- pairs() has no fixed order; the file must not depend on it
	for i = 1, #keys do
		local key = keys[i]
		local sums = damageSums[key]
		write(
			format(
				'{"t":"damage","f":%d,"team":%d,"by_team":%d,"hits":%d,"damage":%.0f}',
				frame,
				floor(key / 256),
				key % 256,
				sums[1],
				sums[2]
			)
		)
		damageSums[key] = nil
	end
end

local function finish(reason, winners)
	if finished or not outputFile then
		return
	end
	local frame = spGetGameFrame()
	if writeEvents then
		-- what the features gave up since they were last seen, and every sum not written yet
		local featureIDs = {}
		for featureID in pairs(features) do
			featureIDs[#featureIDs + 1] = featureID
		end
		table.sort(featureIDs)
		for i = 1, #featureIDs do
			local featureID = featureIDs[i]
			local metal, _, energy, _, reclaimLeft = spGetFeatureResources(featureID)
			creditReclaim(featureID, metal, energy, reclaimLeft, reclaimersBefore[featureID], frame)
			flushReclaim(featureID, frame)
		end
		featureIDs = {}
		for featureID in pairs(reclaimSums) do
			featureIDs[#featureIDs + 1] = featureID
		end
		table.sort(featureIDs)
		for i = 1, #featureIDs do
			flushReclaim(featureIDs[i], frame)
		end
	end
	finished = true
	writeDamageSums(frame)
	if damageFrames > 0 then
		writePairSums(frame)
	end
	if writeDamageEvents and #damageEvents > 0 then
		write(format('{"t":"dev","f":%d,"rows":[%s]}', frame, concat(damageEvents, ",")))
		damageEvents = {}
	end
	if (writeQueues or writeArmyQueues) and (next(queueChanged) or next(armyQueueChanged)) then
		flushQueues(frame)
	end
	if resourceFrames > 0 and lastResourceFrame ~= frame then
		writeResources(frame)
	end
	if snapshotFrames > 0 and lastSnapshotFrame ~= frame then
		writeSnapshot(frame)
	end
	if writeTeamStats then
		writeTeamStatistics()
	end
	-- the metal and energy each team reclaimed, as the game counts it: only game versions
	-- from late 2026 do, in team rules params
	local reclaimedParts = {}
	for i = 1, #teams do
		-- a param never set is no value at all, not nil: read into a local first
		local metal = Spring.GetTeamRulesParam(teams[i], "teamStatsReclaimedMetal")
		local energy = Spring.GetTeamRulesParam(teams[i], "teamStatsReclaimedEnergy")
		metal, energy = tonumber(metal), tonumber(energy)
		if metal or energy then
			reclaimedParts[#reclaimedParts + 1] = format("[%d,%.1f,%.1f]", teams[i], metal or 0, energy or 0)
		end
	end
	write(
		format(
			'{"t":"end","f":%d,"reason":%s,"winners":[%s],"attackers":%s,"sampled":%s%s%s}',
			frame,
			jsonString(reason),
			concat(winners or {}, ","),
			jsonString(attackerSource),
			jsonString(sampleAtFrameStart and "frame_start" or "frame_end"),
			#reclaimedParts > 0 and format(',"game_reclaimed":[%s]', concat(reclaimedParts, ",")) or "",
			writeVisibility
					and format(',"visibility_unmatched":%d,"visibility_multiple":%d', visibilityUnmatched, visibilityMultiple)
				or ""
		)
	)
	if timing then
		local names = {}
		for name in pairs(partSeconds) do
			names[#names + 1] = name
		end
		table.sort(names)
		for _, name in ipairs(names) do
			Spring.Echo(format("[R8] part time %s %.3f s", name, partSeconds[name]))
		end
		Spring.Echo(format("[R8] widget time %.3f s", widgetSeconds))
	end
	if outputFile then
		local file = outputFile
		outputFile = nil
		local closed, closeErr = file:close()
		if not closed then
			abortExport(format("[R8] ERROR: failed to close %s: %s", OUT_PATH, tostring(closeErr or "unknown error")))
		end
	end
end

function widget:Initialize()
	Spring.CreateDir("LuaUI/Config")
	local openErr
	outputFile, openErr = io.open(OUT_PATH, "w")
	if not outputFile then
		abortExport(format("[R8] ERROR: failed to open %s: %s", OUT_PATH, tostring(openErr or "unknown error")))
	end
	writeHeader()
	Spring.SendCommands("specfullview 1")
	if writeEvents then
		-- the features already there: the map's own, before the game starts
		local featureIDs = Spring.GetAllFeatures()
		table.sort(featureIDs)
		for i = 1, #featureIDs do
			addFeature(featureIDs[i])
		end
		for _, unitID in ipairs(spGetAllUnits()) do
			local _, _, _, _, buildProgress = spGetUnitHealth(unitID)
			if (buildProgress or 0) >= 1 then
				local unitDefID = spGetUnitDefID(unitID)
				addBuilder(unitID, unitDefID)
				finishedUnits[unitID] = true
				if unitDefID and not isStatic[unitDefID] then
					mobile[unitID] = true
				end
			end
		end
		if writeVisibility then
			-- the units an enemy sees already, when the widget starts in a running game
			local units = spGetAllUnits()
			table.sort(units)
			for i = 1, #units do
				local unitTeam = spGetUnitTeam(units[i])
				ownerOf[units[i]] = unitTeam
				visibilityChanged(units[i], unitTeam, LOS_INLOS, inSight, "los")
				visibilityChanged(units[i], unitTeam, LOS_INRADAR, onRadar, "radar")
			end
			visibilityUnmatched, visibilityMultiple = 0, 0
		end
	end
	if wantedSpeed > 0 then
		-- a replay plays at 1x unless told otherwise; min = max pins the speed
		Spring.SendCommands("setmaxspeed " .. wantedSpeed, "setminspeed " .. wantedSpeed)
	end
	Spring.Echo(format("[R8] state export on: every %d frames, speed %d, max frame %d", snapshotFrames, wantedSpeed, maxFrame))
end

-- A unit made by a builder names it ("by"); one resurrected names its feature ("rez"):
-- while the unit is made, its resurrector still works on the feature.
function widget:UnitCreated(unitID, unitDefID, unitTeam, builderID)
	ownerOf[unitID] = unitTeam
	local extra
	if builderID then
		extra = format(',"by":%d', builderID)
		local task, target = spGetUnitWorkerTask(builderID)
		if task == CMD_RESURRECT and target and target >= MAX_UNITS then
			extra = extra .. format(',"rez":%d', target - MAX_UNITS)
		end
	end
	writeEvent("created", unitID, unitDefID, unitTeam, extra)
end

function widget:UnitFinished(unitID, unitDefID, unitTeam)
	writeEvent("finished", unitID, unitDefID, unitTeam)
	addBuilder(unitID, unitDefID)
	finishedUnits[unitID] = true
	if unitDefID and canStockpile[unitDefID] then
		stockpilers[unitID] = true
	end
	if unitDefID and not isStatic[unitDefID] then
		mobile[unitID] = true
		if not builders[unitID] and not (UnitDefs[unitDefID] or {}).isFactory then
			armyUnits[unitID] = true
		end
	elseif healthFrames > 0 then
		local health, maxHealth = spGetUnitHealth(unitID)
		if health and maxHealth and health < maxHealth then
			healthWatched[unitID] = true -- damaged while it was built
		end
	end
	queueMayHaveChanged(unitID)
end

-- A destroyed unit: whether it was finished, the attacking unit and its team (a builder
-- for a unit reclaimed, which then says "reclaimed") and the engine's weapon number
-- (negative: not a weapon, such as a crash or self-destruction).
function widget:UnitDestroyed(unitID, unitDefID, unitTeam, attackerID, attackerDefID, attackerTeam, weaponDefID)
	hitBefore[unitID] = nil
	inSight[unitID], onRadar[unitID], ownerOf[unitID] = nil, nil, nil
	mobile[unitID], healthWatched[unitID], healthWritten[unitID] = nil, nil, nil
	finishedUnits[unitID], stockpilers[unitID] = nil, nil
	hurtFrame[unitID], shotFrame[unitID] = nil, nil
	queueChanged[unitID], queueWritten[unitID] = nil, nil
	armyQueueChanged[unitID], armyQueueWritten[unitID], armyUnits[unitID] = nil, nil, nil
	unitStateWritten[unitID], targetWritten[unitID], stockWritten[unitID] = nil, nil, nil
	removeBuilder(unitID)
	local _, _, _, _, buildProgress = spGetUnitHealth(unitID)
	local reclaimed = false
	if attackerID then
		local task, target = spGetUnitWorkerTask(attackerID)
		reclaimed = task == CMD_RECLAIM and target == unitID
	end
	writeEvent(
		"destroyed",
		unitID,
		unitDefID,
		unitTeam,
		format(
			',"built":%s,"by_team":%d,"by":%d%s%s',
			(buildProgress or 1) >= 1 and "true" or "false",
			attackerTeam or -1,
			attackerID or -1,
			weaponDefID and format(',"weapon":%d', weaponDefID) or "",
			reclaimed and ',"reclaimed":true' or ""
		)
	)
end

-- A factory or builder that ran out of orders: BAR's interface lists it as idle, and the
-- player's next order to it is their reaction (ADR 0004).
function widget:UnitIdle(unitID, unitDefID, unitTeam)
	local unitDef = unitDefID and UnitDefs[unitDefID]
	if unitDef and (unitDef.isBuilder or unitDef.isFactory) then
		writeEvent("idle", unitID, unitDefID, unitTeam)
	end
	queueMayHaveChanged(unitID)
end

function widget:UnitGiven(unitID, unitDefID, newTeam, oldTeam)
	writeEvent("given", unitID, unitDefID, newTeam, format(',"from":%d', oldTeam or -1))
	ownerOf[unitID] = newTeam
	queueMayHaveChanged(unitID)
	-- its new ally team no longer counts as seeing an enemy
	local newAllyTeam = allyTeamOfTeam[newTeam]
	for _, written in ipairs({ inSight, onRadar }) do
		if written[unitID] and newAllyTeam then
			written[unitID][newAllyTeam] = nil
		end
	end
end

local function sortedKeys(set)
	local keys = {}
	for key in pairs(set) do
		keys[#keys + 1] = key
	end
	table.sort(keys)
	return keys
end

-- Write the rows of `units` (unitID -> row string) that changed since written[unitID].
local function writeChanged(kind, frame, rows, written)
	local parts = {}
	local unitIDs = sortedKeys(rows)
	for i = 1, #unitIDs do
		local unitID = unitIDs[i]
		local row = rows[unitID]
		if written[unitID] ~= row then
			written[unitID] = row
			parts[#parts + 1] = row
		end
	end
	if #parts > 0 then
		write(format('{"t":"%s","f":%d,"units":[%s]}', kind, frame, concat(parts, ",")))
	end
end

--   "us": units [unitID, fire state, move state, cloaked, active (on), stunned, transporter
--         or -1] of the finished units whose state changed (Reason8UnitStateFrames)
local spGetUnitStates = Spring.GetUnitStates
local spGetUnitIsCloaked = Spring.GetUnitIsCloaked
local spGetUnitIsStunned = Spring.GetUnitIsStunned
local spGetUnitTransporter = Spring.GetUnitTransporter
local function writeUnitStates(frame)
	local rows = {}
	for unitID in pairs(finishedUnits) do
		-- the states as values, not a table: no table made per unit and second
		local fireState, moveState, _, _, active = spGetUnitStates(unitID, false)
		if fireState ~= nil then
			local _, stunned = spGetUnitIsStunned(unitID)
			rows[unitID] = format(
				"[%d,%d,%d,%d,%d,%d,%d]",
				unitID,
				fireState or -1,
				moveState or -1,
				spGetUnitIsCloaked(unitID) and 1 or 0,
				active and 1 or 0,
				stunned and 1 or 0,
				spGetUnitTransporter(unitID) or -1
			)
		end
	end
	writeChanged("us", frame, rows, unitStateWritten)
end

--   "tgt": units [unitID, target kind (1 unit, 2 ground, 3 projectile, 0 none), target unit
--          or -1, 1 if the player chose it] of the first weapon of armed finished units,
--          when it changed (Reason8TargetFrames)
local spGetUnitWeaponTarget = Spring.GetUnitWeaponTarget
local function writeTargets(frame)
	local rows = {}
	for unitID in pairs(finishedUnits) do
		local unitDefID = spGetUnitDefID(unitID)
		if unitDefID and isArmed[unitDefID] then
			local kind, isUser, target = spGetUnitWeaponTarget(unitID, 1)
			rows[unitID] = format(
				"[%d,%d,%d,%d]",
				unitID,
				kind or 0,
				(kind == 1 and type(target) == "number") and target or -1,
				isUser and 1 or 0
			)
		end
	end
	writeChanged("tgt", frame, rows, targetWritten)
end

--   "stock": units [unitID, stockpiled, queued] of the units that stockpile (nuke and
--            anti-nuke silos, and the like), when it changed
local spGetUnitStockpile = Spring.GetUnitStockpile
local function writeStockpiles(frame)
	local rows = {}
	for unitID in pairs(stockpilers) do
		local stocked, queued = spGetUnitStockpile(unitID)
		if stocked then
			rows[unitID] = format("[%d,%d,%d]", unitID, stocked, queued or 0)
		end
	end
	writeChanged("stock", frame, rows, stockWritten)
end

--   "cov": per ally team, which squares of a grid over the map it has in sight and on
--          radar: {"ally":a,"cell":size,"nx":columns,"los":hex,"radar":hex}, four squares
--          to a hex digit, row by row (Reason8CoverageFrames)
local spGetPositionLosState = Spring.GetPositionLosState
local COVERAGE_CELLS = 64
local coverageCell, coverageX, coverageZ, coverageY
local function writeCoverage(frame)
	if not coverageCell then
		coverageCell = math.max(Game.mapSizeX, Game.mapSizeZ) / COVERAGE_CELLS
		coverageX = math.ceil(Game.mapSizeX / coverageCell)
		coverageZ = math.ceil(Game.mapSizeZ / coverageCell)
		coverageY = {}
		for row = 0, coverageZ - 1 do
			for column = 0, coverageX - 1 do
				local x, z = (column + 0.5) * coverageCell, (row + 0.5) * coverageCell
				coverageY[row * coverageX + column + 1] = Spring.GetGroundHeight(x, z) + 10
			end
		end
	end
	for i = 1, #allyTeams do
		local allyTeam = allyTeams[i]
		local los, radar = {}, {}
		local losDigit, radarDigit, bits = 0, 0, 0
		for row = 0, coverageZ - 1 do
			for column = 0, coverageX - 1 do
				local x, z = (column + 0.5) * coverageCell, (row + 0.5) * coverageCell
				local _, inLos, inRadar = spGetPositionLosState(x, coverageY[row * coverageX + column + 1], z, allyTeam)
				losDigit = losDigit * 2 + (inLos and 1 or 0)
				radarDigit = radarDigit * 2 + (inRadar and 1 or 0)
				bits = bits + 1
				if bits == 4 then
					los[#los + 1] = format("%x", losDigit)
					radar[#radar + 1] = format("%x", radarDigit)
					losDigit, radarDigit, bits = 0, 0, 0
				end
			end
		end
		if bits > 0 then
			los[#los + 1] = format("%x", losDigit * 2 ^ (4 - bits))
			radar[#radar + 1] = format("%x", radarDigit * 2 ^ (4 - bits))
		end
		write(
			format(
				'{"t":"cov","f":%d,"ally":%d,"cell":%d,"nx":%d,"los":"%s","radar":"%s"}',
				frame,
				allyTeam,
				coverageCell,
				coverageX,
				concat(los),
				concat(radar)
			)
		)
	end
end

local function sample(frame)
	if frame % DAMAGE_FRAMES == 0 and next(damageSums) then
		writeDamageSums(frame)
	end
	local snapshot = snapshotFrames > 0 and frame % snapshotFrames == 0
	if snapshot or (resourceFrames > 0 and frame % resourceFrames == 0) then
		writeResources(frame)
	end
	if snapshot then
		writeSnapshot(frame)
	end
	if workFrames > 0 and frame % workFrames == 0 then
		sampleWork(frame)
	end
	if damageFrames > 0 and frame % damageFrames == 0 then
		timed("dmg", writePairSums, frame)
	end
	if writeDamageEvents and #damageEvents > 0 then
		write(format('{"t":"dev","f":%d,"rows":[%s]}', frame, concat(damageEvents, ",")))
		damageEvents = {}
	end
	if healthFrames > 0 and frame % healthFrames == 0 then
		timed("hp", writeHealth, frame)
	end
	if positionFrames > 0 and frame % positionFrames == 0 and not snapshot then
		if positionUnits ~= 2 then
			timed("p", writePositions, frame, "p", false)
		end
		if positionUnits >= 2 then
			timed("p", writePositions, frame, positionUnits == 2 and "p" or "pall", true)
		end
	end
	if (writeQueues or writeArmyQueues) and (next(queueChanged) or next(armyQueueChanged)) then
		flushQueues(frame)
	end
	if stockpileFrames > 0 and frame % stockpileFrames == 0 then
		timed("stock", writeStockpiles, frame)
	end
	if stateFrames > 0 and frame % stateFrames == 0 then
		timed("us", writeUnitStates, frame)
	end
	if targetFrames > 0 and frame % targetFrames == 0 then
		timed("tgt", writeTargets, frame)
	end
	if coverageFrames > 0 and frame % coverageFrames == 0 then
		timed("cov", writeCoverage, frame)
	end
	if frame % 1800 == 0 then
		Spring.Echo(format("[R8] minute %d", frame / 1800)) -- the engine log's time of each game minute
	end
	if maxFrame > 0 and frame >= maxFrame then
		finish("maxframe")
		Spring.SendCommands("quitforce")
	end
end

function widget:GameFramePost(frame)
	framePostSeen = true
	if not finished and not sampleAtFrameStart then
		sample(frame)
	end
end

function widget:GameFrame(frame)
	if finished then
		return
	end
	if not framePostSeen and frame >= 2 then
		sampleAtFrameStart = true -- GameFramePost(frame - 1) never came
	end
	if sampleAtFrameStart then
		sample(frame)
	end
end

function widget:GameOver(winners)
	finish("gameover", winners)
	Spring.SendCommands("quitforce")
end

function widget:Shutdown()
	finish("shutdown")
end

-- With Reason8Timing, every call-in adds the time it takes to widgetSeconds, which the end
-- logs: the widget's own cost, apart from the engine's.
if timing then
	local spGetTimer, spDiffTimers = Spring.GetTimer, Spring.DiffTimers
	for _, name in ipairs({
		"UnitEnteredLos",
		"UnitLeftLos",
		"UnitEnteredRadar",
		"UnitLeftRadar",
		"FeatureCreated",
		"FeatureDestroyed",
		"UnitDamaged",
		"UnitCommand",
		"UnitCmdDone",
		"UnitCreated",
		"UnitFinished",
		"UnitDestroyed",
		"UnitIdle",
		"UnitGiven",
		"GameFramePost",
		"GameFrame",
	}) do
		local callIn = widget[name]
		widget[name] = function(...)
			local started = spGetTimer()
			local a, b, c = callIn(...)
			widgetSeconds = widgetSeconds + spDiffTimers(spGetTimer(), started)
			return a, b, c
		end
	end
end
