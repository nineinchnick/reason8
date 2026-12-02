--------------------------------------------------------------------------------
-- reason8_scenario_orders.lua -- gives the scripted team of a scenario its orders.
--
-- A scenario (`reason8 eval scenario`) starts a game from a fixed situation: the
-- game's own "Scenario Loadout" gadget places every unit of the start script's
-- `scenariooptions`. The enemy group of a scenario belongs to a team no AI
-- plays, and this widget tells it where to go: at each order's frame, every unit
-- the team has then gets the order (move, fight or patrol to a place), in place
-- of what it was doing or queued after it.
--
-- The host spectates, and a spectator may command units only in the engine's
-- god mode, which the scenario's start script turns on (`cheat`, `godmode`, in
-- its `debugcommands`). Nothing else uses it: the bot plays through the engine's
-- interface for AIs as in any game.
--
-- Settings, from springsettings.cfg, written by reason8/evaluation/scenario.py:
--   Reason8ScenarioOrders  the orders, separated by "|", each
--                          "frame,team,command,x,z,queued" (queued: 0 or 1)
--------------------------------------------------------------------------------

function widget:GetInfo()
	return {
		name = "Reason8 scenario orders",
		desc = "Gives the scripted team of a scenario its orders",
		author = "Reason8",
		date = "2026",
		license = "GNU GPL, v2",
		layer = 0,
		enabled = true,
	}
end

local COMMANDS = { move = CMD.MOVE, fight = CMD.FIGHT, patrol = CMD.PATROL }

local ordersByFrame = {}
local lastFrame = -1

local function readOrders(text)
	for part in string.gmatch(text, "[^|]+") do
		local frame, team, command, x, z, queued = string.match(part, "^(%d+),(%d+),(%a+),(%-?[%d.]+),(%-?[%d.]+),([01])$")
		if frame and COMMANDS[command] then
			frame = tonumber(frame)
			ordersByFrame[frame] = ordersByFrame[frame] or {}
			table.insert(ordersByFrame[frame], {
				team = tonumber(team),
				command = command,
				x = tonumber(x),
				z = tonumber(z),
				queued = queued == "1",
			})
			lastFrame = math.max(lastFrame, frame)
		else
			Spring.Echo("[R8] scenario order not understood: " .. part)
		end
	end
end

function widget:Initialize()
	readOrders(Spring.GetConfigString("Reason8ScenarioOrders", ""))
	if lastFrame < 0 then
		widgetHandler:RemoveWidget()
	end
end

function widget:GameFrame(frame)
	local orders = ordersByFrame[frame]
	if orders then
		for _, order in ipairs(orders) do
			local units = Spring.GetTeamUnits(order.team) or {}
			table.sort(units)
			local height = Spring.GetGroundHeight(order.x, order.z)
			Spring.GiveOrderToUnitArray(
				units,
				COMMANDS[order.command],
				{ order.x, height, order.z },
				order.queued and { "shift" } or {}
			)
			Spring.Echo(
				string.format(
					"[R8] scenario order: frame %d, team %d, %d units, %s to %d, %d%s",
					frame,
					order.team,
					#units,
					order.command,
					order.x,
					order.z,
					order.queued and ", queued" or ""
				)
			)
		end
	end
	if frame >= lastFrame then
		widgetHandler:RemoveWidget()
	end
end
