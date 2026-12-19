--------------------------------------------------------------------------------
-- structure_middles.lua -- logs where each structure's base and middle are.
--
-- The engine's interface for AIs gives a unit's place as the middle of its
-- body, the state export its base. tools/structure_middles.py starts a game
-- with every structure type in each facing and reads these lines to make the
-- table with which the library puts a structure back on its base.
--
-- Logs, at the frames below, one line per unit:
--   [R8] middle <frame> <unit type> <facing> <base x> <base z> <middle x> <middle z>
--------------------------------------------------------------------------------

function widget:GetInfo()
	return {
		name = "Reason8 structure middles",
		desc = "Logs each structure's base and middle",
		author = "Reason8",
		date = "2026",
		license = "GNU GPL, v2",
		layer = 0,
		enabled = true,
	}
end

-- after the game's gadgets set the collision volumes, and once more later, so
-- that a middle that moves (a pop-up turret opening) shows as a difference
local FRAMES = { [60] = true, [600] = true }

function widget:GameFrame(frame)
	if not FRAMES[frame] then
		return
	end
	for _, unitID in ipairs(Spring.GetAllUnits()) do
		local defID = Spring.GetUnitDefID(unitID)
		local bx, _, bz, mx, _, mz = Spring.GetUnitPosition(unitID, true)
		if defID and bx then
			Spring.Echo(string.format(
				"[R8] middle %d %s %d %.4f %.4f %.4f %.4f",
				frame, UnitDefs[defID].name, Spring.GetUnitBuildFacing(unitID) or -1, bx, bz, mx, mz))
		end
	end
end
