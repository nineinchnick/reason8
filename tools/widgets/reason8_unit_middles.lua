function widget:GetInfo()
	return {
		name = "Reason8 unit middles",
		desc = "How far each unit type's middle point (what the AI interface reads) lies from its base point (what the state export writes), in x and z",
		layer = 0,
		enabled = true,
	}
end

local floor, abs, max, format = math.floor, math.abs, math.max, string.format
local spGetAllUnits, spGetUnitDefID, spGetUnitPosition = Spring.GetAllUnits, Spring.GetUnitDefID, Spring.GetUnitPosition
local gaps = {} -- unit def name -> {lines, max |dx|, max |dz|, max of the larger, truncations that differ}

local function sample()
	for _, unitID in ipairs(spGetAllUnits()) do
		local defID = spGetUnitDefID(unitID)
		local px, _, pz, mx, _, mz = spGetUnitPosition(unitID, true)
		if defID and px and mx then
			local name = UnitDefs[defID].name
			local gap = gaps[name]
			if not gap then
				gap = { 0, 0, 0, 0, 0 }
				gaps[name] = gap
			end
			local dx, dz = abs(mx - px), abs(mz - pz)
			gap[1] = gap[1] + 1
			gap[2] = max(gap[2], dx)
			gap[3] = max(gap[3], dz)
			gap[4] = max(gap[4], max(dx, dz))
			if floor(mx / 1024) ~= floor(px / 1024) or floor(mz / 1024) ~= floor(pz / 1024) then
				gap[5] = gap[5] + 1
			end
		end
	end
end

local function report(frame)
	for name, gap in pairs(gaps) do
		Spring.Echo(format("[R8MID] %d %s %d %.6f %.6f %.6f %d", frame, name, gap[1], gap[2], gap[3], gap[4], gap[5]))
	end
end

function widget:GameFramePost(frame)
	if frame % 30 == 0 and frame % 150 ~= 0 then
		sample()
	end
	if frame % 1800 == 0 then
		report(frame)
	end
end
