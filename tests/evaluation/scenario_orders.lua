local widgetPath, settingName, orders = arg[1], arg[2], arg[3]
local frame
local removed = false

widget = {}
widgetHandler = {
	RemoveWidget = function() removed = true end,
}
CMD = { MOVE = "move", FIGHT = "fight", PATROL = "patrol" }
Spring = {
	GetConfigString = function(name, default)
		if name == settingName then
			return orders
		end
		return default
	end,
	GetTeamUnits = function(team)
		assert(team == 1)
		return {17, 12}
	end,
	GetGroundHeight = function() return 42 end,
	GiveOrderToUnitArray = function(units, command, position, options)
		local fields = {frame, table.concat(units, ","), command, table.concat(position, ",")}
		for _, option in ipairs(options) do
			table.insert(fields, option)
		end
		print(table.concat(fields, " "))
	end,
	Echo = function() end,
}

dofile(widgetPath)
widget:Initialize()
for current = 0, 1815 do
	assert(not removed)
	frame = current
	widget:GameFrame(frame)
end
assert(removed)
