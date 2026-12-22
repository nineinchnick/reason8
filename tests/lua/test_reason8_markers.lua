-- Run from the repository root with Lua 5.1.
widget = {}
local sent = {}
local frame, hostAlly = 0, 0
local active, spectator, unavailable = true, false, false
local recipient = 6
Spring = {
	GetGameFrame = function() return frame end,
	GetMyPlayerID = function() return 0 end,
	GetPlayerInfo = function(player)
		if player == 0 then return "host", active, spectator, 0, hostAlly end
		if player == 99 then return end
		return "player", player ~= 4, player == 3, player, player == 2 and 8 or 0
	end,
	GetTeamList = function(ally)
		if unavailable then return end
		if ally == 9 then return {9} end
		if ally == 8 then return {8} end
		return {1, 5, 6, 7}
	end,
	GetAIInfo = function(team)
		if team == 1 then return end
		if team == 5 then return 1, "other", 2, "Reason8" end
		if team == 8 then return 2, "other", 0, "BARb" end
		return 3, "local", 0, "Reason8"
	end,
	SendSkirmishAIMessage = function(team, message)
		if team == 6 and recipient == 7 then return false end
		assert(team == recipient)
		sent[#sent + 1] = message
		return true
	end,
}
dofile("ai/lua/reason8_markers.lua")
widget:Initialize()
assert(#sent == 0)
frame = 1
widget:GameFrame(frame)
assert(sent[1] == "R8RELAY1 0")
for _, player in ipairs({2, 3, 4, 99}) do
	widget:MapDrawCmd(player, "point", 1, 2, 3, "ignored")
end
widget:MapDrawCmd(1, "line", 1, 2, 3)
widget:MapDrawCmd(1, "erase", 1, 2, 3)
assert(#sent == 1)
assert(not widget:MapDrawCmd(1, "point", 3405, 0, 8380, "Need help"))
widget:MapDrawCmd(0, "point", 1.25, 100, 2.5)
assert(sent[2] == "R8POINT1 1 3405 8380 Need help")
assert(sent[3] == "R8POINT1 0 1.25 2.5 ")
widget:Shutdown()
assert(sent[4] == "R8RELAY1 off" and #sent == 4)

frame = 300
spectator = true
widget:Initialize()
widget:GameFrame(frame)
widget:MapDrawCmd(0, "point", 1, 2, 3)
assert(#sent == 4)
spectator = false
widget:PlayerChanged(0)
assert(sent[5] == "R8RELAY1 0")
spectator = true
widget:PlayerChanged(0)
assert(sent[6] == "R8RELAY1 off")
widget:Shutdown()
assert(#sent == 6)

spectator = false
unavailable = true
widget:Initialize()
widget:MapDrawCmd(1, "point", 1, 2, 3)
assert(#sent == 6)
unavailable = false
recipient = 7
widget:GameFrame(frame + 1)
widget:GameFrame(frame + 2)
assert(sent[7] == "R8RELAY1 0" and #sent == 7)
active = false
widget:PlayerChanged(0)
assert(sent[8] == "R8RELAY1 off")
active = true
dofile("ai/lua/reason8_markers.lua")
widget:Initialize()
assert(sent[9] == "R8RELAY1 0")
hostAlly = 8
widget:PlayerChanged(0)
assert(sent[10] == "R8RELAY1 off")
hostAlly, recipient = 9, 9
widget:PlayerChanged(0)
assert(sent[11] == "R8RELAY1 0")
spectator = true
widget:Shutdown()
assert(sent[12] == "R8RELAY1 off" and #sent == 12)
