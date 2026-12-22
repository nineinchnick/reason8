-- Trusted hosts only. MapDrawCmd cannot distinguish local drawings from
-- network points. GPL-2.0-or-later.
function widget:GetInfo()
	return {
		name = "Reason8 markers",
		desc = "Relay allied points to the local Reason8 team board",
		author = "Reason8",
		layer = 0,
		enabled = false,
	}
end

local function send(ally, message)
	local host = Spring.GetMyPlayerID()
	local teams = Spring.GetTeamList(ally)
	if not teams then
		return false
	end
	for _, team in ipairs(teams) do
		local _, _, owner, name = Spring.GetAIInfo(team)
		if owner == host and name == "Reason8" then
			-- A single delivery serves every subscriber on this ally board.
			if Spring.SendSkirmishAIMessage(team, message) then
				return true
			end
		end
	end
end

local relayedAlly
local waiting = true

local function stopRelay()
	if relayedAlly then
		send(relayedAlly, "R8RELAY1 off")
		relayedAlly = nil
	end
end

local function updateRelay()
	local host = Spring.GetMyPlayerID()
	local _, active, spectator, _, ally = Spring.GetPlayerInfo(host, false)
	if spectator or not active or ally ~= relayedAlly then
		stopRelay()
	end
	waiting = active and not spectator and ally and not relayedAlly
	if waiting and send(ally, "R8RELAY1 " .. host) then
		relayedAlly = ally
		waiting = false
	end
end

function widget:Initialize()
	if Spring.GetGameFrame() >= 1 then
		updateRelay()
	end
end

function widget:PlayerChanged(player)
	if player == Spring.GetMyPlayerID() and Spring.GetGameFrame() >= 1 then
		updateRelay()
	end
end

function widget:GameFrame(frame)
	if waiting and frame >= 1 then
		updateRelay()
	end
end

function widget:Shutdown()
	stopRelay()
end

function widget:MapDrawCmd(player, kind, x, _, z, label)
	if kind ~= "point" then
		return
	end
	local _, active, spectator, _, ally = Spring.GetPlayerInfo(player, false)
	if not active or spectator or not ally then
		return
	end
	send(ally, string.format("R8POINT1 %d %.9g %.9g %s", player, x, z, label or ""))
end
