--------------------------------------------------------------------------------
-- reason8_weapon_names.lua -- writes what each weapon number of the game is.
--
-- The state export writes a destroyed unit's weapon as the engine's number, the
-- place of the weapon's name in the game version's sorted list of weapons, so a
-- number means another weapon in another version. Loaded once per game version
-- (tools/own_games_weapons.py), this widget writes, before the first frame:
--   reason8_weapon_names.tsv  every weapon number with its name and the radius
--                             its explosion damages (damageAreaOfEffect)
--   reason8_unit_weapons.tsv  every unit type with the weapon it dies with
--                             (explosion), the one it destroys itself with
--                             (self_destruct) and each weapon it fires (shot)
-- and quits the game.
--------------------------------------------------------------------------------

function widget:GetInfo()
	return {
		name = "Reason8 weapon names",
		desc = "Writes the name of each weapon number and the unit types' weapons",
		author = "Reason8",
		date = "2026",
		license = "GNU GPL, v2",
		layer = 0,
		enabled = true,
	}
end

local function writeWeapons(path)
	local file = io.open(path, "w")
	file:write("weapon_def\tname\tarea_of_effect\n")
	for id, def in pairs(WeaponDefs) do
		file:write(string.format("%d\t%s\t%s\n", id, def.name, tostring(def.damageAreaOfEffect)))
	end
	file:close()
end

local function writeUnitWeapons(path)
	local file = io.open(path, "w")
	file:write("unit_def\trole\tweapon\n")
	for _, def in pairs(UnitDefs) do
		if def.deathExplosion then
			file:write(string.format("%s\texplosion\t%s\n", def.name, def.deathExplosion))
		end
		if def.selfDExplosion then
			file:write(string.format("%s\tself_destruct\t%s\n", def.name, def.selfDExplosion))
		end
		for _, weapon in ipairs(def.weapons) do
			file:write(string.format("%s\tshot\t%s\n", def.name, WeaponDefs[weapon.weaponDef].name))
		end
	end
	file:close()
end

function widget:Initialize()
	writeWeapons("LuaUI/Config/reason8_weapon_names.tsv")
	writeUnitWeapons("LuaUI/Config/reason8_unit_weapons.tsv")
	Spring.SendCommands("quitforce")
end
