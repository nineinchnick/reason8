/* Reason8 unit classes told from the engine's unit defs, by the rules of
 * reason8.analysis.unit_classes, for the parts of the library that have no
 * army model's classes: the pings and the governor's records.
 * GPL-2.0-or-later. */

#ifndef REASON8_UNIT_CLASSES_H
#define REASON8_UNIT_CLASSES_H

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace reason8 {

/* The classes of unit types when no army model gives them, told from the
 * engine's unit defs by the rules of reason8.analysis.unit_classes; the army's
 * ground classes are not told apart (raiders, assault and artillery are all
 * assault), since only what is army matters to the threats. */
inline const std::vector<std::string> ENGINE_CLASS_NAMES = {
	"commander", "builder", "factory", "scout", "assault", "antiair", "support", "air", "naval", "defence", "structure", "other"};

/* The weapon defs of a unit type's weapons that fight: not those some units
 * carry to aim or to show a range, nor melee ones (unit_classes._weapons). */
inline std::vector<int> FightingWeapons(const SSkirmishAICallback* engine, int skirmishAIId, int defId)
{
	std::vector<int> weapons;
	const int mounts = engine->UnitDef_getWeaponMounts(skirmishAIId, defId);
	for (int mount = 0; mount < mounts; ++mount) {
		const int weaponDef = engine->UnitDef_WeaponMount_getWeaponDef(skirmishAIId, defId, mount);
		if (weaponDef < 0) {
			continue;
		}
		const char* weaponName = engine->WeaponDef_getName(skirmishAIId, weaponDef);
		const char* weaponType = engine->WeaponDef_getType(skirmishAIId, weaponDef);
		std::string lowered = weaponName == nullptr ? "" : weaponName;
		std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
		if (lowered.find("bogus") == std::string::npos && lowered.find("dummy") == std::string::npos
			&& (weaponType == nullptr || std::strcmp(weaponType, "Melee") != 0)) {
			weapons.push_back(weaponDef);
		}
	}
	return weapons;
}

/* The class of a unit type among ENGINE_CLASS_NAMES, from its unit def
 * (reason8.analysis.unit_classes.unit_class). */
inline int EngineUnitClass(const SSkirmishAICallback* engine, int skirmishAIId, int defId)
{
	const auto index = [](const char* name) {
		return static_cast<int>(std::find(ENGINE_CLASS_NAMES.begin(), ENGINE_CLASS_NAMES.end(), name) - ENGINE_CLASS_NAMES.begin());
	};
	std::map<std::string, std::string> custom;
	const int size = engine->UnitDef_getCustomParams(skirmishAIId, defId, nullptr, nullptr);
	if (size > 0) {
		std::vector<const char*> keys(size), values(size);
		engine->UnitDef_getCustomParams(skirmishAIId, defId, keys.data(), values.data());
		for (int at = 0; at < size; ++at) {
			if (keys[at] != nullptr && values[at] != nullptr) {
				custom[keys[at]] = values[at];
			}
		}
	}
	const auto param = [&custom](const char* key) {
		const auto found = custom.find(key);
		return found == custom.end() ? std::string() : found->second;
	};
	const std::string commander = param("iscommander");
	if (!commander.empty() && commander != "0" && commander != "false") {
		return index("commander");
	}
	const bool moves = engine->UnitDef_getSpeed(skirmishAIId, defId) > 0.f;
	const bool armed = !FightingWeapons(engine, skirmishAIId, defId).empty();
	const bool antiAir = param("unitgroup") == "aa";
	if (engine->UnitDef_getBuildSpeed(skirmishAIId, defId) > 0.f) {
		return !moves && engine->UnitDef_getBuildOptions(skirmishAIId, defId, nullptr, 0) > 0 ? index("factory") : index("builder");
	}
	if (!moves) {
		return armed ? index("defence") : index("structure");
	}
	if (engine->UnitDef_isAbleToFly(skirmishAIId, defId)) {
		return index("air");
	}
	const char* moveName = engine->UnitDef_isMoveDataAvailable(skirmishAIId, defId) ? engine->UnitDef_MoveData_getName(skirmishAIId, defId) : nullptr;
	std::string movement = moveName == nullptr ? "" : moveName;
	std::transform(movement.begin(), movement.end(), movement.begin(), [](unsigned char c) { return std::toupper(c); });
	if (movement.rfind("BOAT", 0) == 0 || movement.rfind("UBOAT", 0) == 0) {
		return index("naval");
	}
	// a category whose name has "scout" in it, read without creating one
	// (Game_getCategoryFlag would)
	const unsigned int categories = static_cast<unsigned int>(engine->UnitDef_getCategory(skirmishAIId, defId));
	for (unsigned int bit = 1; bit != 0; bit <<= 1) {
		if ((categories & bit) == 0) {
			continue;
		}
		char name[64] = {0};
		engine->Game_getCategoryName(skirmishAIId, static_cast<int>(bit), name, sizeof(name));
		std::string lowered = name;
		std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) { return std::tolower(c); });
		if (lowered.find("scout") != std::string::npos) {
			return index("scout");
		}
	}
	if (!armed) {
		return index("support");
	}
	return antiAir ? index("antiair") : index("assault");
}

}  // namespace reason8

#endif  // REASON8_UNIT_CLASSES_H
