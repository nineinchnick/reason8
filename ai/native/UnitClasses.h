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
enum class UnitClass { COMMANDER, BUILDER, FACTORY, SCOUT, ASSAULT, ANTIAIR, SUPPORT, AIR, NAVAL, DEFENCE, STRUCTURE, OTHER };

/* The names of the classes, in UnitClass's order. */
inline const std::vector<std::string> ENGINE_CLASS_NAMES = {
	"commander", "builder", "factory", "scout", "assault", "antiair", "support", "air", "naval", "defence", "structure", "other"};

/* The custom parameters of a unit type, by name. */
inline std::map<std::string, std::string> CustomParameters(const SSkirmishAICallback* engine, int skirmishAIId, int defId)
{
	std::map<std::string, std::string> custom;
	const int size = engine->UnitDef_getCustomParams(skirmishAIId, defId, nullptr, nullptr);
	if (size <= 0) {
		return custom;
	}
	std::vector<const char*> keys(size), values(size);
	engine->UnitDef_getCustomParams(skirmishAIId, defId, keys.data(), values.data());
	for (int at = 0; at < size; ++at) {
		if (keys[at] != nullptr && values[at] != nullptr) {
			custom[keys[at]] = values[at];
		}
	}
	return custom;
}

/* The class of a unit type, from its unit def
 * (reason8.analysis.unit_classes.unit_class). */
inline UnitClass EngineUnitClass(const SSkirmishAICallback* engine, int skirmishAIId, int defId)
{
	const std::map<std::string, std::string> custom = CustomParameters(engine, skirmishAIId, defId);
	const auto customParameter = [&custom](const char* key) {
		const auto found = custom.find(key);
		return found == custom.end() ? std::string() : found->second;
	};
	const std::string commander = customParameter("iscommander");
	if (!commander.empty() && commander != "0" && commander != "false") {
		return UnitClass::COMMANDER;
	}
	const bool moves = engine->UnitDef_getSpeed(skirmishAIId, defId) > 0.f;
	// Match unit_classes._weapons: exclude aiming and range dummies,
	// melee weapons and missile interceptors.
	bool armed = false;
	const int mounts = engine->UnitDef_getWeaponMounts(skirmishAIId, defId);
	for (int mount = 0; mount < mounts && !armed; ++mount) {
		const int weaponDef = engine->UnitDef_WeaponMount_getWeaponDef(skirmishAIId, defId, mount);
		if (weaponDef < 0) {
			continue;
		}
		const char* weaponName = engine->WeaponDef_getName(skirmishAIId, weaponDef);
		const char* weaponType = engine->WeaponDef_getType(skirmishAIId, weaponDef);
		std::string lowered = weaponName == nullptr ? "" : weaponName;
		std::ranges::transform(lowered, lowered.begin(), [](unsigned char c) { return std::tolower(c); });
		armed = lowered.find("bogus") == std::string::npos && lowered.find("dummy") == std::string::npos
			&& (weaponType == nullptr || std::strcmp(weaponType, "Melee") != 0)
			&& (engine->WeaponDef_getInterceptor == nullptr || engine->WeaponDef_getInterceptor(skirmishAIId, weaponDef) == 0);
	}
	const bool antiAir = customParameter("unitgroup") == "aa";
	if (engine->UnitDef_getBuildSpeed(skirmishAIId, defId) > 0.f) {
		return !moves && engine->UnitDef_getBuildOptions(skirmishAIId, defId, nullptr, 0) > 0 ? UnitClass::FACTORY : UnitClass::BUILDER;
	}
	if (!moves) {
		return armed ? UnitClass::DEFENCE : UnitClass::STRUCTURE;
	}
	if (engine->UnitDef_isAbleToFly(skirmishAIId, defId)) {
		return UnitClass::AIR;
	}
	const char* moveName = engine->UnitDef_isMoveDataAvailable(skirmishAIId, defId) ? engine->UnitDef_MoveData_getName(skirmishAIId, defId) : nullptr;
	std::string movement = moveName == nullptr ? "" : moveName;
	std::ranges::transform(movement, movement.begin(), [](unsigned char c) { return std::toupper(c); });
	if (movement.starts_with("BOAT") || movement.starts_with("UBOAT")) {
		return UnitClass::NAVAL;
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
		std::ranges::transform(lowered, lowered.begin(), [](unsigned char c) { return std::tolower(c); });
		if (lowered.find("scout") != std::string::npos) {
			return UnitClass::SCOUT;
		}
	}
	if (!armed) {
		return UnitClass::SUPPORT;
	}
	return antiAir ? UnitClass::ANTIAIR : UnitClass::ASSAULT;
}

}  // namespace reason8

#endif  // REASON8_UNIT_CLASSES_H
