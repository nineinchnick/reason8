/* Reason8 army control: who commands the army, the AI option `army_control`
 * (ADR 0006). GPL-2.0-or-later.
 *
 *   barb     BARb's military manager commands the whole army (the default).
 *   threats  The army model answers threats with the units it chooses
 *            (ArmyAnswers.h); BARb's manager commands the army otherwise.
 */

#ifndef REASON8_ARMY_CONTROL_H
#define REASON8_ARMY_CONTROL_H

#include <cstring>

namespace reason8 {

enum class ArmyControlMode { BARB, THREATS };

constexpr const char* ARMY_CONTROL_OPTION = "army_control";

/* The mode an option's value names; false for a value that names none. */
inline bool ParseArmyControl(const char* value, ArmyControlMode& mode)
{
	if (value == nullptr || *value == '\0' || std::strcmp(value, "barb") == 0) {
		mode = ArmyControlMode::BARB;
		return true;
	}
	if (std::strcmp(value, "threats") == 0) {
		mode = ArmyControlMode::THREATS;
		return true;
	}
	mode = ArmyControlMode::BARB;
	return false;
}

}  // namespace reason8

#endif  // REASON8_ARMY_CONTROL_H
