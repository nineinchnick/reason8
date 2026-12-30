/* Reason8 AI option parsers shared across native components. GPL-2.0-or-later. */

#ifndef REASON8_AI_OPTIONS_H
#define REASON8_AI_OPTIONS_H

#include <string_view>

namespace reason8 {

/* Parses an AI option whose valid values are "on" and "off". nullptr or empty
 * string returns `defaultOn` with `valid = true`. Any other value fails safe
 * to `defaultOn` with `valid = false`. */
inline bool ParseOnOffOption(const char* value, bool defaultOn, bool& valid)
{
	if (value == nullptr || *value == '\0') {
		valid = true;
		return defaultOn;
	}
	const std::string_view text(value);
	if (text == "on") {
		valid = true;
		return true;
	}
	if (text == "off") {
		valid = true;
		return false;
	}
	valid = false;
	return defaultOn;
}

}  // namespace reason8

#endif  // REASON8_AI_OPTIONS_H
