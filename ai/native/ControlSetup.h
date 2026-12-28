/* General model setup. GPL-2.0-or-later. */
#ifndef REASON8_CONTROL_SETUP_H
#define REASON8_CONTROL_SETUP_H

#include "json/json.h"

#include <array>
#include <fstream>
#include <sstream>
#include <string>

namespace reason8 {

inline bool ReadJson(const std::string& path, Json::Value& document, std::string& error)
{
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		error = "cannot open " + path;
		return false;
	}
	std::stringstream text;
	text << file.rdbuf();
	Json::CharReaderBuilder builder;
	std::string errors;
	if (!Json::parseFromStream(builder, text, &document, &errors)) {
		error = path + ": " + errors;
		return false;
	}
	return true;
}

/* Whether a manifest's list of names is `expected`, in order. */
template <std::size_t N>
bool SameNames(const Json::Value& given, const std::array<const char*, N>& expected)
{
	if (!given.isArray() || given.size() != N) {
		return false;
	}
	for (std::size_t index = 0; index < N; ++index) {
		const Json::Value& element = given[static_cast<Json::ArrayIndex>(index)];
		if (!element.isString() || element.asString() != expected[index]) {
			return false;
		}
	}
	return true;
}

/* Whether a manifest's settings say that the general was trained on whole games. Their
 * `last_frame` has to be there and null: a manifest without one says nothing. */
inline bool TrainedOnWholeGames(const Json::Value& settings)
{
	return settings.isObject() && settings.isMember("last_frame") && settings["last_frame"].isNull();
}

}  // namespace reason8

#endif  // REASON8_CONTROL_SETUP_H
