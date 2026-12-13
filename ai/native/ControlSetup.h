/* Reason8 army controllers' setup: what the controllers of `army_control`
 * (PlayerController.cpp, GeneralController.cpp) read when they start, the AI
 * options, their models' JSON files and the game's seed. GPL-2.0-or-later. */

#ifndef REASON8_CONTROL_SETUP_H
#define REASON8_CONTROL_SETUP_H

#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include "json/json.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>

namespace reason8 {

/* Whether an AI option is on: anything but "off", none included. */
inline bool OptionOn(const SSkirmishAICallback* engine, int id, const char* key)
{
	const char* value = engine->SkirmishAI_OptionValues_getValueByKey(id, key);
	return value == nullptr || *value == '\0' || std::strcmp(value, "off") != 0;
}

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
		if (given[static_cast<Json::ArrayIndex>(index)].asString() != expected[index]) {
			return false;
		}
	}
	return true;
}

/* The seed of the game's random numbers in the start script (FixedRNGSeed),
 * else a hash of the whole script: the same start gives the same draws. */
inline std::uint64_t GameSeed(const char* script)
{
	const std::string text = script == nullptr ? "" : script;
	const std::string key = "FixedRNGSeed=";
	const std::size_t at = text.find(key);
	if (at != std::string::npos) {
		return std::strtoull(text.c_str() + at + key.size(), nullptr, 10);
	}
	return std::hash<std::string>()(text);
}

}  // namespace reason8

#endif  // REASON8_CONTROL_SETUP_H
