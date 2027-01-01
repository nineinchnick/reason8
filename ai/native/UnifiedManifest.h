/* Reason8 unified player: the network's manifest (ADR 0006): the graph, its hash, every
 * list the answers index and the difficulty to play at. Knows nothing of the engine.
 * GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_MANIFEST_H
#define REASON8_UNIFIED_MANIFEST_H

#include "UnifiedContract.h"
#include "UnifiedDifficulty.h"

#include "json/json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reason8::unified {

struct Manifest {
	std::string tag;
	std::string onnxFile;  // beside the manifest
	std::string onnxSha256;
	std::vector<int> delayEdges;        // frames: bucket b holds the pauses up to edge b, above edge b - 1
	std::vector<float> distanceEdges;   // camera distances, cut into buckets alike
	std::vector<std::string> maps;
	std::vector<std::string> unitDefs;  // by id; 0 is any the network does not know
	std::unordered_map<std::string, int> unitDefIds;
	Difficulty difficulty = DEFAULT_DIFFICULTY;

	/* The network's id of a unit type, 0 for one it does not know. */
	int UnitDefId(const std::string& name) const
	{
		const auto found = unitDefIds.find(name);
		return found == unitDefIds.end() ? 0 : found->second;
	}

	/* The place of a map in the network's list; the first for one it was not trained
	 * on, as its samples have it. */
	int MapId(std::string_view name) const
	{
		const auto found = std::ranges::find(maps, name);
		return found == maps.end() ? 0 : static_cast<int>(found - maps.begin());
	}
};

/* Checks a manifest and fills `manifest`; false with `error` naming the first key that
 * this library cannot play. */
class ManifestReader {
public:
	ManifestReader(const Json::Value& document, Manifest& manifest, std::string& error)
		: document(document), manifest(manifest), error(error)
	{
	}

	bool Read()
	{
		manifest = {};
		if (!document.isObject()) {
			return Refuse("it is no object");
		}
		const Json::Value& version = document["schema_version"];
		if (!version.isInt() || version.asInt() != SCHEMA_VERSION) {
			return Refuse("schema_version is not " + std::to_string(SCHEMA_VERSION));
		}
		return ReadGraph() && ReadDimensions() && ReadEdges() && ReadActionKinds() && ReadNames("maps", manifest.maps)
			&& ReadUnitDefs() && ReadDifficulty();
	}

private:
	bool Refuse(const std::string& why)
	{
		error = "the unified player's manifest: " + why;
		return false;
	}

	bool ReadGraph()
	{
		const std::pair<const char*, std::string*> texts[] = {
			{"tag", &manifest.tag}, {"onnx_file", &manifest.onnxFile}, {"onnx_sha256", &manifest.onnxSha256}};
		for (const auto& [key, text] : texts) {
			if (!document[key].isString() || document[key].asString().empty()) {
				return Refuse(std::string(key) + " is no text");
			}
			*text = document[key].asString();
		}
		if (manifest.onnxFile.find_first_of("/\\") != std::string::npos) {
			return Refuse("onnx_file is not a file beside it");
		}
		return true;
	}

	bool ReadDimensions()
	{
		const std::pair<const char*, int> expected[] = {
			{"global_f", GLOBAL_FEATURES},
			{"grid", GRID},
			{"minimap_c", MINIMAP_CHANNELS},
			{"vp_grid", VP_GRID},
			{"vp_c", VP_CHANNELS},
			{"mem_steps", MEMORY_STEPS},
			{"mem_f", MEMORY_FEATURES},
			{"n_own", OWN_SLOTS},
			{"own_f", OWN_FEATURES},
			{"n_tgt", TARGET_SLOTS},
			{"tgt_f", TARGET_FEATURES},
		};
		const Json::Value& dimensions = document["dims"];
		if (!dimensions.isObject()) {
			return Refuse("dims is no object");
		}
		for (const auto& [key, size] : expected) {
			if (!dimensions[key].isInt() || dimensions[key].asInt() != size) {
				return Refuse(std::string("dims.") + key + " is not " + std::to_string(size));
			}
		}
		return true;
	}

	/* The edges are frames of a pause and map units of a camera's distance. A pause of
	 * an hour or a camera 100,000 map units away is a broken file, and larger numbers
	 * would overflow what is computed from them. */
	bool ReadEdges()
	{
		constexpr int longestPause = 60 * FRAMES_PER_MINUTE;
		constexpr float farthestCamera = 100000.f;
		return ReadAscending("delay_edges_frames", longestPause, manifest.delayEdges)
			&& ReadAscending("dist_edges_elmos", farthestCamera, manifest.distanceEdges);
	}

	template <typename Number>
	bool ReadAscending(const char* key, Number most, std::vector<Number>& edges)
	{
		if (!document[key].isArray() || document[key].empty()) {
			return Refuse(std::string(key) + " is no list");
		}
		for (const Json::Value& edge : document[key]) {
			if (std::is_integral_v<Number> ? !edge.isInt() : !IsNumber(edge)) {
				return Refuse(std::string(key) + " holds something else than numbers");
			}
			if (edge.asDouble() > most) {
				return Refuse(std::string(key) + " goes past " + std::to_string(most));
			}
			edges.push_back(static_cast<Number>(edge.asDouble()));
			if (edges.back() <= (edges.size() == 1 ? Number{0} : edges[edges.size() - 2])) {
				return Refuse(std::string(key) + " does not ascend from above 0");
			}
		}
		return true;
	}

	bool ReadActionKinds()
	{
		std::vector<std::string> names;
		if (!ReadNames("action_kinds", names)) {
			return false;
		}
		return std::ranges::equal(names, ACTION_NAMES) || Refuse("action_kinds are not this library's");
	}

	bool ReadUnitDefs()
	{
		if (!ReadNames("unit_defs", manifest.unitDefs)) {
			return false;
		}
		for (std::size_t id = 1; id < manifest.unitDefs.size(); ++id) {
			if (!manifest.unitDefIds.emplace(manifest.unitDefs[id], static_cast<int>(id)).second) {
				return Refuse("unit_defs names " + manifest.unitDefs[id] + " twice");
			}
		}
		return true;
	}

	bool ReadNames(const char* key, std::vector<std::string>& names)
	{
		if (!document[key].isArray() || document[key].empty()) {
			return Refuse(std::string(key) + " is no list");
		}
		for (const Json::Value& name : document[key]) {
			if (!name.isString()) {
				return Refuse(std::string(key) + " holds something else than names");
			}
			names.push_back(name.asString());
		}
		return true;
	}

	/* The band the manifest names, DEFAULT_DIFFICULTY without one. It may ask for less
	 * than its band allows, never for more: the caps are the ones of ADR 0004. */
	bool ReadDifficulty()
	{
		const Json::Value& asked = document["difficulty_default"];
		manifest.difficulty = DEFAULT_DIFFICULTY;
		if (asked.isNull()) {
			return true;
		}
		if (!asked.isObject()) {
			return Refuse("difficulty_default is no object");
		}
		if (asked.isMember("name")) {
			const Difficulty* band = asked["name"].isString() ? FindDifficulty(asked["name"].asString()) : nullptr;
			if (band == nullptr) {
				return Refuse("difficulty_default.name is no skill band");
			}
			manifest.difficulty = *band;
		}
		return ReadNumbers(asked, manifest.difficulty) && ReadCaps(asked, manifest.difficulty);
	}

	bool ReadNumbers(const Json::Value& asked, Difficulty& difficulty)
	{
		const std::pair<const char*, float*> numbers[] = {
			{"skill_input", &difficulty.skillInput},
			{"routine_attention_cost", &difficulty.routineAttentionCost},
			{"sampling_temperature", &difficulty.samplingTemperature},
		};
		for (const auto& [key, value] : numbers) {
			if (!asked.isMember(key)) {
				continue;
			}
			if (!IsNumber(asked[key])) {
				return Refuse(std::string("difficulty_default.") + key + " is no number");
			}
			*value = asked[key].asFloat();
		}
		if (difficulty.skillInput < 0.f) {
			return Refuse("difficulty_default.skill_input is negative");
		}
		if (difficulty.samplingTemperature <= 0.f) {
			return Refuse("difficulty_default.sampling_temperature is not above 0");
		}
		if (difficulty.routineAttentionCost != 1.f) {
			return Refuse("difficulty_default.routine_attention_cost is not 1: every click counts in full");
		}
		return true;
	}

	bool ReadCaps(const Json::Value& asked, Difficulty& difficulty)
	{
		const std::pair<const char*, int*> caps[] = {
			{"cap_1s", &difficulty.capPerSecond},
			{"cap_10s", &difficulty.capPer10Seconds},
			{"cap_60s_opening", &difficulty.capPerMinuteOpening},
			{"cap_60s", &difficulty.capPerMinute},
			{"cap_5m", &difficulty.capPer5Minutes},
		};
		for (const auto& [key, cap] : caps) {
			if (!asked.isMember(key)) {
				continue;
			}
			if (!asked[key].isInt()) {
				return Refuse(std::string("difficulty_default.") + key + " is no whole number");
			}
			if (asked[key].asInt() < 1 || asked[key].asInt() > *cap) {
				return Refuse(std::string("difficulty_default.") + key + " is not from 1 to " + std::to_string(*cap)
					+ ", the cap of " + std::string(difficulty.name));
			}
			*cap = asked[key].asInt();
		}
		return true;
	}

	/* As a float: a number it cannot hold is as useless as none. */
	static bool IsNumber(const Json::Value& value) { return value.isNumeric() && std::isfinite(value.asFloat()); }

	const Json::Value& document;
	Manifest& manifest;
	std::string& error;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_MANIFEST_H
