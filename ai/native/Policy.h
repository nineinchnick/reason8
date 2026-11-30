/* Reason8 neural policy: the network of ADR 0006, read from its file (format
 * reason8.neural-policy/1, docs/reference/policy-file.md) and evaluated in
 * plain C++, as reason8/policy/network.py computes it. GPL-2.0-or-later.
 *
 * A decision has two parts:
 *
 *   1. Encode: the inputs of one builder's decision, encoded as
 *      reason8.policy.samples stores a sample (PolicyInputs), give the torso
 *      and every unit's, feature's and metal spot's encoding and keys;
 *   2. for each order of the batch, one after the other: Order gives the
 *      answer's logits from the torso and the order before; Given, once the
 *      answer is chosen, the state the other heads read; then Stop, Facing,
 *      Targets, Spots, Anchors and Cells.
 *
 * The mask of the answers, the choice and what the game allows come after
 * (NextOrder.cpp). The file is read with BARb's jsoncpp for its header; its
 * numbers are 32-bit floats. One loaded file is shared by every AI of the
 * process. Nothing here needs the engine, so test_policy.cpp checks it against
 * the test vectors PyTorch wrote. */

#ifndef REASON8_POLICY_H
#define REASON8_POLICY_H

#include "json/json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reason8 {

inline const char* const POLICY_FORMAT = "reason8.neural-policy/1";

namespace policy {

/* The sizes of a sample (reason8.policy.samples). */
constexpr int MAX_UNITS = 128;
constexpr int MAX_FEATURES = 256;
constexpr int MAX_SPOTS = 160;
constexpr int SEQUENCE = 16;
constexpr int GRID = 24;
constexpr int CELL = 32;
constexpr int HALF_GRID = GRID * CELL / 2;
constexpr int CELLS = GRID * GRID;
constexpr int TARGETS = MAX_UNITS + MAX_FEATURES;
constexpr int ANCHOR_BUILDER = 0;
constexpr int ANCHOR_PREVIOUS = 1;
constexpr int ANCHOR_UNITS = 2;
constexpr int ANCHOR_SPOTS = ANCHOR_UNITS + MAX_UNITS;
constexpr int ANCHORS = ANCHOR_SPOTS + MAX_SPOTS;
/* Flags of a unit, its health when not known, sides, metal spot states. */
constexpr int UNIT_PRESENT = 1;
constexpr int UNIT_FINISHED = 2;
constexpr int UNIT_IN_SIGHT = 4;
constexpr int UNIT_MOVES = 8;
constexpr int HEALTH_UNKNOWN = 255;
constexpr int OWN = 0;
constexpr int ALLY = 1;
constexpr int ENEMY = 2;
constexpr int SPOT_FREE = 0;
constexpr int SPOT_OWN = 1;
constexpr int SPOT_ALLY = 2;
constexpr int SPOT_ENEMY = 3;
/* Map units an offset is divided by (reason8.policy.network.DISTANCE_SCALE). */
constexpr float DISTANCE_SCALE = 1000.f;
/* What a masked logit is set to (reason8.policy.network.NEGATIVE). */
constexpr float NEGATIVE = -1e9f;

/* A float as NumPy's float16 keeps it: rounded to the nearest half, ties to
 * even; overflow to infinity. */
inline float ToHalf(float value)
{
	if (std::isnan(value) || std::isinf(value)) {
		return value;
	}
	const float magnitude = std::fabs(value);
	if (magnitude >= 65520.f) {
		return std::copysign(std::numeric_limits<float>::infinity(), value);
	}
	int exponent = 0;
	std::frexp(magnitude, &exponent);  // magnitude = m * 2^exponent, m in [0.5, 1)
	// a half has 11 significant bits; below 2^-14 its step is fixed at 2^-24
	const int step = std::max(exponent - 11, -24);
	const float unit = std::ldexp(1.f, step);
	return std::copysign(std::nearbyint(magnitude / unit) * unit, value);
}

/* sign(x) * log(1 + |x|), as reason8.policy.samples.signed_log in 32 bits. */
inline float SignedLog(float value)
{
	if (value == 0.f) {
		return 0.f;
	}
	return std::copysign(std::log1p(std::fabs(value)), value);
}

/* A place relative to the builder as a sample keeps it: rounded and cut to 16 bits. */
inline std::int16_t Offset(double value)
{
	const double rounded = std::nearbyint(value);
	return static_cast<std::int16_t>(std::clamp<double>(rounded, -32000, 32000));
}

/* The offset of a cell's centre from its anchor (reason8.policy.samples.cell_centre). */
inline std::pair<float, float> CellCentre(int cell)
{
	const int column = cell / GRID;
	const int row = cell % GRID;
	return {(column + 0.5f) * CELL - HALF_GRID, (row + 0.5f) * CELL - HALF_GRID};
}

}  // namespace policy

/* The inputs of one decision, encoded as a sample of reason8.policy.samples:
 * every place an offset from the builder. Empty slots are as the samples leave
 * them. */
struct PolicyInputs {
	std::vector<float> numeric;      // the vector's numbers as stored: half of the signed log
	std::vector<int> categorical;    // the vector's categories as codes

	std::array<std::int16_t, policy::MAX_UNITS> unitsType{};
	std::array<std::int8_t, policy::MAX_UNITS> unitsSide{};
	std::array<std::int8_t, policy::MAX_UNITS> unitsTask{};
	std::array<std::int16_t, policy::MAX_UNITS> unitsDx{};
	std::array<std::int16_t, policy::MAX_UNITS> unitsDz{};
	std::array<std::uint8_t, policy::MAX_UNITS> unitsHealth{};
	std::array<std::uint8_t, policy::MAX_UNITS> unitsBuild{};
	std::array<std::uint8_t, policy::MAX_UNITS> unitsAge{};
	std::array<std::uint8_t, policy::MAX_UNITS> unitsFlags{};

	std::array<std::int16_t, policy::MAX_FEATURES> featuresDx{};
	std::array<std::int16_t, policy::MAX_FEATURES> featuresDz{};
	std::array<float, policy::MAX_FEATURES> featuresMetal{};   // as a half
	std::array<float, policy::MAX_FEATURES> featuresEnergy{};  // as a half
	std::array<std::int16_t, policy::MAX_FEATURES> featuresWreck{};
	std::array<std::uint8_t, policy::MAX_FEATURES> featuresPresent{};

	std::array<std::int16_t, policy::MAX_SPOTS> spotsDx{};
	std::array<std::int16_t, policy::MAX_SPOTS> spotsDz{};
	std::array<float, policy::MAX_SPOTS> spotsMetal{};  // as a half
	std::array<std::int8_t, policy::MAX_SPOTS> spotsState{};

	PolicyInputs()
	{
		unitsTask.fill(-1);
		unitsHealth.fill(policy::HEALTH_UNKNOWN);
		featuresWreck.fill(-1);
		spotsState.fill(-1);
	}

	/* The vector's numbers from their values as the decision table has them (NaN
	 * for a missing one): as reason8.policy.samples.vector_arrays stores them. */
	void SetNumbers(const std::vector<double>& values)
	{
		numeric.resize(values.size());
		for (std::size_t index = 0; index < values.size(); ++index) {
			const float value = std::isnan(values[index]) ? 0.f : static_cast<float>(values[index]);
			numeric[index] = policy::ToHalf(policy::SignedLog(value));
		}
	}
};

/* Where an order of the batch was: what the next order's heads read. */
struct PreviousOrder {
	int answer = -1;      // -1 for the first order of the batch
	std::int16_t dx = 0;  // its place or target, from the builder
	std::int16_t dz = 0;
	bool hasPlace = false;
};

class PolicyNetwork {
public:
	struct Tensor {
		std::vector<int> shape;
		const float* data = nullptr;
		int Rows() const { return shape.empty() ? 1 : shape[0]; }
		int Columns() const { return shape.size() < 2 ? 1 : shape[1]; }
	};

	/* What a decision keeps between its heads. */
	struct Encoded {
		std::vector<float> torso;
		int units = 0;
		std::vector<float> unitEncoded, featureEncoded, spotEncoded;  // slot * entity
		std::vector<float> unitKeys, featureKeys, spotKeys, specialKeys;  // slot * query
		std::array<bool, policy::MAX_UNITS> unitPresent{};
		std::array<bool, policy::MAX_FEATURES> featurePresent{};
		std::array<bool, policy::MAX_SPOTS> spotPresent{};
		std::array<bool, policy::MAX_UNITS> unitFriendly{};
		std::array<float, policy::TARGETS * 2> targetOffsets{};
	};

	/* The policy of the file at `path`; null with `error` set when it is not one. */
	static std::shared_ptr<const PolicyNetwork> Load(const std::string& path, std::string& error)
	{
		std::ifstream file(path, std::ios::binary);
		if (!file) {
			error = "cannot open " + path;
			return nullptr;
		}
		std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
		return FromBytes(bytes, error);
	}

	/* The policy of a file's bytes; null with `error` set when they are not one. */
	static std::shared_ptr<const PolicyNetwork> FromBytes(const std::vector<char>& bytes, std::string& error)
	{
		auto network = std::shared_ptr<PolicyNetwork>(new PolicyNetwork());
		if (!network->Read(bytes, error)) {
			return nullptr;
		}
		network->bytes = bytes.size();
		return network;
	}

	/* One loaded file per path for every AI of the process; `loaded` tells whether
	 * this call read it. */
	static std::shared_ptr<const PolicyNetwork> Shared(const std::string& path, std::string& error, bool& loaded)
	{
		static std::mutex mutex;
		static std::map<std::string, std::weak_ptr<const PolicyNetwork>> cache;
		std::lock_guard<std::mutex> lock(mutex);
		if (auto found = cache[path].lock()) {
			loaded = false;
			return found;
		}
		auto network = Load(path, error);
		if (network) {
			cache[path] = network;
		}
		loaded = network != nullptr;
		return network;
	}

	const std::string& Name() const { return name; }
	std::size_t Bytes() const { return bytes; }
	std::size_t Weights() const { return floats.size(); }
	const std::vector<std::string>& Answers() const { return answers; }
	const std::vector<std::string>& NumericNames() const { return numericNames; }
	const std::vector<std::pair<std::string, std::vector<std::string>>>& Categorical() const { return categorical; }
	const std::vector<std::string>& UnitTypes() const { return unitTypes; }
	const std::vector<std::string>& Extractors() const { return extractors; }
	const std::vector<std::string>& WorkTasks() const { return workTasks; }
	const std::map<std::string, double>& SkillQuantiles() const { return skillQuantiles; }
	/* The index of a unit type, the radar blip's for a type it does not know (as
	 * reason8.context.entities.GameEntities does); -1 for none. */
	int TypeIndex(const std::string& unit) const
	{
		if (unit.empty()) {
			return -1;
		}
		const auto found = typeIndex.find(unit);
		return found == typeIndex.end() ? radarBlip : found->second;
	}
	int RadarBlip() const { return radarBlip; }
	int AnswerIndex(const std::string& answer) const
	{
		const auto found = answerIndex.find(answer);
		return found == answerIndex.end() ? -1 : found->second;
	}
	/* The code of a category of the vector's input `column`: its index, or the
	 * number of categories for one not among them (as the samples encode it). */
	int CategoryCode(std::size_t column, const std::string& value) const
	{
		const auto& codes = categoryCodes[column];
		const auto found = codes.find(value);
		return found == codes.end() ? static_cast<int>(categorical[column].second.size()) : found->second;
	}

	/* The torso, and every entity's encoding and keys. */
	Encoded Encode(const PolicyInputs& inputs) const
	{
		Encoded encoded;
		std::vector<float> parts;
		parts.reserve(Get("torso.0.weight").Columns());
		std::vector<float> numeric(numericNames.size());
		const Tensor& mean = Get("numeric_mean");
		const Tensor& scale = Get("numeric_scale");
		for (std::size_t index = 0; index < numeric.size(); ++index) {
			const float value = index < inputs.numeric.size() ? inputs.numeric[index] : 0.f;
			numeric[index] = (value - mean.data[index]) / scale.data[index];
		}
		Append(parts, Linear("vector", numeric));
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			const Tensor& embedding = Get("categorical." + std::to_string(column) + ".weight");
			const int code = column < inputs.categorical.size() ? inputs.categorical[column] : 0;
			AppendRow(parts, embedding, std::clamp(code, 0, embedding.Rows() - 1));
		}

		const int entity = Get("entities.units.2.weight").Rows();
		encoded.unitEncoded.assign(policy::MAX_UNITS * entity, 0.f);
		encoded.featureEncoded.assign(policy::MAX_FEATURES * entity, 0.f);
		encoded.spotEncoded.assign(policy::MAX_SPOTS * entity, 0.f);
		const Tensor& unitType = Get("entities.unit_type.weight");
		const Tensor& side = Get("entities.side.weight");
		const Tensor& task = Get("entities.task.weight");
		const Tensor& spotState = Get("entities.spot_state.weight");
		std::vector<float> row;
		for (int slot = 0; slot < policy::MAX_UNITS; ++slot) {
			const int flags = inputs.unitsFlags[slot];
			encoded.unitPresent[slot] = (flags & policy::UNIT_PRESENT) != 0;
			encoded.unitFriendly[slot] = encoded.unitPresent[slot] && inputs.unitsSide[slot] <= policy::ALLY;
			encoded.targetOffsets[2 * slot] = inputs.unitsDx[slot];
			encoded.targetOffsets[2 * slot + 1] = inputs.unitsDz[slot];
			if (!encoded.unitPresent[slot]) {
				continue;  // absent: pooled and pointed at by nothing
			}
			row.clear();
			AppendRow(row, unitType, std::max<int>(inputs.unitsType[slot], 0));
			AppendRow(row, side, std::clamp<int>(inputs.unitsSide[slot], 0, 2));
			AppendRow(row, task, inputs.unitsTask[slot] + 1);
			AppendOffsets(row, inputs.unitsDx[slot], inputs.unitsDz[slot]);
			const int health = inputs.unitsHealth[slot];
			const bool known = health != policy::HEALTH_UNKNOWN;
			row.push_back(known ? health / 100.f : 0.f);
			row.push_back(known ? 1.f : 0.f);
			row.push_back(inputs.unitsBuild[slot] / 100.f);
			row.push_back(inputs.unitsAge[slot] / 75.f);
			row.push_back((flags & policy::UNIT_FINISHED) ? 1.f : 0.f);
			row.push_back((flags & policy::UNIT_IN_SIGHT) ? 1.f : 0.f);
			row.push_back((flags & policy::UNIT_MOVES) ? 1.f : 0.f);
			Mlp("entities.units", row, &encoded.unitEncoded[slot * entity]);
		}
		for (int slot = 0; slot < policy::MAX_FEATURES; ++slot) {
			encoded.featurePresent[slot] = inputs.featuresPresent[slot] > 0;
			encoded.targetOffsets[2 * (policy::MAX_UNITS + slot)] = inputs.featuresDx[slot];
			encoded.targetOffsets[2 * (policy::MAX_UNITS + slot) + 1] = inputs.featuresDz[slot];
			if (!encoded.featurePresent[slot]) {
				continue;
			}
			row.clear();
			const int wreck = inputs.featuresWreck[slot];
			AppendRow(row, unitType, wreck >= 0 ? wreck : unitType.Rows() - 1);
			AppendOffsets(row, inputs.featuresDx[slot], inputs.featuresDz[slot]);
			row.push_back(std::log1p(std::max(inputs.featuresMetal[slot], 0.f)) / 5.f);
			row.push_back(std::log1p(std::max(inputs.featuresEnergy[slot], 0.f)) / 5.f);
			row.push_back(wreck >= 0 ? 1.f : 0.f);
			Mlp("entities.features", row, &encoded.featureEncoded[slot * entity]);
		}
		for (int slot = 0; slot < policy::MAX_SPOTS; ++slot) {
			encoded.spotPresent[slot] = inputs.spotsState[slot] >= 0;
			if (!encoded.spotPresent[slot]) {
				continue;
			}
			row.clear();
			AppendRow(row, spotState, std::max<int>(inputs.spotsState[slot], 0));
			AppendOffsets(row, inputs.spotsDx[slot], inputs.spotsDz[slot]);
			row.push_back(inputs.spotsMetal[slot] * 0.5f);
			Mlp("entities.spots", row, &encoded.spotEncoded[slot * entity]);
		}
		Pool(parts, encoded.unitEncoded, encoded.unitPresent.data(), policy::MAX_UNITS, entity);
		Pool(parts, encoded.featureEncoded, encoded.featurePresent.data(), policy::MAX_FEATURES, entity);
		Pool(parts, encoded.spotEncoded, encoded.spotPresent.data(), policy::MAX_SPOTS, entity);
		encoded.torso = Relu(Linear("torso.2", Relu(Linear("torso.0", parts))));

		Keys("unit_key", encoded.unitEncoded, encoded.unitPresent.data(), policy::MAX_UNITS, entity, encoded.unitKeys);
		Keys("feature_key", encoded.featureEncoded, encoded.featurePresent.data(), policy::MAX_FEATURES, entity,
			encoded.featureKeys);
		Keys("spot_key", encoded.spotEncoded, encoded.spotPresent.data(), policy::MAX_SPOTS, entity, encoded.spotKeys);
		const Tensor& special = Get("special_anchors");
		const std::vector<float> specials(special.data, special.data + 2 * entity);
		const bool both[2] = {true, true};
		Keys("special_key", specials, both, 2, entity, encoded.specialKeys);
		return encoded;
	}

	/* The state of order `position` of the batch, given the order before it. */
	std::vector<float> Order(const Encoded& encoded, int position, const PreviousOrder& previous) const
	{
		std::vector<float> input;
		AppendRow(input, Get("answer.weight"), previous.answer < 0 ? static_cast<int>(answers.size()) : previous.answer);
		const float has = previous.hasPlace ? 1.f : 0.f;
		input.push_back(previous.dx / policy::DISTANCE_SCALE * has);
		input.push_back(previous.dz / policy::DISTANCE_SCALE * has);
		input.push_back(has);
		AppendRow(input, Get("position.weight"), std::min(position, policy::SEQUENCE - 1));
		std::vector<float> state = Linear("previous", input);
		for (std::size_t index = 0; index < state.size(); ++index) {
			state[index] = std::max(state[index] + encoded.torso[index], 0.f);
		}
		return Relu(Linear("order", state));
	}

	/* The answer's logits, before any mask. */
	std::vector<float> What(const std::vector<float>& state) const { return Linear("what", state); }

	/* The state the heads after the answer read, given the answer. */
	std::vector<float> Given(const std::vector<float>& state, int answer) const
	{
		std::vector<float> input = state;
		AppendRow(input, Get("answer.weight"), std::max(answer, 0));
		return Relu(Linear("given", input));
	}

	/* The logit of this being the last order of the batch. */
	float Stop(const std::vector<float>& given) const { return Linear("stop", given)[0]; }

	std::vector<float> Facing(const std::vector<float>& given) const { return Linear("facing", given); }

	/* The target's logits: the units' slots, then the features'; NEGATIVE where
	 * there is none. `previous` is the order before this one in the batch. */
	std::vector<float> Targets(const Encoded& encoded, const std::vector<float>& given, const PreviousOrder& previous) const
	{
		const std::vector<float> query = Linear("target_query", given);
		std::vector<float> logits(policy::TARGETS, policy::NEGATIVE);
		const int size = static_cast<int>(query.size());
		const float has = previous.hasPlace ? 1.f : 0.f;
		// the small network of the distance from the order before, looked up once
		const Tensor& nearWeight = Get("near_previous.0.weight");
		const Tensor& nearBias = Get("near_previous.0.bias");
		const Tensor& outWeight = Get("near_previous.2.weight");
		const Tensor& outBias = Get("near_previous.2.bias");
		std::vector<float> hidden(nearWeight.Rows());
		for (int slot = 0; slot < policy::TARGETS; ++slot) {
			const bool isUnit = slot < policy::MAX_UNITS;
			const bool present = isUnit ? encoded.unitPresent[slot] : encoded.featurePresent[slot - policy::MAX_UNITS];
			if (!present) {
				continue;
			}
			const float* key = isUnit ? &encoded.unitKeys[slot * size] : &encoded.featureKeys[(slot - policy::MAX_UNITS) * size];
			float logit = Dot(query.data(), key, size);
			if (previous.hasPlace) {
				const float dx = encoded.targetOffsets[2 * slot] - previous.dx;
				const float dz = encoded.targetOffsets[2 * slot + 1] - previous.dz;
				const float apart = std::sqrt(dx * dx + dz * dz);
				const float nearness[2] = {std::log1p(apart / 100.f), has};
				LinearInto(nearWeight, nearBias, nearness, hidden.data());
				for (float& value : hidden) {
					value = std::max(value, 0.f);
				}
				float out = 0.f;
				LinearInto(outWeight, outBias, hidden.data(), &out);  // its first row: Validate keeps one
				logit += out * has;
			}
			logits[slot] = logit;
		}
		return logits;
	}

	/* The metal spot's logits; NEGATIVE where there is none. */
	std::vector<float> Spots(const Encoded& encoded, const std::vector<float>& given) const
	{
		const std::vector<float> query = Linear("spot_query", given);
		const int size = static_cast<int>(query.size());
		std::vector<float> logits(policy::MAX_SPOTS, policy::NEGATIVE);
		for (int slot = 0; slot < policy::MAX_SPOTS; ++slot) {
			if (encoded.spotPresent[slot]) {
				logits[slot] = Dot(query.data(), &encoded.spotKeys[slot * size], size);
			}
		}
		return logits;
	}

	/* The anchor's logits: the builder, the previous order, the units, the spots;
	 * NEGATIVE where there is none and for enemy units. */
	std::vector<float> Anchors(const Encoded& encoded, const std::vector<float>& given, bool previousHasPlace) const
	{
		const std::vector<float> query = Linear("anchor_query", given);
		const int size = static_cast<int>(query.size());
		std::vector<float> logits(policy::ANCHORS, policy::NEGATIVE);
		logits[policy::ANCHOR_BUILDER] = Dot(query.data(), &encoded.specialKeys[0], size);
		if (previousHasPlace) {
			logits[policy::ANCHOR_PREVIOUS] = Dot(query.data(), &encoded.specialKeys[size], size);
		}
		for (int slot = 0; slot < policy::MAX_UNITS; ++slot) {
			if (encoded.unitFriendly[slot]) {
				logits[policy::ANCHOR_UNITS + slot] = Dot(query.data(), &encoded.unitKeys[slot * size], size);
			}
		}
		for (int slot = 0; slot < policy::MAX_SPOTS; ++slot) {
			if (encoded.spotPresent[slot]) {
				logits[policy::ANCHOR_SPOTS + slot] = Dot(query.data(), &encoded.spotKeys[slot * size], size);
			}
		}
		return logits;
	}

	/* The cells' logits around the anchor `anchor` (an index of Anchors). */
	std::vector<float> Cells(const Encoded& encoded, const std::vector<float>& given, int anchor) const
	{
		const int entity = Get("entities.units.2.weight").Rows();
		std::vector<float> input = given;
		const float* chosen = nullptr;
		const Tensor& special = Get("special_anchors");
		if (anchor < policy::ANCHOR_UNITS) {
			chosen = special.data + anchor * entity;
		} else if (anchor < policy::ANCHOR_SPOTS) {
			chosen = &encoded.unitEncoded[(anchor - policy::ANCHOR_UNITS) * entity];
		} else {
			chosen = &encoded.spotEncoded[(anchor - policy::ANCHOR_SPOTS) * entity];
		}
		input.insert(input.end(), chosen, chosen + entity);
		return Linear("cell.2", Relu(Linear("cell.0", input)));
	}

private:
	PolicyNetwork() = default;

	bool Read(const std::vector<char>& data, std::string& error)
	{
		const std::size_t magic = 8;
		if (data.size() < magic + 4 || std::memcmp(data.data(), "R8POLICY", magic) != 0) {
			error = "not a policy file (" + std::string(POLICY_FORMAT) + ")";
			return false;
		}
		std::uint32_t length = 0;
		for (int byte = 3; byte >= 0; --byte) {
			length = (length << 8) | static_cast<unsigned char>(data[magic + byte]);
		}
		const std::size_t start = magic + 4;
		if (data.size() < start + length) {
			error = "the policy file is cut short";
			return false;
		}
		Json::Value header;
		Json::CharReaderBuilder builder;
		std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
		std::string errors;
		if (!reader->parse(data.data() + start, data.data() + start + length, &header, &errors)) {
			error = "cannot read the policy file's header: " + errors;
			return false;
		}
		try {
			if (header["format"].asString() != POLICY_FORMAT) {
				error = "a policy file of format " + header["format"].asString() + ", not " + POLICY_FORMAT;
				return false;
			}
			if (header["shape"]["use_strategy"].asBool() || !header["shape"]["use_entities"].asBool()) {
				error = "the library evaluates a policy with entities and without the strategy only";
				return false;
			}
			const Json::Value& settings = header["settings"];
			if (settings["max_units"].asInt() != policy::MAX_UNITS || settings["max_features"].asInt() != policy::MAX_FEATURES
				|| settings["max_spots"].asInt() != policy::MAX_SPOTS || settings["grid"].asInt() != policy::GRID
				|| settings["cell"].asInt() != policy::CELL) {
				error = "the policy file's sizes are not the library's";
				return false;
			}
			name = header["name"].asString();
			const Json::Value& inputs = header["inputs"];
			for (const Json::Value& answer : inputs["answers"]) {
				answerIndex[answer.asString()] = static_cast<int>(answers.size());
				answers.push_back(answer.asString());
			}
			for (const Json::Value& number : inputs["numeric"]) {
				numericNames.push_back(number.asString());
			}
			for (const Json::Value& column : inputs["categorical"]) {
				std::vector<std::string> values;
				std::unordered_map<std::string, int> codes;
				for (const Json::Value& value : column[1]) {
					codes[value.asString()] = static_cast<int>(values.size());
					values.push_back(value.asString());
				}
				categorical.emplace_back(column[0].asString(), values);
				categoryCodes.push_back(codes);
			}
			for (const Json::Value& type : inputs["unit_types"]) {
				typeIndex[type.asString()] = static_cast<int>(unitTypes.size());
				unitTypes.push_back(type.asString());
			}
			const auto blip = typeIndex.find(inputs["radar_blip"].asString());
			radarBlip = blip == typeIndex.end() ? static_cast<int>(unitTypes.size()) : blip->second;
			for (const Json::Value& extractor : inputs["extractors"]) {
				extractors.push_back(extractor.asString());
			}
			for (const Json::Value& task : inputs["work_tasks"]) {
				workTasks.push_back(task.asString());
			}
			const Json::Value& quantiles = header["skill_quantiles"];
			for (const std::string& key : quantiles.getMemberNames()) {
				skillQuantiles[key] = quantiles[key].asDouble();
			}
			const std::size_t count = static_cast<std::size_t>(header["floats"].asUInt64());
			if (data.size() != start + length + 4 * count) {
				error = "the policy file has " + std::to_string(data.size() - start - length) + " bytes of numbers, not "
					+ std::to_string(4 * count);
				return false;
			}
			floats.resize(count);
			for (std::size_t index = 0; index < count; ++index) {
				const unsigned char* at = reinterpret_cast<const unsigned char*>(data.data() + start + length + 4 * index);
				const std::uint32_t bits = static_cast<std::uint32_t>(at[0]) | (static_cast<std::uint32_t>(at[1]) << 8)
					| (static_cast<std::uint32_t>(at[2]) << 16) | (static_cast<std::uint32_t>(at[3]) << 24);
				std::memcpy(&floats[index], &bits, 4);
			}
			for (const Json::Value& tensor : header["tensors"]) {
				Tensor found;
				std::size_t size = 1;
				for (const Json::Value& dimension : tensor["shape"]) {
					const std::int64_t length = dimension.asInt64();
					// no dimension of 0, none past what the file holds, and no product past it
					if (length < 1 || static_cast<std::uint64_t>(length) > floats.size()
						|| size > floats.size() / static_cast<std::size_t>(length) || found.shape.size() == 2) {
						error = "tensor " + tensor["name"].asString() + " has a shape the file cannot hold";
						return false;
					}
					found.shape.push_back(static_cast<int>(length));
					size *= static_cast<std::size_t>(length);
				}
				const std::size_t offset = static_cast<std::size_t>(tensor["offset"].asUInt64());
				if (found.shape.empty() || offset > floats.size() || size > floats.size() - offset) {
					error = "tensor " + tensor["name"].asString() + " is outside the file";
					return false;
				}
				found.data = floats.data() + offset;
				tensors[tensor["name"].asString()] = found;
			}
		} catch (const std::exception& exception) {
			error = std::string("malformed policy file: ") + exception.what();
			return false;
		}
		return Validate(error);
	}

	/* Whether every tensor the evaluation reads is there with the shape it
	 * reads it with: each layer's weight as wide as its input and its bias as
	 * long as its rows, each embedding with a row for every index it is looked
	 * up with. A file that is complete but malformed would otherwise read
	 * outside its numbers at decision time. */
	bool Validate(std::string& error) const
	{
		constexpr int any = -1;
		std::string problem;
		// a tensor of `rows` (at least `minRows`) by `columns`; `any` for either
		const auto need = [&](const std::string& tensorName, int rows, int columns, int minRows = 1) -> const Tensor* {
			if (!problem.empty()) {
				return nullptr;
			}
			const auto found = tensors.find(tensorName);
			if (found == tensors.end()) {
				problem = "the policy file has no tensor " + tensorName;
				return nullptr;
			}
			const Tensor& tensor = found->second;
			const bool matrix = tensor.shape.size() == 2;
			if ((columns != any && (!matrix || tensor.Columns() != columns)) || (rows != any && tensor.Rows() != rows)
				|| tensor.Rows() < minRows) {
				std::string shape;
				for (int dimension : tensor.shape) {
					shape += (shape.empty() ? "" : " x ") + std::to_string(dimension);
				}
				problem = "tensor " + tensorName + " is " + shape + ", not " + (rows == any ? "at least " + std::to_string(minRows) : std::to_string(rows))
					+ " x " + (columns == any ? "any" : std::to_string(columns));
				return nullptr;
			}
			return &tensor;
		};
		const auto vectorOf = [&](const std::string& tensorName, int length) {
			const Tensor* tensor = need(tensorName, length, any);
			if (tensor != nullptr && tensor->shape.size() != 1) {
				problem = "tensor " + tensorName + " is not a vector";
			}
		};
		// a layer y = W x + b with input `columns` wide; its rows, -1 when it is not right
		const auto layer = [&](const std::string& prefix, int columns, int rows = -1) {
			const Tensor* weight = need(prefix + ".weight", rows, columns);
			if (weight == nullptr) {
				return -1;
			}
			vectorOf(prefix + ".bias", weight->Rows());
			return problem.empty() ? weight->Rows() : -1;
		};
		const int answerCount = static_cast<int>(answers.size());
		const int numberCount = static_cast<int>(numericNames.size());
		if (answerCount == 0) {
			error = "the policy file has no answers";
			return false;
		}
		vectorOf("numeric_mean", numberCount);
		vectorOf("numeric_scale", numberCount);
		int torsoInput = layer("vector", numberCount);
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			const Tensor* embedding = need("categorical." + std::to_string(column) + ".weight", any, any);
			torsoInput += embedding == nullptr ? 0 : embedding->Columns();
		}
		const int types = std::max(static_cast<int>(unitTypes.size()), radarBlip + 1);
		const Tensor* unitType = need("entities.unit_type.weight", any, any, types);
		const Tensor* side = need("entities.side.weight", any, any, 3);
		const Tensor* task = need("entities.task.weight", any, any, static_cast<int>(workTasks.size()) + 1);
		const Tensor* spotState = need("entities.spot_state.weight", any, any, 4);
		if (!problem.empty()) {
			error = problem;
			return false;
		}
		const int offsets = 4;  // AppendOffsets
		const int unitHidden = layer("entities.units.0", unitType->Columns() + side->Columns() + task->Columns() + offsets + 7);
		const int entity = layer("entities.units.2", unitHidden);
		layer("entities.features.2", layer("entities.features.0", unitType->Columns() + offsets + 3), entity);
		layer("entities.spots.2", layer("entities.spots.0", spotState->Columns() + offsets + 1), entity);
		const int torso = layer("torso.2", layer("torso.0", torsoInput + 6 * entity));
		const Tensor* answer = need("answer.weight", any, any, answerCount + 1);
		const Tensor* position = need("position.weight", any, any, policy::SEQUENCE);
		if (!problem.empty()) {
			error = problem;
			return false;
		}
		layer("previous", answer->Columns() + 3 + position->Columns(), torso);
		const int order = layer("order", torso);
		layer("what", order, answerCount);
		const int given = layer("given", order + answer->Columns());
		layer("stop", given, 1);
		layer("facing", given, 4);
		const int query = layer("target_query", given);
		layer("unit_key", entity, query);
		layer("feature_key", entity, query);
		layer("spot_key", entity, layer("spot_query", given, query));
		layer("special_key", entity, layer("anchor_query", given, query));
		const Tensor* special = need("special_anchors", any, any);
		if (special != nullptr && static_cast<std::size_t>(special->Rows()) * special->Columns() < 2u * entity) {
			problem = "tensor special_anchors has fewer than two anchors";
		}
		layer("near_previous.2", layer("near_previous.0", 2), 1);
		layer("cell.2", layer("cell.0", given + entity), policy::CELLS);
		error = problem;
		return problem.empty();
	}

	const Tensor& Get(const std::string& tensorName) const { return tensors.at(tensorName); }

	static float Dot(const float* first, const float* second, int size)
	{
		float sum = 0.f;
		for (int index = 0; index < size; ++index) {
			sum += first[index] * second[index];
		}
		return sum;
	}

	/* y = W x + b of the layer `layer` (its .weight and .bias). */
	std::vector<float> Linear(const std::string& layer, const std::vector<float>& input) const
	{
		const Tensor& weight = Get(layer + ".weight");
		const Tensor& bias = Get(layer + ".bias");
		std::vector<float> output(weight.Rows());
		LinearInto(weight, bias, input.data(), output.data());
		return output;
	}

	static void LinearInto(const Tensor& weight, const Tensor& bias, const float* input, float* output)
	{
		const int columns = weight.Columns();
		for (int row = 0; row < weight.Rows(); ++row) {
			output[row] = bias.data[row] + Dot(weight.data + static_cast<std::size_t>(row) * columns, input, columns);
		}
	}

	static std::vector<float> Relu(std::vector<float> values)
	{
		for (float& value : values) {
			value = std::max(value, 0.f);
		}
		return values;
	}

	/* The two layers of a per-entity network, into `output`. */
	void Mlp(const std::string& prefix, const std::vector<float>& input, float* output) const
	{
		const Tensor& first = Get(prefix + ".0.weight");
		std::vector<float> hidden(first.Rows());
		LinearInto(first, Get(prefix + ".0.bias"), input.data(), hidden.data());
		for (float& value : hidden) {
			value = std::max(value, 0.f);
		}
		LinearInto(Get(prefix + ".2.weight"), Get(prefix + ".2.bias"), hidden.data(), output);
	}

	void Keys(const std::string& layer, const std::vector<float>& encodedRows, const bool* present, int slots, int entity,
		std::vector<float>& keys) const
	{
		const Tensor& weight = Get(layer + ".weight");
		const Tensor& bias = Get(layer + ".bias");
		keys.assign(static_cast<std::size_t>(slots) * weight.Rows(), 0.f);
		for (int slot = 0; slot < slots; ++slot) {
			if (present[slot]) {
				LinearInto(weight, bias, &encodedRows[slot * entity], &keys[slot * weight.Rows()]);
			}
		}
	}

	static void Append(std::vector<float>& to, const std::vector<float>& values)
	{
		to.insert(to.end(), values.begin(), values.end());
	}

	static void AppendRow(std::vector<float>& to, const Tensor& embedding, int row)
	{
		const int columns = embedding.Columns();
		const float* start = embedding.data + static_cast<std::size_t>(row) * columns;
		to.insert(to.end(), start, start + columns);
	}

	/* An offset as reason8.policy.network._offsets reads it. */
	static void AppendOffsets(std::vector<float>& to, std::int16_t dx, std::int16_t dz)
	{
		const float x = dx / policy::DISTANCE_SCALE;
		const float z = dz / policy::DISTANCE_SCALE;
		const float distance = std::sqrt(x * x + z * z);
		to.push_back(x);
		to.push_back(z);
		to.push_back(distance);
		to.push_back(std::log1p(distance * 10.f));
	}

	/* Mean and maximum over the entities present, zeros when none is. */
	static void Pool(std::vector<float>& to, const std::vector<float>& encodedRows, const bool* present, int slots, int entity)
	{
		std::vector<float> sum(entity, 0.f);
		std::vector<float> largest(entity, -std::numeric_limits<float>::infinity());
		int count = 0;
		for (int slot = 0; slot < slots; ++slot) {
			if (!present[slot]) {
				continue;
			}
			++count;
			for (int index = 0; index < entity; ++index) {
				const float value = encodedRows[slot * entity + index];
				sum[index] += value;
				largest[index] = std::max(largest[index], value);
			}
		}
		for (int index = 0; index < entity; ++index) {
			to.push_back(count > 0 ? sum[index] / count : 0.f);
		}
		for (int index = 0; index < entity; ++index) {
			to.push_back(count > 0 ? largest[index] : 0.f);
		}
	}

	std::string name;
	std::size_t bytes = 0;
	std::vector<float> floats;
	std::unordered_map<std::string, Tensor> tensors;
	std::vector<std::string> answers;
	std::unordered_map<std::string, int> answerIndex;
	std::vector<std::string> numericNames;
	std::vector<std::pair<std::string, std::vector<std::string>>> categorical;
	std::vector<std::unordered_map<std::string, int>> categoryCodes;
	std::vector<std::string> unitTypes;
	std::unordered_map<std::string, int> typeIndex;
	int radarBlip = 0;
	std::vector<std::string> extractors;
	std::vector<std::string> workTasks;
	std::map<std::string, double> skillQuantiles;
};

}  // namespace reason8

#endif  // REASON8_POLICY_H
