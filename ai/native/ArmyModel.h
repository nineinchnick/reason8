/* Reason8 army model: the network of ADR 0006, read from its file (format
 * reason8.army-model/2, docs/reference/army-model-file.md) and evaluated in
 * plain C++, as reason8/army/network.py computes it, with the building blocks
 * of the builders' policy (Network.h). GPL-2.0-or-later.
 *
 * A gesture of a moment is decided head after head:
 *
 *   1. Encode: the inputs of the moment, encoded as reason8.army.samples
 *      stores a sample (ArmyInputs), give the torso and every entity's
 *      encoding, the open threats among them;
 *   2. What: the answer's logits (send, pull back, move in place, another
 *      order, nothing);
 *   3. Given, once the answer is chosen: the state the other heads read;
 *      Threats: one logit per open threat; GivenThreat, once it is chosen,
 *      the state after it;
 *   4. Units: one logit per own army unit, keyed by their places against the
 *      chosen threat too, none an earlier gesture of the moment took;
 *   5. Where, once the units are chosen: the anchors' logits (the threat, the
 *      base, the units' middle, the middle of their current orders, then the
 *      hurt units, the enemies seen and the remembered enemies), their places
 *      and the state the cells and the command read; Cells around one anchor;
 *      Command (move or attack-move).
 *
 * Nothing here needs the engine, so test_army.cpp checks it against the test
 * vectors PyTorch wrote. One loaded file is shared by every AI of the
 * process. */

#ifndef REASON8_ARMY_MODEL_H
#define REASON8_ARMY_MODEL_H

#include "Network.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reason8 {

inline const char* const ARMY_MODEL_FORMAT = "reason8.army-model/2";

namespace army {

/* The sizes of a sample (reason8.army.samples). */
constexpr int MAX_ARMY = 64;
constexpr int MAX_ENEMIES = 32;
constexpr int MAX_HURT = 24;
constexpr int MAX_REMEMBERED = 24;
constexpr int MAX_ALLIES = 16;
constexpr int MAX_THREATS = 8;
constexpr int MAX_KEPT_GROUPS = 16;
/* A remembered enemy's age is kept in units of this many seconds. */
constexpr int REMEMBERED_AGE_UNIT = 4;
constexpr int HEALTH_UNKNOWN = 255;
/* Flags of an entity. */
constexpr int IN_SIGHT = 1;
constexpr int MOVES = 2;
constexpr int LOST = 4;
/* The kinds of threats (reason8.context.army_loader.THREAT_KINDS). */
constexpr int THREAT_KINDS = 6;
/* The moment's features (reason8.army.samples.MOMENT_FEATURES), and each open
 * threat's numbers besides its place, kinds and whether it was answered
 * (THREAT_NUMBERS). */
constexpr int MOMENT_FEATURES = 4;
constexpr int THREAT_NUMBERS = 9;
/* The gestures of a moment, at most (reason8.army.samples.MAX_GESTURES). */
constexpr int MAX_GESTURES = 3;
/* The commands of a unit's current order (ORDER_COMMANDS), then another. */
constexpr int ORDER_COMMANDS = 7;
constexpr int OTHER_ORDER = ORDER_COMMANDS;
/* The answers (reason8.army.samples.ANSWERS) and commands (COMMANDS). */
constexpr int SEND = 0;
constexpr int PULL_BACK = 1;
constexpr int IN_PLACE = 2;
constexpr int OTHER = 3;
constexpr int NONE = 4;
constexpr int ANSWERS = 5;
constexpr int MOVE = 0;
constexpr int ATTACK_MOVE = 1;
/* Where: an anchor, then a cell of a GRID x GRID grid of CELL map units around it. */
constexpr int GRID = 16;
constexpr int CELL = 64;
constexpr int HALF_GRID = GRID * CELL / 2;
constexpr int CELLS = GRID * GRID;
constexpr int ANCHOR_THREAT = 0;
constexpr int ANCHOR_BASE = 1;
constexpr int ANCHOR_UNITS = 2;
constexpr int ANCHOR_ORDERS = 3;
constexpr int SPECIAL_ANCHORS = 4;
/* The groups of entities, in the order the network pools them. */
enum Group { GROUP_ARMY, GROUP_ENEMIES, GROUP_HURT, GROUP_REMEMBERED, GROUP_ALLIES, GROUP_THREATS, GROUPS };
inline const char* const GROUP_NAMES[GROUPS] = {"army", "enemies", "hurt", "remembered", "allies", "threats"};
constexpr int LIMITS[GROUPS] = {MAX_ARMY, MAX_ENEMIES, MAX_HURT, MAX_REMEMBERED, MAX_ALLIES, MAX_THREATS};
/* The groups whose entities are anchors, in this order after the special ones. */
constexpr Group ANCHOR_GROUPS[3] = {GROUP_HURT, GROUP_ENEMIES, GROUP_REMEMBERED};

/* The offset of a cell's centre from its anchor (reason8.army.network.cell_offset). */
inline std::pair<float, float> CellOffset(int cell)
{
	const int column = cell / GRID;
	const int row = cell % GRID;
	return {(column + 0.5f) * CELL - HALF_GRID, (row + 0.5f) * CELL - HALF_GRID};
}

}  // namespace army

/* The inputs of one decision point, encoded as a sample of reason8.army.samples:
 * every place an offset from the threat's latest event. Empty slots are as the
 * padded samples leave them. */
struct ArmyInputs {
	// the moment's features: as stored, half of the signed log
	std::vector<float> threat = std::vector<float>(army::MOMENT_FEATURES, 0.f);
	int frame = 0;
	std::int16_t baseDx = 0;
	std::int16_t baseDz = 0;
	bool hasVector = false;
	float vectorAge = 0.f;           // seconds, as a half
	std::vector<float> numeric;      // the vector's numbers as stored: half of the signed log
	std::vector<int> categorical;    // the vector's categories as codes

	std::array<int, army::GROUPS> counts{};
	std::array<std::int16_t, army::MAX_ARMY> armyType{};
	std::array<std::int16_t, army::MAX_ARMY> armyDx{};
	std::array<std::int16_t, army::MAX_ARMY> armyDz{};
	std::array<std::uint8_t, army::MAX_ARMY> armyHealth{};
	std::array<std::int8_t, army::MAX_ARMY> armyOrder{};
	std::array<std::int16_t, army::MAX_ARMY> armyOrderDx{};
	std::array<std::int16_t, army::MAX_ARMY> armyOrderDz{};
	std::array<std::uint8_t, army::MAX_ARMY> armyOrderAge{};
	std::array<std::int8_t, army::MAX_ARMY> armyGroup{};
	std::array<std::uint8_t, army::MAX_ARMY> armyGiven{};  // by an earlier gesture of the moment

	std::array<std::int16_t, army::MAX_ENEMIES> enemiesType{};
	std::array<std::int16_t, army::MAX_ENEMIES> enemiesDx{};
	std::array<std::int16_t, army::MAX_ENEMIES> enemiesDz{};
	std::array<std::uint8_t, army::MAX_ENEMIES> enemiesHealth{};
	std::array<std::uint8_t, army::MAX_ENEMIES> enemiesFlags{};

	std::array<std::int8_t, army::MAX_HURT> hurtClass{};
	std::array<std::int16_t, army::MAX_HURT> hurtDx{};
	std::array<std::int16_t, army::MAX_HURT> hurtDz{};
	std::array<std::uint8_t, army::MAX_HURT> hurtAge{};
	std::array<std::uint8_t, army::MAX_HURT> hurtFlags{};

	std::array<std::int16_t, army::MAX_REMEMBERED> rememberedType{};
	std::array<std::int16_t, army::MAX_REMEMBERED> rememberedDx{};
	std::array<std::int16_t, army::MAX_REMEMBERED> rememberedDz{};
	std::array<std::uint8_t, army::MAX_REMEMBERED> rememberedAge{};
	std::array<std::uint8_t, army::MAX_REMEMBERED> rememberedFlags{};

	std::array<std::int16_t, army::MAX_ALLIES> alliesType{};
	std::array<std::int16_t, army::MAX_ALLIES> alliesDx{};
	std::array<std::int16_t, army::MAX_ALLIES> alliesDz{};
	std::array<std::uint8_t, army::MAX_ALLIES> alliesHealth{};

	std::array<std::int16_t, army::MAX_THREATS> threatsDx{};
	std::array<std::int16_t, army::MAX_THREATS> threatsDz{};
	std::array<std::uint8_t, army::MAX_THREATS> threatsKinds{};     // a bit per kind
	std::array<std::uint8_t, army::MAX_THREATS> threatsAnswered{};  // by an earlier gesture
	std::array<std::array<float, army::THREAT_NUMBERS>, army::MAX_THREATS> threatsNumbers{};  // as stored

	/* A moment's features (reason8.army.samples.MOMENT_FEATURES): the gestures
	 * before this one, the threats in the inputs, those open before joining, and
	 * the seconds since the team's last moment (at most 60). */
	void SetMoment(int gesturesBefore, int threats, int threatsOpen, float sinceLastMoment)
	{
		threat = {network::ToHalf(network::SignedLog(static_cast<float>(gesturesBefore))),
			network::ToHalf(network::SignedLog(static_cast<float>(threats))),
			network::ToHalf(network::SignedLog(static_cast<float>(threatsOpen))),
			network::ToHalf(network::SignedLog(sinceLastMoment))};
	}

	/* The vector's numbers from their values as the decision table has them (NaN
	 * for a missing one), as reason8.army.samples.vector_arrays stores them. */
	void SetNumbers(const std::vector<double>& values)
	{
		numeric.resize(values.size());
		for (std::size_t index = 0; index < values.size(); ++index) {
			const float value = std::isnan(values[index]) ? 0.f : static_cast<float>(values[index]);
			numeric[index] = network::ToHalf(network::SignedLog(value));
		}
	}
};

class ArmyNetwork : public NetworkFile {
public:
	/* What a decision keeps between its heads. */
	struct Encoded {
		std::vector<float> torso;
		int entity = 0;
		std::array<std::vector<float>, army::GROUPS> encoded;  // slot * entity, per group
	};

	/* What the heads after the units read. */
	struct Placed {
		std::vector<float> state;                // the cells' and command's input
		std::vector<float> anchorLogits;         // NEGATIVE where there is none
		std::vector<std::pair<float, float>> anchorPlaces;  // map units from the threat
		std::vector<const float*> anchorEncodings;
		std::vector<float> specialEncoded;       // the special anchors' encodings, kept alive
	};

	/* The army model of the file at `path`; null with `error` set when it is not one. */
	static std::shared_ptr<const ArmyNetwork> Load(const std::string& path, std::string& error)
	{
		std::vector<char> bytes;
		if (!ReadBytes(path, bytes, error)) {
			return nullptr;
		}
		return FromBytes(bytes, error);
	}

	/* The army model of a file's bytes; null with `error` set when they are not one. */
	static std::shared_ptr<const ArmyNetwork> FromBytes(const std::vector<char>& bytes, std::string& error)
	{
		auto network = std::shared_ptr<ArmyNetwork>(new ArmyNetwork());
		if (!network->Read(bytes, error)) {
			return nullptr;
		}
		return network;
	}

	/* One loaded file per path for every AI of the process; `loaded` tells whether
	 * this call read it. */
	static std::shared_ptr<const ArmyNetwork> Shared(const std::string& path, std::string& error, bool& loaded)
	{
		static std::mutex mutex;
		static std::map<std::string, std::weak_ptr<const ArmyNetwork>> cache;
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
	const std::vector<std::string>& NumericNames() const { return numericNames; }
	const std::vector<std::pair<std::string, std::vector<std::string>>>& Categorical() const { return categorical; }
	const std::vector<std::string>& UnitTypes() const { return unitTypes; }
	const std::vector<std::string>& Classes() const { return classes; }
	const std::map<std::string, double>& SkillQuantiles() const { return skillQuantiles; }
	bool UsesGroup(army::Group group) const { return uses[group]; }
	int RadarType() const { return radarType; }
	/* The index of a unit type; the radar blip's for a type it does not know, -1
	 * for none. */
	int TypeIndex(const std::string& unit) const
	{
		if (unit.empty()) {
			return -1;
		}
		const auto found = typeIndex.find(unit);
		return found == typeIndex.end() ? radarType : found->second;
	}
	/* The class of a unit type (an index of Classes), -1 for none. */
	int ClassOf(int type) const
	{
		return type >= 0 && type < static_cast<int>(typeClass.size()) ? typeClass[type] : -1;
	}
	int ClassIndex(const std::string& className) const
	{
		const auto found = std::find(classes.begin(), classes.end(), className);
		return found == classes.end() ? -1 : static_cast<int>(found - classes.begin());
	}
	/* The code of a category of the vector's input `column`: its index, or the
	 * number of categories for one not among them (as the samples encode it). */
	int CategoryCode(std::size_t column, const std::string& value) const
	{
		const auto& codes = categoryCodes[column];
		const auto found = codes.find(value);
		return found == codes.end() ? static_cast<int>(categorical[column].second.size()) : found->second;
	}
	/* The code of every category of a point without a team vector: the samples
	 * store int16's largest, which the embeddings clamp to their last row. */
	static int NoVectorCode() { return 32767; }

	/* The torso, and every entity's encoding. */
	Encoded Encode(const ArmyInputs& inputs) const
	{
		Encoded found;
		std::vector<float> parts;
		const float hasVector = inputs.hasVector ? 1.f : 0.f;
		std::vector<float> numeric(numericNames.size());
		const Tensor& mean = Get("numeric_mean");
		const Tensor& scale = Get("numeric_scale");
		for (std::size_t index = 0; index < numeric.size(); ++index) {
			const float value = index < inputs.numeric.size() ? inputs.numeric[index] : 0.f;
			numeric[index] = (value - mean.data[index]) / scale.data[index] * hasVector;
		}
		Append(parts, Linear("vector", numeric));
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			const Tensor& embedding = Get("categorical." + std::to_string(column) + ".weight");
			const int code = column < inputs.categorical.size() ? inputs.categorical[column] : 0;
			AppendRow(parts, embedding, std::clamp(code, 0, embedding.Rows() - 1));
		}
		const float baseX = inputs.baseDx / network::DISTANCE_SCALE;
		const float baseZ = inputs.baseDz / network::DISTANCE_SCALE;
		const float baseDistance = std::sqrt(baseX * baseX + baseZ * baseZ);
		std::vector<float> threat(inputs.threat.begin(), inputs.threat.end());
		threat.resize(army::MOMENT_FEATURES, 0.f);
		threat.push_back(static_cast<float>(inputs.frame) / (60.f * 30.f) / 10.f);
		threat.push_back(baseX);
		threat.push_back(baseZ);
		threat.push_back(baseDistance);
		threat.push_back(std::log1p(baseDistance * 10.f));
		threat.push_back(std::log1p(std::max(inputs.vectorAge, 0.f)));
		threat.push_back(hasVector);
		Append(parts, Relu(Linear("threat", threat)));

		found.entity = entity;
		std::vector<float> row;
		for (int group = 0; group < army::GROUPS; ++group) {
			found.encoded[group].assign(static_cast<std::size_t>(army::LIMITS[group]) * entity, 0.f);
			if (!uses[group]) {
				continue;
			}
			const std::string prefix = std::string("encoders.networks.") + army::GROUP_NAMES[group];
			for (int slot = 0; slot < inputs.counts[group]; ++slot) {
				row.clear();
				EntityRow(inputs, static_cast<army::Group>(group), slot, row);
				Mlp(prefix, row, &found.encoded[group][static_cast<std::size_t>(slot) * entity]);
			}
			std::array<bool, army::MAX_ARMY> present{};
			for (int slot = 0; slot < inputs.counts[group]; ++slot) {
				present[slot] = true;
			}
			Pool(parts, found.encoded[group], present.data(), army::LIMITS[group], entity);
		}
		found.torso = Relu(Linear("torso.2", Relu(Linear("torso.0", parts))));
		return found;
	}

	/* The answer's logits. */
	std::vector<float> What(const Encoded& encoded) const { return Linear("what", encoded.torso); }

	/* The state the heads after the answer read, given the answer. */
	std::vector<float> Given(const Encoded& encoded, int answer) const
	{
		std::vector<float> input = encoded.torso;
		AppendRow(input, Get("answer.weight"), std::clamp(answer, 0, army::ANSWERS - 1));
		return Relu(Linear("given", input));
	}

	/* Whether it answers all open threats of a moment together. */
	/* A model of moments: the logit of each open threat being the one answered;
	 * NEGATIVE where there is none. */
	std::vector<float> Threats(const Encoded& encoded, const std::vector<float>& given, const ArmyInputs& inputs) const
	{
		const std::vector<float> query = Linear("threat_query", given);
		const int size = static_cast<int>(query.size());
		const Tensor& weight = Get("threat_key.weight");
		const Tensor& bias = Get("threat_key.bias");
		std::vector<float> key(size);
		std::vector<float> logits(army::MAX_THREATS, network::NEGATIVE);
		for (int slot = 0; slot < inputs.counts[army::GROUP_THREATS]; ++slot) {
			LinearInto(weight, bias, &encoded.encoded[army::GROUP_THREATS][static_cast<std::size_t>(slot) * entity], key.data());
			logits[slot] = Dot(query.data(), key.data(), size);
		}
		return logits;
	}

	/* A model of moments: the state after the answer given the threat it answers. */
	std::vector<float> GivenThreat(const Encoded& encoded, const std::vector<float>& given, int threat) const
	{
		std::vector<float> input = given;
		const int slot = std::clamp(threat, 0, army::MAX_THREATS - 1);
		const float* chosen = &encoded.encoded[army::GROUP_THREATS][static_cast<std::size_t>(slot) * entity];
		input.insert(input.end(), chosen, chosen + entity);
		return Relu(Linear("given_threat", input));
	}

	/* The place of an open threat, in map units from the centre. */
	static std::pair<float, float> ThreatPlace(const ArmyInputs& inputs, int threat)
	{
		const int slot = std::clamp(threat, 0, army::MAX_THREATS - 1);
		return {static_cast<float>(inputs.threatsDx[slot]), static_cast<float>(inputs.threatsDz[slot])};
	}

	/* The logit of each own army unit going, keyed by the units' places against
	 * the threat at `threatPlace` as well; NEGATIVE where there is none and for
	 * those an earlier gesture of the moment took. */
	std::vector<float> Units(const Encoded& encoded, const std::vector<float>& given, const ArmyInputs& inputs,
		const std::pair<float, float>& threatPlace) const
	{
		const int count = inputs.counts[army::GROUP_ARMY];
		const std::vector<float>& army = encoded.encoded[army::GROUP_ARMY];
		// every unit's kept group's mean encoding (zeros for none)
		std::vector<float> sums(static_cast<std::size_t>(army::MAX_KEPT_GROUPS) * entity, 0.f);
		std::array<int, army::MAX_KEPT_GROUPS> members{};
		for (int slot = 0; slot < count; ++slot) {
			const int group = inputs.armyGroup[slot];
			if (group < 0 || group >= army::MAX_KEPT_GROUPS) {
				continue;
			}
			++members[group];
			for (int index = 0; index < entity; ++index) {
				sums[static_cast<std::size_t>(group) * entity + index] += army[static_cast<std::size_t>(slot) * entity + index];
			}
		}
		const std::vector<float> query = Linear("unit_query", given);
		const int size = static_cast<int>(query.size());
		const Tensor& keyWeight = Get("unit_key.weight");
		const Tensor& keyBias = Get("unit_key.bias");
		const Tensor& biasWeight = Get("unit_bias.weight");
		const Tensor& biasBias = Get("unit_bias.bias");
		std::vector<float> logits(army::MAX_ARMY, network::NEGATIVE);
		std::vector<float> keyed(2 * static_cast<std::size_t>(entity));
		std::vector<float> key(size);
		std::vector<float> relation;
		std::vector<float> relationKey(size);
		const Tensor& relationWeight = Get("relation_key.weight");
		const Tensor& relationBias = Get("relation_key.bias");
		const Tensor& relationBiasWeight = Get("relation_bias.weight");
		const Tensor& relationBiasBias = Get("relation_bias.bias");
		for (int slot = 0; slot < count; ++slot) {
			std::copy_n(&army[static_cast<std::size_t>(slot) * entity], entity, keyed.begin());
			const int group = inputs.armyGroup[slot];
			for (int index = 0; index < entity; ++index) {
				keyed[entity + index] = group >= 0 && group < army::MAX_KEPT_GROUPS
					? sums[static_cast<std::size_t>(group) * entity + index] / static_cast<float>(std::max(members[group], 1))
					: 0.f;
			}
			LinearInto(keyWeight, keyBias, keyed.data(), key.data());
			float bias = 0.f;
			LinearInto(biasWeight, biasBias, keyed.data(), &bias);
			if (inputs.armyGiven[slot] != 0) {
				continue;  // an earlier gesture of the moment took it
			}
			// its place against the threat (reason8.army.network.ArmyModel.units)
			const float x = (inputs.armyDx[slot] - threatPlace.first) / network::DISTANCE_SCALE;
			const float z = (inputs.armyDz[slot] - threatPlace.second) / network::DISTANCE_SCALE;
			const float baseX = inputs.baseDx / network::DISTANCE_SCALE - threatPlace.first / network::DISTANCE_SCALE;
			const float baseZ = inputs.baseDz / network::DISTANCE_SCALE - threatPlace.second / network::DISTANCE_SCALE;
			relation.clear();
			OffsetsAround(relation, x, z, baseX, baseZ);
			LinearInto(relationWeight, relationBias, relation.data(), relationKey.data());
			for (int index = 0; index < size; ++index) {
				key[index] += relationKey[index];
			}
			float relationLogit = 0.f;
			LinearInto(relationBiasWeight, relationBiasBias, relation.data(), &relationLogit);
			bias += relationLogit;
			logits[slot] = Dot(query.data(), key.data(), size) + bias;
		}
		return logits;
	}

	/* The anchors' logits and places and the state the cells and the command
	 * read, given the answer's state and the `chosen` units (one per army slot). */
	Placed Where(const Encoded& encoded, const std::vector<float>& given, const ArmyInputs& inputs,
		const std::array<bool, army::MAX_ARMY>& chosen, const std::pair<float, float>& threatPlace) const
	{
		Placed placed;
		const int count = inputs.counts[army::GROUP_ARMY];
		const std::vector<float>& army = encoded.encoded[army::GROUP_ARMY];
		std::vector<float> pooled(entity, 0.f);
		float total = 0.f;
		float middleX = 0.f, middleZ = 0.f, ordered = 0.f, ordersX = 0.f, ordersZ = 0.f;
		for (int slot = 0; slot < count; ++slot) {
			if (!chosen[slot]) {
				continue;
			}
			total += 1.f;
			for (int index = 0; index < entity; ++index) {
				pooled[index] += army[static_cast<std::size_t>(slot) * entity + index];
			}
			middleX += inputs.armyDx[slot];
			middleZ += inputs.armyDz[slot];
			if (OrderHasPlace(inputs, slot)) {
				ordered += 1.f;
				ordersX += inputs.armyOrderDx[slot];
				ordersZ += inputs.armyOrderDz[slot];
			}
		}
		for (float& value : pooled) {
			value /= std::max(total, 1.f);
		}
		std::vector<float> input = given;
		Append(input, pooled);
		placed.state = Relu(Linear("placed", input));

		// the threat answered, the base, the chosen units' middle, their orders' middle
		const std::pair<float, float> special[army::SPECIAL_ANCHORS] = {threatPlace,
			{static_cast<float>(inputs.baseDx), static_cast<float>(inputs.baseDz)},
			{middleX / std::max(total, 1.f), middleZ / std::max(total, 1.f)},
			{ordersX / std::max(ordered, 1.f), ordersZ / std::max(ordered, 1.f)}};
		const bool specialValid[army::SPECIAL_ANCHORS] = {true, true, total > 0.f, ordered > 0.f};
		const Tensor& specialBase = Get("special");
		placed.specialEncoded.assign(static_cast<std::size_t>(army::SPECIAL_ANCHORS) * entity, 0.f);
		for (int anchor = 0; anchor < army::SPECIAL_ANCHORS; ++anchor) {
			std::vector<float> offsets;
			Offsets(offsets, special[anchor].first, special[anchor].second, inputs);
			const std::vector<float> encodedPlace = Linear("special_place", offsets);
			for (int index = 0; index < entity; ++index) {
				placed.specialEncoded[static_cast<std::size_t>(anchor) * entity + index]
					= specialBase.data[static_cast<std::size_t>(anchor) * entity + index] + encodedPlace[index];
			}
		}
		const std::vector<float> query = Linear("anchor_query", placed.state);
		const int size = static_cast<int>(query.size());
		std::vector<float> key(size);
		const Tensor& specialWeight = Get("anchor_keys.special.weight");
		const Tensor& specialBias = Get("anchor_keys.special.bias");
		for (int anchor = 0; anchor < army::SPECIAL_ANCHORS; ++anchor) {
			const float* anchorEncoded = &placed.specialEncoded[static_cast<std::size_t>(anchor) * entity];
			LinearInto(specialWeight, specialBias, anchorEncoded, key.data());
			placed.anchorLogits.push_back(specialValid[anchor] ? Dot(query.data(), key.data(), size) : network::NEGATIVE);
			placed.anchorPlaces.push_back(special[anchor]);
			placed.anchorEncodings.push_back(anchorEncoded);
		}
		for (const army::Group group : army::ANCHOR_GROUPS) {
			if (!uses[group]) {
				continue;
			}
			const std::string prefix = std::string("anchor_keys.") + army::GROUP_NAMES[group];
			const Tensor& weight = Get(prefix + ".weight");
			const Tensor& bias = Get(prefix + ".bias");
			for (int slot = 0; slot < army::LIMITS[group]; ++slot) {
				const float* anchorEncoded = &encoded.encoded[group][static_cast<std::size_t>(slot) * entity];
				const bool present = slot < inputs.counts[group];
				float logit = network::NEGATIVE;
				if (present) {
					LinearInto(weight, bias, anchorEncoded, key.data());
					logit = Dot(query.data(), key.data(), size);
				}
				placed.anchorLogits.push_back(logit);
				placed.anchorPlaces.push_back(Place(inputs, group, slot));
				placed.anchorEncodings.push_back(anchorEncoded);
			}
		}
		return placed;
	}

	/* The cells' logits around anchor `anchor` (an index of Placed's anchors). */
	std::vector<float> Cells(const Placed& placed, int anchor) const
	{
		std::vector<float> input = placed.state;
		const float* chosen = placed.anchorEncodings[std::clamp<std::size_t>(anchor, 0, placed.anchorEncodings.size() - 1)];
		input.insert(input.end(), chosen, chosen + entity);
		return Linear("cell.2", Relu(Linear("cell.0", input)));
	}

	/* The command's logits: move, attack-move. */
	std::vector<float> Command(const Placed& placed) const { return Linear("command", placed.state); }

	/* Whether a unit's current order points at a place: the samples keep an
	 * order without one at the threat's own place, an offset of exactly zero
	 * (reason8.army.network.order_has_place). */
	static bool OrderHasPlace(const ArmyInputs& inputs, int slot)
	{
		return inputs.armyOrder[slot] >= 0 && (inputs.armyOrderDx[slot] != 0 || inputs.armyOrderDz[slot] != 0);
	}

private:
	ArmyNetwork() = default;

	/* A place relative to the threat and to the base (reason8.army.network.offsets). */
	static void Offsets(std::vector<float>& to, float dx, float dz, const ArmyInputs& inputs)
	{
		OffsetsAround(to, dx / network::DISTANCE_SCALE, dz / network::DISTANCE_SCALE, inputs.baseDx / network::DISTANCE_SCALE,
			inputs.baseDz / network::DISTANCE_SCALE);
	}

	/* Scaled offsets (x, z) from the centre, and from the base at (baseX, baseZ). */
	static void OffsetsAround(std::vector<float>& to, float x, float z, float baseX, float baseZ)
	{
		for (const auto& [ox, oz] : {std::pair<float, float>{x, z}, std::pair<float, float>{x - baseX, z - baseZ}}) {
			const float distance = std::sqrt(ox * ox + oz * oz + 1e-12f);
			to.push_back(ox);
			to.push_back(oz);
			to.push_back(distance);
			to.push_back(std::log1p(distance * 10.f));
		}
	}

	/* The numbers of each open threat of a moment, in the order the library
	 * writes them (reason8.army.network.THREAT_NUMBERS). */
	static constexpr const char* MOMENT_FEATURE_NAMES[army::MOMENT_FEATURES] = {"gestures_before", "threats",
		"threats_open", "since_last_moment_s"};
	static constexpr const char* THREAT_NUMBER_NAMES[army::THREAT_NUMBERS] = {"members", "since_threat_s",
		"events_known", "since_last_event_s", "enemy_metal", "enemy_units", "enemy_radar", "own_army_units",
		"own_army_metal"};

	static bool SameNames(const Json::Value& names, const char* const* expected, int count)
	{
		if (!names.isArray() || static_cast<int>(names.size()) != count) {
			return false;
		}
		for (int index = 0; index < count; ++index) {
			if (names[index].asString() != expected[index]) {
				return false;
			}
		}
		return true;
	}

	static std::pair<float, float> Place(const ArmyInputs& inputs, army::Group group, int slot)
	{
		switch (group) {
			case army::GROUP_ARMY: return {inputs.armyDx[slot], inputs.armyDz[slot]};
			case army::GROUP_ENEMIES: return {inputs.enemiesDx[slot], inputs.enemiesDz[slot]};
			case army::GROUP_HURT: return {inputs.hurtDx[slot], inputs.hurtDz[slot]};
			case army::GROUP_REMEMBERED: return {inputs.rememberedDx[slot], inputs.rememberedDz[slot]};
			case army::GROUP_ALLIES: return {inputs.alliesDx[slot], inputs.alliesDz[slot]};
			case army::GROUP_THREATS: return {inputs.threatsDx[slot], inputs.threatsDz[slot]};
			case army::GROUPS: break;
		}
		throw std::invalid_argument("Cannot place army entity in group " + std::to_string(group));
	}

	/* A unit type's embedding, its class's and its place (Encoders.typed). */
	void Typed(std::vector<float>& row, int type, float dx, float dz, const ArmyInputs& inputs) const
	{
		const Tensor& types = Get("encoders.unit_type.weight");
		const int unknown = types.Rows() - 1;
		const int index = type >= 0 && type < unknown ? type : unknown;
		AppendRow(row, types, index);
		AppendClass(row, typeClassOfRow[index]);
		Offsets(row, dx, dz, inputs);
	}

	void AppendClass(std::vector<float>& row, int unitClass) const
	{
		const Tensor& classEmbedding = Get("encoders.unit_class.weight");
		AppendRow(row, classEmbedding, unitClass >= 0 && unitClass < classEmbedding.Rows() - 1 ? unitClass : classEmbedding.Rows() - 1);
	}

	static void AppendHealth(std::vector<float>& row, int health)
	{
		const bool known = health != army::HEALTH_UNKNOWN;
		row.push_back(known ? health / 100.f : 0.f);
		row.push_back(known ? 1.f : 0.f);
	}

	static float Flag(int flags, int bit) { return (flags & bit) != 0 ? 1.f : 0.f; }

	/* The input of one entity's network (Encoders.forward). */
	void EntityRow(const ArmyInputs& inputs, army::Group group, int slot, std::vector<float>& row) const
	{
		switch (group) {
			case army::GROUP_ARMY: {
				Typed(row, inputs.armyType[slot], inputs.armyDx[slot], inputs.armyDz[slot], inputs);
				AppendHealth(row, inputs.armyHealth[slot]);
				const int order = inputs.armyOrder[slot] + 1;  // -1, none, is 0
				const Tensor& orders = Get("encoders.order.weight");
				AppendRow(row, orders, std::clamp(order, 0, orders.Rows() - 1));
				const bool hasOrder = order > 0 && order <= army::ORDER_COMMANDS + 1;
				const bool hasPlace = OrderHasPlace(inputs, slot);
				std::vector<float> orderPlace;
				Offsets(orderPlace, inputs.armyOrderDx[slot], inputs.armyOrderDz[slot], inputs);
				for (float value : orderPlace) {
					row.push_back(hasPlace ? value : 0.f);
				}
				row.push_back(hasOrder ? 1.f : 0.f);
				row.push_back(hasPlace ? 1.f : 0.f);
				row.push_back(inputs.armyOrderAge[slot] / 60.f);
				row.push_back(inputs.armyGroup[slot] >= 0 ? 1.f : 0.f);
				row.push_back(inputs.armyGiven[slot] != 0 ? 1.f : 0.f);
				return;
			}
			case army::GROUP_THREATS:
				for (int bit = 0; bit < army::THREAT_KINDS; ++bit) {
					row.push_back(((inputs.threatsKinds[slot] >> bit) & 1) != 0 ? 1.f : 0.f);
				}
				for (float value : inputs.threatsNumbers[slot]) {
					row.push_back(value);
				}
				Offsets(row, inputs.threatsDx[slot], inputs.threatsDz[slot], inputs);
				row.push_back(inputs.threatsAnswered[slot] != 0 ? 1.f : 0.f);
				return;
			case army::GROUP_ENEMIES:
				Typed(row, inputs.enemiesType[slot], inputs.enemiesDx[slot], inputs.enemiesDz[slot], inputs);
				AppendHealth(row, inputs.enemiesHealth[slot]);
				row.push_back(Flag(inputs.enemiesFlags[slot], army::IN_SIGHT));
				row.push_back(Flag(inputs.enemiesFlags[slot], army::MOVES));
				return;
			case army::GROUP_HURT:
				AppendClass(row, inputs.hurtClass[slot]);
				Offsets(row, inputs.hurtDx[slot], inputs.hurtDz[slot], inputs);
				row.push_back(inputs.hurtAge[slot] / 30.f);
				row.push_back(Flag(inputs.hurtFlags[slot], army::LOST));
				row.push_back(Flag(inputs.hurtFlags[slot], army::MOVES));
				return;
			case army::GROUP_REMEMBERED:
				Typed(row, inputs.rememberedType[slot], inputs.rememberedDx[slot], inputs.rememberedDz[slot], inputs);
				row.push_back(inputs.rememberedAge[slot] / 30.f);
				row.push_back(Flag(inputs.rememberedFlags[slot], army::MOVES));
				return;
			case army::GROUP_ALLIES:
				Typed(row, inputs.alliesType[slot], inputs.alliesDx[slot], inputs.alliesDz[slot], inputs);
				AppendHealth(row, inputs.alliesHealth[slot]);
				return;
			case army::GROUPS:
				break;
		}
		throw std::invalid_argument("Cannot encode army entity in group " + std::to_string(group));
	}

	bool Read(const std::vector<char>& data, std::string& error)
	{
		Json::Value header;
		if (!ReadFile(data, "R8ARMYMD", {ARMY_MODEL_FORMAT}, "army model", header, error)) {
			return false;
		}
		try {
			const Json::Value& settings = header["settings"];
			const Json::Value& limits = settings["limits"];
			for (int group = 0; group < army::GROUPS; ++group) {
				if (limits[army::GROUP_NAMES[group]].asInt() != army::LIMITS[group]) {
					error = "the army model file's sizes are not the library's";
					return false;
				}
			}
			if (settings["grid"].asInt() != army::GRID || settings["cell"].asInt() != army::CELL
				|| settings["max_kept_groups"].asInt() != army::MAX_KEPT_GROUPS
				|| settings["special_anchors"].asInt() != army::SPECIAL_ANCHORS
				|| settings["remembered_age_unit"].asInt() != army::REMEMBERED_AGE_UNIT) {
				error = "the army model file's sizes are not the library's";
				return false;
			}
			name = header["name"].asString();
			const Json::Value& shape = header["shape"];
			uses[army::GROUP_ARMY] = true;
			uses[army::GROUP_ALLIES] = true;
			uses[army::GROUP_ENEMIES] = shape["use_enemies"].asBool();
			uses[army::GROUP_REMEMBERED] = shape["use_remembered"].asBool();
			uses[army::GROUP_HURT] = shape["use_hurt"].asBool();
			uses[army::GROUP_THREATS] = true;
			const Json::Value& inputs = header["inputs"];
			const char* const answerNames[army::ANSWERS] = {"send", "pull_back", "in_place", "other", "none"};
			if (inputs["answers"].size() != army::ANSWERS || inputs["commands"].size() != 2
				|| !SameNames(inputs["threat_features"], MOMENT_FEATURE_NAMES, army::MOMENT_FEATURES)
				|| !SameNames(inputs["threat_numbers"], THREAT_NUMBER_NAMES, army::THREAT_NUMBERS)
				|| inputs["order_commands"].size() != army::ORDER_COMMANDS) {
				error = "the army model file's answers, commands or threat features are not the library's";
				return false;
			}
			for (int answer = 0; answer < army::ANSWERS; ++answer) {
				if (inputs["answers"][answer].asString() != answerNames[answer]) {
					error = "the army model file's answers are not the library's";
					return false;
				}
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
			for (const Json::Value& unitClass : inputs["type_class"]) {
				typeClass.push_back(unitClass.asInt());
			}
			for (const Json::Value& className : inputs["classes"]) {
				classes.push_back(className.asString());
			}
			radarType = inputs["radar_type"].asInt();
			if (typeClass.size() != unitTypes.size()) {
				error = "the army model file has a class for " + std::to_string(typeClass.size()) + " of its "
					+ std::to_string(unitTypes.size()) + " unit types";
				return false;
			}
			const Json::Value& quantiles = header["skill_quantiles"];
			for (const std::string& key : quantiles.getMemberNames()) {
				skillQuantiles[key] = quantiles[key].asDouble();
			}
		} catch (const std::exception& exception) {
			error = std::string("malformed army model file: ") + exception.what();
			return false;
		}
		return Validate(error);
	}

	/* Whether every tensor the evaluation reads is there with the shape it reads
	 * it with (NetworkFile::ShapeCheck). */
	bool Validate(std::string& error)
	{
		constexpr int any = ShapeCheck::ANY;
		ShapeCheck check(*this, "army model");
		const int numberCount = static_cast<int>(numericNames.size());
		check.VectorOf("numeric_mean", numberCount);
		check.VectorOf("numeric_scale", numberCount);
		int torsoInput = check.Layer("vector", numberCount);
		for (std::size_t column = 0; column < categorical.size(); ++column) {
			// a row for every category, one for those not among them and one for no vector
			const Tensor* embedding = check.Need("categorical." + std::to_string(column) + ".weight", any, any,
				static_cast<int>(categorical[column].second.size()) + 2);
			torsoInput += embedding == nullptr ? 0 : embedding->Columns();
		}
		const int threatHidden = check.Layer("threat", army::MOMENT_FEATURES + 1 + 4 + 2);
		torsoInput += threatHidden;
		// a row for every unit type and one for an unknown type; a class for each
		const int types = static_cast<int>(unitTypes.size()) + 1;
		const Tensor* unitType = check.Need("encoders.unit_type.weight", types, any);
		const Tensor* typeClassTensor = check.VectorOf("encoders.type_class", types);
		const Tensor* unitClass = check.Need("encoders.unit_class.weight", static_cast<int>(classes.size()) + 1, any);
		const Tensor* order = check.Need("encoders.order.weight", army::ORDER_COMMANDS + 2, any);
		const Tensor* special = check.Need("special", army::SPECIAL_ANCHORS, any);
		if (!check.Ok()) {
			error = check.Problem();
			return false;
		}
		if (radarType < 0 || radarType > static_cast<int>(unitTypes.size())) {
			error = "the army model file's radar type is not one of its unit types";
			return false;
		}
		typeClassOfRow.clear();
		for (int row = 0; row < types; ++row) {
			const float value = typeClassTensor->data[row];
			typeClassOfRow.push_back(std::isfinite(value) ? static_cast<int>(value) : -1);
		}
		const int typed = unitType->Columns() + unitClass->Columns() + 8;
		const int inputs[army::GROUPS] = {typed + 2 + order->Columns() + 8 + 3 + 1 + 1, typed + 2 + 2,
			unitClass->Columns() + 8 + 1 + 2, typed + 1 + 1, typed + 2, army::THREAT_KINDS + army::THREAT_NUMBERS + 8 + 1};
		entity = special->Columns();
		int groupsUsed = 0;
		for (int group = 0; group < army::GROUPS; ++group) {
			const std::string prefix = std::string("encoders.networks.") + army::GROUP_NAMES[group];
			if (uses[group] != Has(prefix + ".0.weight")) {
				error = std::string("the army model file's shape and its networks disagree on ") + army::GROUP_NAMES[group];
				return false;
			}
			if (!uses[group]) {
				continue;
			}
			++groupsUsed;
			check.Layer(prefix + ".2", check.Layer(prefix + ".0", inputs[group]), entity);
		}
		const int torso = check.Layer("torso.2", check.Layer("torso.0", torsoInput + 2 * entity * groupsUsed));
		check.Layer("what", torso, army::ANSWERS);
		const Tensor* answer = check.Need("answer.weight", army::ANSWERS, any);
		if (!check.Ok()) {
			error = check.Problem();
			return false;
		}
		const int given = check.Layer("given", torso + answer->Columns(), torso);
		const int query = check.Layer("unit_query", given);
		// the relation's key is added to the units' keys: as wide as their query
		check.Layer("threat_query", given, query);
		check.Layer("threat_key", entity, query);
		check.Layer("given_threat", given + entity, torso);
		check.Layer("relation_key", 8, query);
		check.Layer("relation_bias", 8, 1);
		check.Layer("unit_key", 2 * entity, query);
		check.Layer("unit_bias", 2 * entity, 1);
		const int placed = check.Layer("placed", given + entity, torso);
		check.Layer("command", placed, 2);
		check.Layer("special_place", 8, entity);
		check.Layer("anchor_query", placed, query);
		check.Layer("anchor_keys.special", entity, query);
		for (const army::Group group : army::ANCHOR_GROUPS) {
			if (uses[group]) {
				check.Layer(std::string("anchor_keys.") + army::GROUP_NAMES[group], entity, query);
			}
		}
		check.Layer("cell.2", check.Layer("cell.0", placed + entity), army::CELLS);
		error = check.Problem();
		return check.Ok();
	}

	std::string name;
	int entity = 0;
	std::array<bool, army::GROUPS> uses{};
	std::vector<std::string> numericNames;
	std::vector<std::pair<std::string, std::vector<std::string>>> categorical;
	std::vector<std::unordered_map<std::string, int>> categoryCodes;
	std::vector<std::string> unitTypes;
	std::unordered_map<std::string, int> typeIndex;
	std::vector<int> typeClass;       // of every unit type, from the header
	std::vector<int> typeClassOfRow;  // of every row of the type embedding, from the tensor
	std::vector<std::string> classes;
	int radarType = 0;
	std::map<std::string, double> skillQuantiles;
};

}  // namespace reason8

#endif  // REASON8_ARMY_MODEL_H
