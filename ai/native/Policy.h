/* Reason8 neural policy: the network of ADR 0006, read from its ONNX Runtime
 * bundle (format reason8.neural-policy-onnx/3, /2 or /1, docs/reference/policy-file.md)
 * and evaluated via ONNX Runtime's C API (OnnxPolicy.h). GPL-2.0-or-later.
 *
 * A decision has two parts:
 *
 *   1. Encode: the inputs of one builder's decision, encoded as
 *      reason8.policy.samples stores a sample (PolicyInputs), run through the
 *      `encode` subgraph to produce the torso and every entity's encoding,
 *      keys and validity masks, and for a policy that decides "leave it" apart
 *      from the order the logit that the player leaves the builder as it is;
 *   2. for each order of the batch, one after the other: EvaluateOrder runs
 *      the `order` subgraph to produce the state and answer logits; once the
 *      answer is chosen, EvaluateHeads runs the `heads` subgraph for stop,
 *      facing, targets, spots and anchors, and with area heads whether a job
 *      is given on an area and its radius; Cells runs the `cell` subgraph for
 *      build placement around a chosen anchor.
 *
 * The mask of the answers, the choice and what the game allows come after
 * (NextOrder.cpp). One loaded file is shared by every AI of the process.
 * Nothing here needs the engine, so test_policy.cpp checks it against the test
 * vectors PyTorch wrote. */

#ifndef REASON8_POLICY_H
#define REASON8_POLICY_H

#include "Network.h"
#include "OnnxPolicy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reason8 {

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
constexpr int ENTITIES = MAX_UNITS + MAX_FEATURES + MAX_SPOTS;
constexpr int ANCHOR_BUILDER = 0;
constexpr int ANCHOR_PREVIOUS = 1;
constexpr int ANCHOR_UNITS = 2;
constexpr int ANCHOR_SPOTS = ANCHOR_UNITS + MAX_UNITS;
constexpr int ANCHORS = ANCHOR_SPOTS + MAX_SPOTS;

/* When the samples look at an idle builder and ask whether the player leaves
 * it idle, in frames from the moment it went idle: at each of `firstFrames`,
 * then every `everyFrames` after the last of them (the policy file's
 * settings.looks, or the one first look of settings.stay_idle of format 2). */
struct LookGrid {
	std::vector<int> firstFrames;  // rising, at least one
	int everyFrames = 0;

	/* Whether a look is due by `now` for a builder idle since `idleFrame`: the
	 * samples ask nothing of a builder before its first look. */
	bool Asks(int idleFrame, int now) const { return now >= idleFrame + firstFrames.front(); }

	/* The frames from `now` to the first look at a builder idle since
	 * `idleFrame`, 0 once it is due. */
	int FirstLookWait(int idleFrame, int now) const
	{
		return std::max(0, idleFrame + firstFrames.front() - now);
	}

	/* The frame of look `index` (0 for the first) at a builder idle since `idleFrame`. */
	int LookFrame(int idleFrame, int index) const
	{
		const int last = static_cast<int>(firstFrames.size()) - 1;
		if (index <= last) {
			return idleFrame + firstFrames[index];
		}
		return idleFrame + firstFrames.back() + (index - last) * everyFrames;
	}

	/* The index of the last look at or before `now` at a builder idle since
	 * `idleFrame`; -1 before the first. */
	int LookIndex(int idleFrame, int now) const
	{
		const int idle = now - idleFrame;
		const auto after = std::ranges::upper_bound(firstFrames, idle);
		const int index = static_cast<int>(after - firstFrames.begin()) - 1;
		if (after != firstFrames.end()) {
			return index;
		}
		return index + (idle - firstFrames.back()) / everyFrames;
	}

	/* The first of these looks after `now`, for a builder idle since `idleFrame`. */
	int NextLook(int idleFrame, int now) const { return LookFrame(idleFrame, LookIndex(idleFrame, now) + 1); }
};

/* When players ordered a builder of one kind after each look, in frames from
 * the look: quantiles from the least to the most, one list per first look of
 * the grid, the last also for every later look (the policy file's
 * settings.looks.kinds; none in a file of format 2 or 1, where the order is
 * given at the look). */
struct OrderTimes {
	std::vector<std::vector<float>> quantiles;

	/* The frames after look `index` at which the player orders, drawn with
	 * `chance` in [0, 1) between the quantiles; 0 when players never ordered
	 * there. */
	int Draw(int index, double chance) const
	{
		if (quantiles.empty()) {
			return 0;
		}
		const std::vector<float>& row = quantiles[std::min<std::size_t>(index, quantiles.size() - 1)];
		if (row.empty()) {
			return 0;
		}
		if (row.size() == 1) {
			return static_cast<int>(std::lround(row.front()));
		}
		const double place = std::clamp<double>(chance, 0, 1) * static_cast<double>(row.size() - 1);
		const std::size_t below = std::min(static_cast<std::size_t>(place), row.size() - 2);
		const double between = place - static_cast<double>(below);
		return static_cast<int>(std::lround(row[below] + between * (row[below + 1] - row[below])));
	}
};

/* The longest wait a look grid may name, an hour of game time: one longer is
 * no grid a player keeps, and frames up to it added to any frame of a game
 * stay far inside an int. */
constexpr int MAX_LOOK_FRAMES = 60 * 60 * 30;

/* A file of format 1 names no looks; its factories' stay_idle checkpoints
 * were those of policy_samples_v5: from 15 s idle, every 30 s. */
inline const LookGrid FORMAT_1_FACTORY_LOOKS = {{15 * 30}, 30 * 30};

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
/* Map units an offset is divided by, and what a masked logit is set to
 * (Network.h). */
constexpr float DISTANCE_SCALE = network::DISTANCE_SCALE;
constexpr float NEGATIVE = network::NEGATIVE;
using network::Offset;
using network::SignedLog;
using network::ToHalf;

/* The offset of a cell's centre from its anchor (reason8.policy.samples.cell_centre). */
inline std::pair<float, float> CellCentre(int cell)
{
	const int column = cell / GRID;
	const int row = cell % GRID;
	return {(column + 0.5f) * CELL - HALF_GRID, (row + 0.5f) * CELL - HALF_GRID};
}

}  // namespace policy

/* The log-softmax of `logits` over the entries that are not masked
 * (policy::NEGATIVE); minus infinity for those that are. */
inline std::vector<float> LogSoftmax(const std::vector<float>& logits)
{
	float largest = -std::numeric_limits<float>::infinity();
	for (float logit : logits) {
		if (logit > policy::NEGATIVE / 2) {
			largest = std::max(largest, logit);
		}
	}
	double total = 0.0;
	for (float logit : logits) {
		if (logit > policy::NEGATIVE / 2) {
			total += std::exp(static_cast<double>(logit - largest));
		}
	}
	std::vector<float> found(logits.size(), -std::numeric_limits<float>::infinity());
	for (std::size_t index = 0; index < logits.size(); ++index) {
		if (logits[index] > policy::NEGATIVE / 2) {
			found[index] = static_cast<float>(logits[index] - largest - std::log(total));
		}
	}
	return found;
}

/* The inputs of one decision, encoded as a sample of reason8.policy.samples:
 * every place an offset from the builder. Empty slots are as the samples leave
 * them. */
struct PolicyInputs {
	std::vector<float> numeric;    // the vector's numbers as stored: half of the signed log
	std::vector<int> categorical;  // the vector's categories as codes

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

class PolicyNetwork : public NetworkFile {
public:
	/* What a decision keeps between its subgraphs. */
	struct Encoded {
		std::vector<float> torso;
		std::vector<float> anchorEntities;  // ANCHORS * entity
		std::vector<float> targetKeys;      // TARGETS * query
		std::vector<float> spotKeys;        // MAX_SPOTS * query
		std::vector<float> anchorKeys;      // ANCHORS * query
		std::array<std::uint8_t, policy::TARGETS> targetPresent{};
		std::array<std::uint8_t, policy::MAX_SPOTS> spotPresentBytes{};
		std::array<std::uint8_t, policy::ANCHORS> anchorStaticValid{};
		std::array<float, policy::TARGETS * 2> targetOffsets{};
		// the logit that the player leaves the builder as it is, for the whole
		// batch; none without the leave output
		std::optional<float> leave;
	};

	/* Combined output of Order + What for one order of a batch. */
	struct OrderEvaluation {
		std::vector<float> state;
		std::vector<float> what;
	};

	/* Combined output of Given + Stop/Facing/Targets/Spots/Anchors for one answer;
	 * with area heads also Area/Radius. */
	struct HeadsEvaluation {
		std::vector<float> given;
		float stop = 0.f;
		std::vector<float> facing;
		std::vector<float> targets;
		std::vector<float> spots;
		std::vector<float> anchors;
		float area = 0.f;           // the logit of giving a job on an area
		std::vector<float> radius;  // the logits of the area's radius bins; empty without area heads
	};

	/* The policy of the file at `path`; null with `error` set when it is not one. */
	static std::shared_ptr<const PolicyNetwork> Load(const std::string& path, std::string& error)
	{
		std::vector<char> bytes;
		if (!ReadBytes(path, bytes, error)) {
			return nullptr;
		}
		return FromBytes(bytes, error);
	}

	/* The policy of an ONNX Runtime bundle's bytes (.r8onnx, magic R8ONNX01);
	 * null with `error` set when they are not one. */
	static std::shared_ptr<const PolicyNetwork> FromBytes(const std::vector<char>& bytes, std::string& error)
	{
		auto network = std::shared_ptr<PolicyNetwork>(new PolicyNetwork());
		if (!network->ReadOnnx(bytes, error)) {
			return nullptr;
		}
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
	const std::vector<std::string>& Answers() const { return answers; }
	const std::vector<std::string>& NumericNames() const { return numericNames; }
	const std::vector<std::pair<std::string, std::vector<std::string>>>& Categorical() const { return categorical; }
	const std::vector<std::string>& UnitTypes() const { return unitTypes; }
	const std::vector<std::string>& Extractors() const { return extractors; }
	const std::vector<std::string>& WorkTasks() const { return workTasks; }
	const std::map<std::string, double>& SkillQuantiles() const { return skillQuantiles; }
	/* Whether the policy decides "leave it" apart from the order (Encoded::leave),
	 * so that its answers never give it. */
	bool HasLeaveOutput() const { return hasLeave; }
	/* Whether its heads say if a job is given on an area, and its radius. */
	bool HasAreaHeads() const { return !areaRadii.empty(); }
	/* The radius of an area order of each bin of the radius head, in map units. */
	const std::vector<float>& AreaRadii() const { return areaRadii; }
	const policy::LookGrid& FactoryLooks() const { return factoryLooks; }
	/* When mobile builders are looked at; none in a file of format 1, whose
	 * mobile builders never stay idle. */
	const std::optional<policy::LookGrid>& MobileLooks() const { return mobileLooks; }
	/* When players ordered a builder of `kind` after a look; none drawn for a
	 * kind the file names no times of. */
	const policy::OrderTimes& OrderTimesOf(const std::string& kind) const
	{
		static const policy::OrderTimes none;
		const auto found = orderTimes.find(kind);
		return found == orderTimes.end() ? none : found->second;
	}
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
		const onnx_runtime::OrtRuntime& runtime = *onnx->runtime;
		const OrtApi* api = runtime.Api();
		std::vector<float> numeric(numericNames.size(), 0.f);
		for (std::size_t index = 0; index < std::min(numeric.size(), inputs.numeric.size()); ++index) {
			numeric[index] = inputs.numeric[index];
		}
		std::vector<std::int32_t> categoricalValues(categorical.size(), 0);
		for (std::size_t index = 0; index < std::min(categoricalValues.size(), inputs.categorical.size()); ++index) {
			categoricalValues[index] = static_cast<std::int32_t>(inputs.categorical[index]);
		}
		const std::vector<std::int64_t> numericShape = {1, static_cast<std::int64_t>(numeric.size())};
		const std::vector<std::int64_t> categoricalShape = {1, static_cast<std::int64_t>(categoricalValues.size())};
		const std::vector<std::int64_t> unitShape = {1, policy::MAX_UNITS};
		const std::vector<std::int64_t> featureShape = {1, policy::MAX_FEATURES};
		const std::vector<std::int64_t> spotShape = {1, policy::MAX_SPOTS};

		std::array<onnx_runtime::UniqueValue, 21> inputValues = {
			onnx_runtime::WrapTensor(runtime, numeric.data(), numeric.size(), numericShape),
			onnx_runtime::WrapTensor(runtime, categoricalValues.data(), categoricalValues.size(), categoricalShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsType.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsSide.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsTask.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsDx.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsDz.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsHealth.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsBuild.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsAge.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.unitsFlags.data(), policy::MAX_UNITS, unitShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresDx.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresDz.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresMetal.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresEnergy.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresWreck.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.featuresPresent.data(), policy::MAX_FEATURES, featureShape),
			onnx_runtime::WrapTensor(runtime, inputs.spotsDx.data(), policy::MAX_SPOTS, spotShape),
			onnx_runtime::WrapTensor(runtime, inputs.spotsDz.data(), policy::MAX_SPOTS, spotShape),
			onnx_runtime::WrapTensor(runtime, inputs.spotsMetal.data(), policy::MAX_SPOTS, spotShape),
			onnx_runtime::WrapTensor(runtime, inputs.spotsState.data(), policy::MAX_SPOTS, spotShape),
		};
		static const char* const inputNames[21] = {
			"numeric", "categorical", "units_type", "units_side", "units_task", "units_dx", "units_dz", "units_health",
			"units_build", "units_age", "units_flags", "features_dx", "features_dz", "features_metal",
			"features_energy", "features_wreck", "features_present", "spots_dx", "spots_dz", "spots_metal",
			"spots_state",
		};
		static const char* const outputNames[10] = {
			"torso", "anchor_entities", "target_keys", "spot_keys", "anchor_keys", "target_present", "spot_present",
			"anchor_static_valid", "target_offsets", "leave",
		};
		const std::size_t outputs = hasLeave ? 10 : 9;
		std::array<const OrtValue*, 21> rawInputs{};
		for (std::size_t index = 0; index < inputValues.size(); ++index) {
			if (!inputValues[index]) {
				return encoded;
			}
			rawInputs[index] = inputValues[index].get();
		}
		std::array<OrtValue*, 10> rawOutputs{};
		OrtStatus* status = api->Run(onnx->encodeSession.get(), nullptr, inputNames, rawInputs.data(),
			rawInputs.size(), outputNames, outputs, rawOutputs.data());
		std::array<onnx_runtime::UniqueValue, 10> outputValues;
		for (std::size_t index = 0; index < outputs; ++index) {
			outputValues[index] = onnx_runtime::UniqueValue(rawOutputs[index], onnx_runtime::ValueDeleter{api});
		}
		if (status != nullptr) {
			api->ReleaseStatus(status);
			return encoded;
		}
		// an output of another shape fails the whole encoding, as a failed run does: no torso,
		// so no order is evaluated from it
		std::vector<float> leave;
		const bool copied
			= onnx_runtime::CopyFloats(api, outputValues[0].get(), encoded.torso, onnx->torsoSize)
			&& onnx_runtime::CopyFloats(api, outputValues[1].get(), encoded.anchorEntities,
				static_cast<std::size_t>(policy::ANCHORS) * onnx->entitySize)
			&& onnx_runtime::CopyFloats(api, outputValues[2].get(), encoded.targetKeys,
				static_cast<std::size_t>(policy::TARGETS) * onnx->querySize)
			&& onnx_runtime::CopyFloats(api, outputValues[3].get(), encoded.spotKeys,
				static_cast<std::size_t>(policy::MAX_SPOTS) * onnx->querySize)
			&& onnx_runtime::CopyFloats(api, outputValues[4].get(), encoded.anchorKeys,
				static_cast<std::size_t>(policy::ANCHORS) * onnx->querySize)
			&& onnx_runtime::CopyBools(api, outputValues[5].get(), encoded.targetPresent.data(), policy::TARGETS)
			&& onnx_runtime::CopyBools(api, outputValues[6].get(), encoded.spotPresentBytes.data(), policy::MAX_SPOTS)
			&& onnx_runtime::CopyBools(api, outputValues[7].get(), encoded.anchorStaticValid.data(), policy::ANCHORS)
			&& onnx_runtime::CopyFloatsTo(
				api, outputValues[8].get(), encoded.targetOffsets.data(), encoded.targetOffsets.size())
			&& (!hasLeave || onnx_runtime::CopyFloats(api, outputValues[9].get(), leave, 1));
		if (!copied) {
			return Encoded();
		}
		if (hasLeave) {
			encoded.leave = leave[0];
		}
		return encoded;
	}

	/* The state and answer logits of order `position` of the batch. */
	OrderEvaluation EvaluateOrder(const Encoded& encoded, int position, const PreviousOrder& previous) const
	{
		OrderEvaluation result;
		const onnx_runtime::OrtRuntime& runtime = *onnx->runtime;
		const OrtApi* api = runtime.Api();
		const std::int64_t previousAnswer = previous.answer < 0
			? static_cast<std::int64_t>(answers.size())
			: previous.answer;
		const float previousDx = static_cast<float>(previous.dx);
		const float previousDz = static_cast<float>(previous.dz);
		const float previousHasPlace = previous.hasPlace ? 1.f : 0.f;
		const std::int64_t sequencePosition = std::min(position, policy::SEQUENCE - 1);
		const std::vector<std::int64_t> torsoShape = {1, onnx->torsoSize};
		const std::vector<std::int64_t> scalarShape = {1};
		if (encoded.torso.size() != static_cast<std::size_t>(onnx->torsoSize)) {
			return result;
		}
		std::array<onnx_runtime::UniqueValue, 6> inputValues = {
			onnx_runtime::WrapTensor(runtime, encoded.torso.data(), encoded.torso.size(), torsoShape),
			onnx_runtime::WrapTensor(runtime, &previousAnswer, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &previousDx, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &previousDz, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &previousHasPlace, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &sequencePosition, 1, scalarShape),
		};
		static const char* const inputNames[6]
			= {"torso", "previous_answer", "previous_dx", "previous_dz", "previous_has_place", "position"};
		static const char* const outputNames[2] = {"state", "what"};
		std::array<const OrtValue*, 6> rawInputs{};
		for (std::size_t index = 0; index < inputValues.size(); ++index) {
			if (!inputValues[index]) {
				return result;
			}
			rawInputs[index] = inputValues[index].get();
		}
		std::array<OrtValue*, 2> rawOutputs{};
		OrtStatus* status = api->Run(onnx->orderSession.get(), nullptr, inputNames, rawInputs.data(),
			rawInputs.size(), outputNames, rawOutputs.size(), rawOutputs.data());
		std::array<onnx_runtime::UniqueValue, 2> outputValues;
		for (std::size_t index = 0; index < rawOutputs.size(); ++index) {
			outputValues[index] = onnx_runtime::UniqueValue(rawOutputs[index], onnx_runtime::ValueDeleter{api});
		}
		if (status != nullptr) {
			api->ReleaseStatus(status);
			return result;
		}
		if (!onnx_runtime::CopyFloats(api, outputValues[0].get(), result.state, onnx->torsoSize)
			|| !onnx_runtime::CopyFloats(api, outputValues[1].get(), result.what, answers.size())) {
			return OrderEvaluation();
		}
		return result;
	}

	/* The given state and all heads after the answer, for one answer of the batch. */
	HeadsEvaluation EvaluateHeads(
		const Encoded& encoded, const std::vector<float>& state, int answer, const PreviousOrder& previous) const
	{
		HeadsEvaluation result;
		const onnx_runtime::OrtRuntime& runtime = *onnx->runtime;
		const OrtApi* api = runtime.Api();
		const std::int64_t selectedAnswerIndex = std::max(answer, 0);
		const float previousDx = static_cast<float>(previous.dx);
		const float previousDz = static_cast<float>(previous.dz);
		const float previousHasPlace = previous.hasPlace ? 1.f : 0.f;
		const std::vector<std::int64_t> stateShape = {1, onnx->torsoSize};
		const std::vector<std::int64_t> scalarShape = {1};
		const std::vector<std::int64_t> targetKeysShape = {1, policy::TARGETS, onnx->querySize};
		const std::vector<std::int64_t> targetPresentShape = {1, policy::TARGETS};
		const std::vector<std::int64_t> targetOffsetsShape = {1, policy::TARGETS, 2};
		const std::vector<std::int64_t> spotKeysShape = {1, policy::MAX_SPOTS, onnx->querySize};
		const std::vector<std::int64_t> spotPresentShape = {1, policy::MAX_SPOTS};
		const std::vector<std::int64_t> anchorKeysShape = {1, policy::ANCHORS, onnx->querySize};
		const std::vector<std::int64_t> anchorValidShape = {1, policy::ANCHORS};
		if (state.size() != static_cast<std::size_t>(onnx->torsoSize)
			|| encoded.targetKeys.size() != static_cast<std::size_t>(policy::TARGETS) * onnx->querySize
			|| encoded.spotKeys.size() != static_cast<std::size_t>(policy::MAX_SPOTS) * onnx->querySize
			|| encoded.anchorKeys.size() != static_cast<std::size_t>(policy::ANCHORS) * onnx->querySize) {
			return result;
		}
		std::array<onnx_runtime::UniqueValue, 12> inputValues = {
			onnx_runtime::WrapTensor(runtime, state.data(), state.size(), stateShape),
			onnx_runtime::WrapTensor(runtime, &selectedAnswerIndex, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, encoded.targetKeys.data(), encoded.targetKeys.size(), targetKeysShape),
			onnx_runtime::WrapBoolTensor(runtime, encoded.targetPresent.data(), policy::TARGETS, targetPresentShape),
			onnx_runtime::WrapTensor(
				runtime, encoded.targetOffsets.data(), encoded.targetOffsets.size(), targetOffsetsShape),
			onnx_runtime::WrapTensor(runtime, encoded.spotKeys.data(), encoded.spotKeys.size(), spotKeysShape),
			onnx_runtime::WrapBoolTensor(runtime, encoded.spotPresentBytes.data(), policy::MAX_SPOTS, spotPresentShape),
			onnx_runtime::WrapTensor(runtime, encoded.anchorKeys.data(), encoded.anchorKeys.size(), anchorKeysShape),
			onnx_runtime::WrapBoolTensor(runtime, encoded.anchorStaticValid.data(), policy::ANCHORS, anchorValidShape),
			onnx_runtime::WrapTensor(runtime, &previousDx, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &previousDz, 1, scalarShape),
			onnx_runtime::WrapTensor(runtime, &previousHasPlace, 1, scalarShape),
		};
		static const char* const inputNames[12] = {
			"state", "answer", "target_keys", "target_present", "target_offsets", "spot_keys", "spot_present",
			"anchor_keys", "anchor_static_valid", "previous_dx", "previous_dz", "previous_has_place",
		};
		static const char* const outputNames[8]
			= {"given", "stop", "facing", "target", "spot", "anchor", "area", "radius"};
		const std::size_t outputs = HasAreaHeads() ? 8 : 6;
		std::array<const OrtValue*, 12> rawInputs{};
		for (std::size_t index = 0; index < inputValues.size(); ++index) {
			if (!inputValues[index]) {
				return result;
			}
			rawInputs[index] = inputValues[index].get();
		}
		std::array<OrtValue*, 8> rawOutputs{};
		OrtStatus* status = api->Run(onnx->headsSession.get(), nullptr, inputNames, rawInputs.data(),
			rawInputs.size(), outputNames, outputs, rawOutputs.data());
		std::array<onnx_runtime::UniqueValue, 8> outputValues;
		for (std::size_t index = 0; index < outputs; ++index) {
			outputValues[index] = onnx_runtime::UniqueValue(rawOutputs[index], onnx_runtime::ValueDeleter{api});
		}
		if (status != nullptr) {
			api->ReleaseStatus(status);
			return result;
		}
		// an output of another shape fails all the heads, as a failed run does
		std::vector<float> stopOutput;
		std::vector<float> areaOutput;
		const bool copied = onnx_runtime::CopyFloats(api, outputValues[0].get(), result.given, onnx->torsoSize)
			&& onnx_runtime::CopyFloats(api, outputValues[1].get(), stopOutput, 1)
			&& onnx_runtime::CopyFloats(api, outputValues[2].get(), result.facing, 4)
			&& onnx_runtime::CopyFloats(api, outputValues[3].get(), result.targets, policy::TARGETS)
			&& onnx_runtime::CopyFloats(api, outputValues[4].get(), result.spots, policy::MAX_SPOTS)
			&& onnx_runtime::CopyFloats(api, outputValues[5].get(), result.anchors, policy::ANCHORS)
			&& (!HasAreaHeads()
				|| (onnx_runtime::CopyFloats(api, outputValues[6].get(), areaOutput, 1)
					&& onnx_runtime::CopyFloats(api, outputValues[7].get(), result.radius, areaRadii.size())));
		if (!copied) {
			return HeadsEvaluation();
		}
		result.stop = stopOutput[0];
		if (HasAreaHeads()) {
			result.area = areaOutput[0];
		}
		return result;
	}

	/* The cells' logits around the anchor `anchor` (an index of Anchors). */
	std::vector<float> Cells(const Encoded& encoded, const std::vector<float>& given, int anchor) const
	{
		std::vector<float> result;
		const onnx_runtime::OrtRuntime& runtime = *onnx->runtime;
		const OrtApi* api = runtime.Api();
		const std::int64_t anchorIndex = std::max(anchor, 0);
		const std::vector<std::int64_t> givenShape = {1, onnx->torsoSize};
		const std::vector<std::int64_t> entitiesShape = {1, policy::ANCHORS, onnx->entitySize};
		const std::vector<std::int64_t> scalarShape = {1};
		if (given.size() != static_cast<std::size_t>(onnx->torsoSize)
			|| encoded.anchorEntities.size() != static_cast<std::size_t>(policy::ANCHORS) * onnx->entitySize) {
			return result;
		}
		std::array<onnx_runtime::UniqueValue, 3> inputValues = {
			onnx_runtime::WrapTensor(runtime, given.data(), given.size(), givenShape),
			onnx_runtime::WrapTensor(runtime, encoded.anchorEntities.data(), encoded.anchorEntities.size(), entitiesShape),
			onnx_runtime::WrapTensor(runtime, &anchorIndex, 1, scalarShape),
		};
		static const char* const inputNames[3] = {"given", "anchor_entities", "anchor"};
		static const char* const outputNames[1] = {"cell"};
		if (!inputValues[0] || !inputValues[1] || !inputValues[2]) {
			return result;
		}
		const OrtValue* rawInputs[3] = {inputValues[0].get(), inputValues[1].get(), inputValues[2].get()};
		OrtValue* rawOutput = nullptr;
		OrtStatus* status = api->Run(
			onnx->cellSession.get(), nullptr, inputNames, rawInputs, 3, outputNames, 1, &rawOutput);
		onnx_runtime::UniqueValue outputValue(rawOutput, onnx_runtime::ValueDeleter{api});
		if (status != nullptr) {
			api->ReleaseStatus(status);
			return result;
		}
		if (!onnx_runtime::CopyFloats(api, outputValue.get(), result, policy::CELLS)) {
			return {};
		}
		return result;
	}

	int AttentionLayers() const { return attentionLayers; }

private:
	PolicyNetwork() = default;
	PolicyNetwork(const PolicyNetwork&) = delete;
	PolicyNetwork& operator=(const PolicyNetwork&) = delete;

	struct OnnxBackend {
		const onnx_runtime::OrtRuntime* runtime = nullptr;
		onnx_runtime::UniqueSession encodeSession;
		onnx_runtime::UniqueSession orderSession;
		onnx_runtime::UniqueSession headsSession;
		onnx_runtime::UniqueSession cellSession;
		int torsoSize = 0;
		int entitySize = 0;
		int querySize = 0;
	};

	bool ReadHeader(const Json::Value& header, std::string& error)
	{
		try {
			const Json::Value& shape = header["shape"];
			if (shape["use_strategy"].asBool() || !shape["use_entities"].asBool()) {
				error = "the library evaluates a policy with entities and without the strategy only";
				return false;
			}
			if (shape.get("memories", false).asBool() || shape.get("spot_levels", false).asBool()) {
				error = "the policy file reads memories or spot levels, which the library does not gather";
				return false;
			}
			hasLeave = shape.isMember("leave_answer") && !shape["leave_answer"].isNull();
			attentionLayers = shape.get("attention_layers", 0).asInt();
			attentionHeads = shape.get("attention_heads", 1).asInt();
			attentionNearest = shape.get("attention_nearest", 0).asInt();
			attentionSpots = shape.get("attention_spots", 0).asInt();
			if (attentionLayers < 0 || attentionLayers > 16 || attentionHeads < 1 || attentionNearest < 0
				|| attentionSpots < 0) {
				error = "the policy file's attention is not one the library evaluates";
				return false;
			}
			if (attentionLayers > 0 && (attentionNearest == 0 || attentionNearest >= policy::ENTITIES)) {
				// every entity attending takes many times what a decision may take in the game
				error = "the policy file lets every entity attend: the library evaluates attention only between the "
					"entities nearest to the builder (attention_nearest below "
					+ std::to_string(policy::ENTITIES) + ")";
				return false;
			}
			const Json::Value& settings = header["settings"];
			if (settings["max_units"].asInt() != policy::MAX_UNITS || settings["max_features"].asInt() != policy::MAX_FEATURES
				|| settings["max_spots"].asInt() != policy::MAX_SPOTS || settings["grid"].asInt() != policy::GRID
				|| settings["cell"].asInt() != policy::CELL) {
				error = "the policy file's sizes are not the library's";
				return false;
			}
			if (!ReadLookGrids(header, error) || !ReadAreaRadii(header, error)) {
				return false;
			}
			name = header["name"].asString();
			const Json::Value& inputs = header["inputs"];
			for (const Json::Value& answer : inputs["answers"]) {
				answerIndex[answer.asString()] = static_cast<int>(answers.size());
				answers.push_back(answer.asString());
			}
			if (answers.empty()) {
				error = "the policy file has no answers";
				return false;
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
		} catch (const std::exception& exception) {
			error = std::string("malformed policy file: ") + exception.what();
			return false;
		}
		return true;
	}

	/* When a builder the policy leaves idle is looked at: settings.looks of
	 * format 3, settings.stay_idle of format 2, the samples' grid of format 1
	 * for factories. */
	bool ReadLookGrids(const Json::Value& header, std::string& error)
	{
		const std::string format = header["format"].asString();
		if (format == POLICY_ONNX_FORMAT) {
			return ReadLooks(header["settings"]["looks"], error);
		}
		const Json::Value& stay = header["settings"]["stay_idle"];
		if (format == POLICY_ONNX_FORMAT_1) {
			factoryLooks = policy::FORMAT_1_FACTORY_LOOKS;
			return true;
		}
		const auto read = [&](const char* kind, policy::LookGrid& grid) {
			const Json::Value& entry = stay[kind];
			if (!entry.isObject() || !entry.isMember("first_frames") || !entry.isMember("every_frames")) {
				error = std::string("the policy file says not when to look again at an idle ") + kind;
				return false;
			}
			const auto frames = [&](const char* field, int least, int& value) {
				const Json::Value& number = entry[field];
				if (!number.isIntegral() || number.asLargestInt() < least
					|| number.asLargestInt() > policy::MAX_LOOK_FRAMES) {
					std::string written = number.toStyledString();
					written.erase(written.find_last_not_of('\n') + 1);
					error = std::string("the policy file's settings.stay_idle.") + kind + "." + field + " is "
						+ written.substr(0, 40) + ", not a whole number from " + std::to_string(least) + " to "
						+ std::to_string(policy::MAX_LOOK_FRAMES) + " frames";
					return false;
				}
				value = static_cast<int>(number.asLargestInt());
				return true;
			};
			grid.firstFrames = {0};
			return frames("first_frames", 0, grid.firstFrames[0]) && frames("every_frames", 1, grid.everyFrames);
		};
		policy::LookGrid mobile;
		if (!read("factory", factoryLooks) || !read("mobile", mobile)) {
			return false;
		}
		mobileLooks = mobile;
		return true;
	}

	/* The samples' looks, the same for every kind of builder, and when players
	 * ordered after each look, by kind. */
	bool ReadLooks(const Json::Value& looks, std::string& error)
	{
		const auto frames = [](const Json::Value& number, int least) {
			return number.isIntegral() && number.asLargestInt() >= least
				&& number.asLargestInt() <= policy::MAX_LOOK_FRAMES;
		};
		const Json::Value& first = looks["first_frames"];
		policy::LookGrid grid;
		if (!first.isArray() || first.empty() || !frames(looks["every_frames"], 1)) {
			error = "the policy file's settings.looks names not its first looks and the frames between later ones";
			return false;
		}
		for (const Json::Value& look : first) {
			if (!frames(look, 1) || (!grid.firstFrames.empty() && look.asInt() <= grid.firstFrames.back())) {
				error = "the policy file's settings.looks.first_frames do not rise from 1 to "
					+ std::to_string(policy::MAX_LOOK_FRAMES) + " frames";
				return false;
			}
			grid.firstFrames.push_back(look.asInt());
		}
		grid.everyFrames = looks["every_frames"].asInt();
		factoryLooks = grid;
		mobileLooks = grid;
		orderTimes.clear();
		const Json::Value& kinds = looks["kinds"];
		if (!kinds.isObject()) {
			error = "the policy file's settings.looks names not what players did by kind";
			return false;
		}
		for (const std::string& kind : kinds.getMemberNames()) {
			const Json::Value& rows = kinds[kind];
			if (!rows.isArray() || rows.size() != first.size()) {
				error = "the policy file's settings.looks.kinds." + kind + " has not one entry per first look";
				return false;
			}
			policy::OrderTimes& times = orderTimes[kind];
			for (const Json::Value& row : rows) {
				const Json::Value& quantiles = row["ordered_after"];
				if (!quantiles.isArray()) {
					error = "the policy file's settings.looks.kinds." + kind + " names not when players ordered";
					return false;
				}
				std::vector<float>& written = times.quantiles.emplace_back();
				for (const Json::Value& quantile : quantiles) {
					if (!quantile.isNumeric() || quantile.asDouble() < 0 || quantile.asDouble() > policy::MAX_LOOK_FRAMES
						|| (!written.empty() && quantile.asFloat() < written.back())) {
						error = "the policy file's settings.looks.kinds." + kind
							+ " names order times that do not rise from 0 frames";
						return false;
					}
					written.push_back(quantile.asFloat());
				}
			}
		}
		return true;
	}

	/* The radii of the area heads' bins, one per output of the radius head; a
	 * policy without area heads has none. */
	bool ReadAreaRadii(const Json::Value& header, std::string& error)
	{
		if (!header["shape"].get("area_heads", false).asBool()) {
			return true;
		}
		for (const Json::Value& radius : header["settings"]["area_radii"]) {
			areaRadii.push_back(radius.asFloat());
		}
		if (areaRadii.empty() || std::ranges::any_of(areaRadii, [](float radius) { return !(radius > 0.f); })) {
			error = "the policy file has area heads without the radii of their bins";
			areaRadii.clear();
			return false;
		}
		return true;
	}

	bool ReadOnnx(const std::vector<char>& data, std::string& error)
	{
		const std::size_t magicSize = 8;
		if (data.size() < magicSize + 4 || std::memcmp(data.data(), POLICY_ONNX_MAGIC, magicSize) != 0) {
			error = std::string("not an ONNX policy file (") + POLICY_ONNX_FORMAT + ")";
			return false;
		}
		std::uint32_t length = 0;
		for (int byte = 3; byte >= 0; --byte) {
			length = (length << 8) | static_cast<unsigned char>(data[magicSize + byte]);
		}
		const std::size_t start = magicSize + 4;
		if (length > data.size() - start) {
			error = "the ONNX policy file is cut short";
			return false;
		}
		Json::Value header;
		Json::CharReaderBuilder builder;
		std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
		std::string errors;
		if (!reader->parse(data.data() + start, data.data() + start + length, &header, &errors)) {
			error = "cannot read the ONNX policy file's header: " + errors;
			return false;
		}
		int parsedStateFormat = network::SNAPSHOT_STATE_FORMAT;
		std::size_t parsedWeights = 0;
		int torsoSize = 0;
		int entitySize = 0;
		int querySize = 0;
		std::size_t payloadSize = 0;
		struct SubgraphSlice {
			std::size_t offset = 0;
			std::size_t size = 0;
		};
		std::array<SubgraphSlice, 4> slices{};
		const char* const subgraphNames[4] = {"encode", "order", "heads", "cell"};
		try {
			const std::string format = header["format"].asString();
			if (format != POLICY_ONNX_FORMAT && format != POLICY_ONNX_FORMAT_2 && format != POLICY_ONNX_FORMAT_1) {
				error = "an ONNX policy file of format " + format + ", not " + POLICY_ONNX_FORMAT + ", "
					+ POLICY_ONNX_FORMAT_2 + " or " + POLICY_ONNX_FORMAT_1;
				return false;
			}
			parsedStateFormat = header["settings"].get("state_format", network::SNAPSHOT_STATE_FORMAT).asInt();
			if (parsedStateFormat != network::SNAPSHOT_STATE_FORMAT
				&& parsedStateFormat != network::EACH_SECOND_STATE_FORMAT) {
				error = "the policy file's entities are of state format " + std::to_string(parsedStateFormat)
					+ ", which the library cannot give";
				return false;
			}
			if (!ReadHeader(header, error)) {
				return false;
			}
			const Json::Value& shape = header["shape"];
			torsoSize = shape["torso"].asInt();
			entitySize = shape["entity"].asInt();
			querySize = shape["query"].asInt();
			if (torsoSize < 1 || entitySize < 1 || querySize < 1) {
				error = "the ONNX policy file has invalid shape sizes";
				return false;
			}
			if (attentionLayers > 0 && entitySize % attentionHeads != 0) {
				error = "an entity of " + std::to_string(entitySize) + " numbers does not split into "
					+ std::to_string(attentionHeads) + " heads";
				return false;
			}
			parsedWeights = static_cast<std::size_t>(header.get("weights", 0).asUInt64());
			payloadSize = static_cast<std::size_t>(header["model_bytes"].asUInt64());
			const std::size_t availablePayload = data.size() - start - length;
			if (payloadSize != availablePayload) {
				error = "the ONNX policy file has " + std::to_string(availablePayload)
					+ " bytes of model data, not " + std::to_string(payloadSize);
				return false;
			}
			const Json::Value& models = header["models"];
			for (int index = 0; index < 4; ++index) {
				const Json::Value& entry = models[subgraphNames[index]];
				if (!entry.isObject() || !entry.isMember("offset") || !entry.isMember("size")) {
					error = std::string("the ONNX policy file has no ") + subgraphNames[index] + " subgraph";
					return false;
				}
				const std::size_t offset = static_cast<std::size_t>(entry["offset"].asUInt64());
				const std::size_t size = static_cast<std::size_t>(entry["size"].asUInt64());
				if (size == 0 || offset > payloadSize || size > payloadSize - offset) {
					error = std::string("subgraph ") + subgraphNames[index] + " is outside the ONNX policy file";
					return false;
				}
				slices[index] = {offset, size};
			}
		} catch (const std::exception& exception) {
			error = std::string("malformed ONNX policy file: ") + exception.what();
			return false;
		}
		const onnx_runtime::OrtRuntime* runtime = onnx_runtime::OrtRuntime::Instance(error);
		if (runtime == nullptr) {
			return false;
		}
		const OrtApi* api = runtime->Api();
		OrtSessionOptions* rawOptions = nullptr;
		if (!onnx_runtime::CheckStatus(api, api->CreateSessionOptions(&rawOptions), "CreateSessionOptions", error)) {
			return false;
		}
		onnx_runtime::UniqueSessionOptions options(rawOptions, onnx_runtime::SessionOptionsDeleter{api});
		if (!onnx_runtime::CheckStatus(api, api->SetIntraOpNumThreads(options.get(), 1), "SetIntraOpNumThreads", error)
			|| !onnx_runtime::CheckStatus(api, api->SetInterOpNumThreads(options.get(), 1), "SetInterOpNumThreads", error)
			|| !onnx_runtime::CheckStatus(
				api, api->SetSessionExecutionMode(options.get(), ORT_SEQUENTIAL), "SetSessionExecutionMode", error)
			|| !onnx_runtime::CheckStatus(api, api->SetSessionGraphOptimizationLevel(options.get(), ORT_ENABLE_ALL),
				"SetSessionGraphOptimizationLevel", error)) {
			return false;
		}
		auto backend = std::make_unique<OnnxBackend>();
		backend->runtime = runtime;
		backend->torsoSize = torsoSize;
		backend->entitySize = entitySize;
		backend->querySize = querySize;
		const char* payload = data.data() + start + length;
		onnx_runtime::UniqueSession* targets[4]
			= {&backend->encodeSession, &backend->orderSession, &backend->headsSession, &backend->cellSession};
		for (int index = 0; index < 4; ++index) {
			OrtSession* rawSession = nullptr;
			if (!onnx_runtime::CheckStatus(api,
					api->CreateSessionFromArray(
						runtime->Env(), payload + slices[index].offset, slices[index].size, options.get(), &rawSession),
					subgraphNames[index], error)) {
				return false;
			}
			*targets[index] = onnx_runtime::UniqueSession(rawSession, onnx_runtime::SessionDeleter{api});
		}
		onnx = std::move(backend);
		SetFileMetadata(data.size(), parsedWeights, parsedStateFormat);
		return true;
	}

	std::string name;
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
	int attentionLayers = 0;   // layers of attention between the entities, none without
	int attentionHeads = 1;
	int attentionNearest = 0;  // how many entities, the nearest, attend; 0 for all
	int attentionSpots = 0;    // of those, the nearest metal spots first
	bool hasLeave = false;     // "leave it" is the encode subgraph's output of its own
	std::vector<float> areaRadii;  // map units, per bin of the radius head; empty without area heads
	policy::LookGrid factoryLooks;
	std::optional<policy::LookGrid> mobileLooks;
	std::map<std::string, policy::OrderTimes> orderTimes;  // by kind of builder; none before format 3
	std::unique_ptr<OnnxBackend> onnx;
};

}  // namespace reason8

#endif  // REASON8_POLICY_H
