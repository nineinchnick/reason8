/* Reason8 army general: the general's network, from its ONNX file to the checked answer
 * the controller plays. GPL-2.0-or-later.
 *
 * Two kinds of file answer the same question, the share of each class's metal per cell
 * (docs/reference/army-general-file.md):
 *
 * - a plain general reads the grid of inputs and the map;
 * - a pushing general, whose manifest has `push`, also reads the enemy start the player
 *   pushed at its last tick. It decides by itself whether the player pushes and at which
 *   start, and its shares are already those of the push.
 *
 * The file and its manifest have to agree on which kind it is. */

#ifndef REASON8_GENERAL_NETWORK_H
#define REASON8_GENERAL_NETWORK_H

#include "GeneralInputs.h"
#include "GeneralPings.h"
#include "OnnxModel.h"

#include "json/json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace reason8 {

/* The enemy start the player pushed at its last tick, `NONE` before the first and when it
 * held. The network learned from the ticks alone, so an answer between two of them does
 * not change what it is told next. */
class PushMemory {
public:
	static constexpr int NONE = -1;

	int Last() const { return last; }

	void Answered(bool tick, int target)
	{
		if (tick) {
			last = target;
		}
	}

private:
	int last = NONE;
};

class GeneralNetwork {
public:
	static constexpr int HORIZONS = 3;

	/* Whether the player pushes now, and where. */
	struct Push {
		int target = PushMemory::NONE;  // the enemy start's cell
		float chance = 0.f;
	};

	struct Answer {
		std::vector<float> logShares;  // of every placed class, horizon and cell
		std::vector<float> pingLogits;
		bool pingsValid = false;
		std::optional<Push> push;  // of a pushing general
	};

	/* The graph `manifest` names in `folder`, for the channels, the classes and the pings
	 * it lists; false with `error` when it cannot be loaded or is not the kind of graph
	 * the manifest describes. */
	bool Load(const std::string& folder, const Json::Value& manifest, std::string& error)
	{
		channels = 0;
		openStarts = -1;
		for (const char* group : {"cells", "static", "global"}) {
			for (const Json::Value& name : manifest["channels"][group]) {
				if (name.asString() == OPEN_STARTS) {
					openStarts = static_cast<int>(channels);
				}
				++channels;
			}
		}
		classes = manifest["classes"].size();
		hasPings = manifest.isMember("pings");
		pushes = manifest.isMember("push");
		if (pushes && !ReadPush(manifest, error)) {
			return false;
		}
		return network.Load(folder + "/" + manifest["general"]["file"].asString(), error) && SameGraph(error);
	}

	bool Pushes() const { return pushes; }
	/* The chance from which the player pushes; the graph holds it too and applies it. */
	float PushCut() const { return pushCut; }

	/* The network's log shares, and ping logits when the manifest includes learned
	 * pings. A pushing general is told `lastTarget`, the start of the last tick's push.
	 * Placement failure returns false with `error`; an invalid optional ping output
	 * leaves `pingsValid` false without aborting valid placement. */
	bool Run(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, int lastTarget, Answer& answer,
		std::string& error) const
	{
		answer = {};
		if (inputs.size() != static_cast<std::size_t>(channels * general::CELLS)
			|| onMap.size() != static_cast<std::size_t>(general::CELLS)) {
			error = "the inputs or the map are not those of one moment";
			return false;
		}
		return pushes ? RunPushing(inputs, onMap, lastTarget, answer, error) : RunPlain(inputs, onMap, answer, error);
	}

private:
	static constexpr const char* OPEN_STARTS = "enemy_starts_uncleared";
	static constexpr const char* PING_OUTPUT = "ping_logits";
	/* How far from one a class's shares over the map may add up. */
	static constexpr double SHARE_SUM_TOLERANCE = 1e-3;

	/* The cut and the names of a pushing general's manifest. */
	bool ReadPush(const Json::Value& manifest, std::string& error)
	{
		const Json::Value& push = manifest["push"];
		if (!push.isObject() || !push["cut"].isNumeric() || push["cut"].isBool()) {
			error = "the manifest's push has no cut";
			return false;
		}
		pushCut = push["cut"].asFloat();
		if (!(pushCut > 0.f && pushCut < 1.f)) {
			error = "the manifest's push cut is not a chance between 0 and 1";
			return false;
		}
		if (openStarts < 0) {
			error = std::string("a pushing general reads the channel ") + OPEN_STARTS;
			return false;
		}
		if (!Lists(manifest["general"]["inputs"], ExpectedInputs())
			|| !Lists(manifest["general"]["outputs"], ExpectedOutputs())) {
			error = "the manifest names other inputs or outputs than a pushing general's";
			return false;
		}
		return true;
	}

	static bool Lists(const Json::Value& names, const std::vector<OnnxModel::Port>& ports)
	{
		if (!names.isArray() || names.size() != ports.size()) {
			return false;
		}
		for (Json::ArrayIndex index = 0; index < names.size(); ++index) {
			if (!names[index].isString() || names[index].asString() != ports[index].name) {
				return false;
			}
		}
		return true;
	}

	std::vector<OnnxModel::Port> ExpectedInputs() const
	{
		std::vector<OnnxModel::Port> ports = {
			{"inputs", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, channels, general::SIDE, general::SIDE}},
			{"on_map", pushes ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT : ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, {1, general::CELLS}},
		};
		if (pushes) {
			ports.push_back({"last_target", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}});
		}
		return ports;
	}

	std::vector<OnnxModel::Port> ExpectedOutputs() const
	{
		std::vector<OnnxModel::Port> ports = {
			{pushes ? "shares" : "log_shares", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, classes, HORIZONS, general::CELLS}},
		};
		if (pushes) {
			ports.push_back({"push_chance", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1}});
			ports.push_back({"push_target", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {1}});
		}
		if (hasPings) {
			ports.push_back({PING_OUTPUT, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, general::learned_pings::KINDS, general::CELLS}});
		}
		return ports;
	}

	/* The graph reads exactly the inputs of its manifest's kind and answers them all, in
	 * the types and shapes this library runs it with. A pushing graph under a plain
	 * manifest, or the other way round, would otherwise play without its push. */
	bool SameGraph(std::string& error) const
	{
		std::vector<OnnxModel::Port> inputs, outputs;
		if (!network.InputPorts(inputs, error) || !network.OutputPorts(outputs, error)) {
			return false;
		}
		const std::vector<OnnxModel::Port> expectedInputs = ExpectedInputs(), expectedOutputs = ExpectedOutputs();
		const auto fits = [](const std::vector<OnnxModel::Port>& ports, const OnnxModel::Port& wanted) {
			return std::ranges::any_of(ports, [&wanted](const OnnxModel::Port& port) { return Fits(port, wanted); });
		};
		for (const OnnxModel::Port& wanted : expectedInputs) {
			if (!fits(inputs, wanted)) {
				error = "the graph has no input " + wanted.name + " of the type and shape its manifest implies";
				return false;
			}
		}
		for (const OnnxModel::Port& wanted : expectedOutputs) {
			if (!fits(outputs, wanted)) {
				error = "the graph has no output " + wanted.name + " of the type and shape its manifest implies";
				return false;
			}
		}
		if (inputs.size() != expectedInputs.size() || (pushes && outputs.size() != expectedOutputs.size())) {
			error = "the graph has inputs or outputs its manifest does not describe";
			return false;
		}
		return true;
	}

	/* Dimensions the graph leaves open (-1) fit any size. */
	static bool Fits(const OnnxModel::Port& port, const OnnxModel::Port& wanted)
	{
		return port.name == wanted.name && port.type == wanted.type
			&& std::ranges::equal(port.shape, wanted.shape,
				[](std::int64_t open, std::int64_t size) { return open == size || open < 0; });
	}

	bool RunPlain(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, Answer& answer,
		std::string& error) const
	{
		std::vector<OnnxModel::Output> outputs;
		if (!network.Run({OnnxModel::Tensor("inputs", inputs, {1, channels, general::SIDE, general::SIDE}),
							 OnnxModel::Bools("on_map", onMap, {1, general::CELLS})},
				Names(ExpectedOutputs()), outputs, error)
			|| !SameShape(outputs[0], ExpectedOutputs()[0], error)) {
			return false;
		}
		if (!general::ValidLogShares(outputs[0].floats, onMap)) {
			error = "invalid log_shares values for the map";
			return false;
		}
		answer.logShares = std::move(outputs[0].floats);
		TakePings(outputs, onMap, answer);
		return true;
	}

	bool RunPushing(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, int lastTarget,
		Answer& answer, std::string& error) const
	{
		if (lastTarget < PushMemory::NONE || lastTarget >= general::CELLS) {
			error = "the last push was at no cell of the grid";
			return false;
		}
		const std::vector<float> map(onMap.begin(), onMap.end());
		const std::vector<std::int64_t> last = {lastTarget};
		const std::vector<OnnxModel::Port> expected = ExpectedOutputs();
		std::vector<OnnxModel::Output> outputs;
		if (!network.Run({OnnxModel::Tensor("inputs", inputs, {1, channels, general::SIDE, general::SIDE}),
							 OnnxModel::Tensor("on_map", map, {1, general::CELLS}), OnnxModel::Tensor("last_target", last, {1})},
				Names(expected), outputs, error)) {
			return false;
		}
		for (std::size_t index = 0; index < 3; ++index) {
			if (!SameShape(outputs[index], expected[index], error)) {
				return false;
			}
		}
		if (!ValidShares(outputs[0].floats, onMap)) {
			error = "invalid shares values for the map";
			return false;
		}
		const std::span<const float> starts =
			std::span(inputs).subspan(static_cast<std::size_t>(openStarts) * general::CELLS, general::CELLS);
		Push push;
		push.chance = outputs[1].floats[0];
		if (!ValidPush(push.chance, outputs[2].integers[0], starts, onMap, error)) {
			return false;
		}
		push.target = static_cast<int>(outputs[2].integers[0]);
		answer.push = push;
		answer.logShares = std::move(outputs[0].floats);
		for (float& share : answer.logShares) {
			share = share > 0.f ? std::log(share) : -std::numeric_limits<float>::infinity();
		}
		TakePings(outputs, onMap, answer);
		return true;
	}

	/* A chance that is no number would read as "hold" without a word, and a cut other
	 * than the manifest's would show only in how often the player pushes. */
	bool ValidPush(float chance, std::int64_t target, std::span<const float> starts, std::span<const std::uint8_t> onMap,
		std::string& error) const
	{
		if (!std::isfinite(chance) || chance < 0.f || chance > 1.f) {
			error = "the push chance is not a chance";
			return false;
		}
		const bool anyOpen = std::ranges::any_of(starts, [](float open) { return open > 0.f; });
		if ((target != PushMemory::NONE) != (chance >= pushCut && anyOpen)) {
			error = "the push does not follow from its chance and the manifest's cut";
			return false;
		}
		if (target == PushMemory::NONE) {
			return true;
		}
		if (target < 0 || target >= general::CELLS || onMap[static_cast<std::size_t>(target)] == 0
			|| starts[static_cast<std::size_t>(target)] <= 0.f) {
			error = "the push is at cell " + std::to_string(target) + ", which is no enemy start still uncleared";
			return false;
		}
		return true;
	}

	/* Each class's shares at each horizon are chances over the map that add up to one. */
	static bool ValidShares(std::span<const float> shares, std::span<const std::uint8_t> onMap)
	{
		for (std::size_t row = 0; row + general::CELLS <= shares.size(); row += general::CELLS) {
			double sum = 0.;
			for (std::size_t cell = 0; cell < onMap.size(); ++cell) {
				const float share = shares[row + cell];
				if (!std::isfinite(share) || share < 0.f || (onMap[cell] == 0 && share != 0.f)) {
					return false;
				}
				sum += share;
			}
			if (std::fabs(sum - 1.) > SHARE_SUM_TOLERANCE) {
				return false;
			}
		}
		return true;
	}

	static bool SameShape(const OnnxModel::Output& output, const OnnxModel::Port& wanted, std::string& error)
	{
		if (output.shape != wanted.shape) {
			error = "unexpected " + wanted.name + " output shape";
			return false;
		}
		return true;
	}

	static std::vector<std::string> Names(const std::vector<OnnxModel::Port>& ports)
	{
		std::vector<std::string> names;
		for (const OnnxModel::Port& port : ports) {
			names.push_back(port.name);
		}
		return names;
	}

	/* The pings are the last output of either kind. */
	void TakePings(std::vector<OnnxModel::Output>& outputs, std::span<const std::uint8_t> onMap, Answer& answer) const
	{
		if (!hasPings) {
			return;
		}
		OnnxModel::Output& pings = outputs.back();
		if (pings.shape == ExpectedOutputs().back().shape && general::learned_pings::ValidLogits(pings.floats, onMap)) {
			answer.pingLogits = std::move(pings.floats);
			answer.pingsValid = true;
		}
	}

	OnnxModel network;
	std::int64_t channels = 0;
	std::int64_t classes = 0;
	bool hasPings = false;
	bool pushes = false;
	float pushCut = 0.f;
	int openStarts = -1;  // the channel's place among those the network reads
};

}  // namespace reason8

#endif  // REASON8_GENERAL_NETWORK_H
