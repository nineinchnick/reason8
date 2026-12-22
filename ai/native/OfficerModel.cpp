/* GPL-2.0-or-later. */
#include "OfficerModel.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace reason8 {
namespace {

const std::vector<std::string> inputNames{"units", "center", "goal", "precise", "draw"};
const std::vector<std::string> outputNames{
	"timing", "command", "shift", "selection", "offset", "log_scale", "correction", "movement", "damage", "death", "chosen",
};

bool Finite(const std::vector<float>& values)
{
	return std::ranges::all_of(values, [](float value) { return std::isfinite(value); });
}

}  // namespace

bool OfficerModel::Load(const std::string& path, std::string& error)
{
	OnnxModel candidate;
	if (!candidate.Load(path, error)) {
		return false;
	}
	const auto inputs = candidate.InputNames();
	const auto outputs = candidate.OutputNames();
	if (inputs != inputNames || !std::ranges::is_permutation(outputs, outputNames)) {
		error = "unexpected officer tensors in " + path;
		return false;
	}
	graph = std::move(candidate);
	return true;
}

bool OfficerModel::Predict(const OfficerInputs& inputs, float draw, OfficerPrediction& prediction, std::string& error) const
{
	if (!(draw >= 0.f && draw < 1.f)) {
		error = "expected a timing draw in [0, 1)";
		return false;
	}
	constexpr float cell = OfficerInputs::cellSize;
	const auto count = static_cast<std::int64_t>(inputs.units.size() / OfficerInputs::features);
	const std::vector<float> center{inputs.center.x / cell, inputs.center.z / cell};
	const std::vector<float> goal{inputs.goal.x / cell, inputs.goal.z / cell};
	const std::vector<std::uint8_t> precise{inputs.precise};
	if (count == 0 || inputs.units.size() % OfficerInputs::features != 0
		|| !Finite(inputs.units) || !Finite(center) || !Finite(goal)) {
		error = "empty, incomplete or nonfinite officer assignment";
		return false;
	}
	const std::vector<float> sample{draw};
	const std::vector<OnnxModel::Input> tensors{
		OnnxModel::Tensor("units", inputs.units, {count, OfficerInputs::features}),
		OnnxModel::Tensor("center", center, {1, 2}),
		OnnxModel::Tensor("goal", goal, {1, 2}),
		OnnxModel::Bools("precise", precise, {1, 1}),
		OnnxModel::Tensor("draw", sample, {1}),
	};
	std::vector<std::vector<float>> outputs;
	std::vector<std::vector<std::int64_t>> shapes;
	if (!graph.Run(tensors, outputNames, outputs, error, &shapes)) {
		return false;
	}
	const std::vector<std::vector<std::int64_t>> expected{
		{1, 5}, {1, 4}, {1}, {count}, {1, 2}, {1, 2}, {count, 2}, {count, 2}, {count}, {count}, {1},
	};
	if (shapes != expected || !std::ranges::all_of(outputs, Finite)) {
		error = "invalid officer output shape or nonfinite score";
		return false;
	}
	std::ranges::copy(outputs[0], prediction.timing.begin());
	const float chosen = outputs.back()[0];
	if (chosen < 0 || chosen >= prediction.timing.size() || std::floor(chosen) != chosen) {
		error = "invalid sampled officer timing";
		return false;
	}
	prediction.chosen = static_cast<OfficerTiming>(static_cast<int>(chosen));
	std::ranges::copy(outputs[1], prediction.command.begin());
	prediction.shift = outputs[2][0];
	prediction.destination = {inputs.center.x + outputs[4][0] * cell, inputs.center.z + outputs[4][1] * cell};
	prediction.logScale = {outputs[5][0], outputs[5][1]};
	prediction.members.clear();
	prediction.members.reserve(count);
	for (std::int64_t i = 0; i < count; ++i) {
		prediction.members.push_back({
			.selection = outputs[3][i],
			.destination = {prediction.destination.x + outputs[6][2 * i] * cell,
				prediction.destination.z + outputs[6][2 * i + 1] * cell},
			.displacement = {outputs[7][2 * i] * 100, outputs[7][2 * i + 1] * 100},
			.damage = outputs[8][i],
			.death = outputs[9][i],
		});
	}
	return true;
}

}  // namespace reason8
