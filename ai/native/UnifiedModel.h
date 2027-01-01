/* Reason8 unified player: the player network and its answers (ADR 0006, ADR 0008).
 * The graph runs on one thread through ONNX Runtime (OnnxModel.h). Knows nothing of
 * the engine. GPL-2.0-or-later. */

#ifndef REASON8_UNIFIED_MODEL_H
#define REASON8_UNIFIED_MODEL_H

#include "ControlSetup.h"
#include "OnnxModel.h"
#include "Sha256.h"
#include "UnifiedContract.h"
#include "UnifiedManifest.h"

#include "json/json.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace reason8::unified {

class UnifiedModel {
public:
	/* Reads the manifest at `path` and the graph it names. A graph whose bytes are not
	 * the ones the manifest was written for is refused. */
	bool Load(const std::string& path, std::string& error)
	{
		Json::Value document;
		if (!ReadJson(path, document, error) || !ManifestReader(document, manifest, error).Read()) {
			return false;
		}
		const std::size_t slash = path.find_last_of("/\\");
		const std::string graphPath = (slash == std::string::npos ? "" : path.substr(0, slash + 1)) + manifest.onnxFile;
		std::vector<char> graph;
		if (!OnnxModel::Read(graphPath, graph, error)) {
			return false;
		}
		Sha256 hash;
		hash.Add(reinterpret_cast<const unsigned char*>(graph.data()), graph.size());
		if (const std::string found = hash.Hex(); found != manifest.onnxSha256) {
			error = graphPath + " has the SHA-256 " + found + ", its manifest names " + manifest.onnxSha256;
			return false;
		}
		// The first run also takes the runtime's one-time work out of the game's first decision.
		Outputs outputs;
		return graphRunner.Load(graph, graphPath, error) && Run(Inputs(), outputs, error);
	}

	const Manifest& Contract() const { return manifest; }

	/* One pass of the network; false with `error` when it fails or an answer has
	 * another size than the manifest says or is not finite. */
	bool Run(const Inputs& inputs, Outputs& outputs, std::string& error) const
	{
		const std::vector<std::int64_t> chosenSeed = {inputs.chosenSeed};
		const std::vector<std::int64_t> chosenAction = {inputs.chosenAction};
		const std::vector<std::int64_t> chosenBuilt = {inputs.chosenBuilt};
		const std::vector<OnnxModel::Input> tensors = {
			OnnxModel::Tensor("global_x", inputs.globals, {1, GLOBAL_FEATURES}),
			OnnxModel::Tensor("minimap", inputs.minimap, {1, GRID, GRID, MINIMAP_CHANNELS}),
			OnnxModel::Tensor("vp_grid", inputs.vpGrid, {1, VP_GRID, VP_GRID, VP_CHANNELS}),
			OnnxModel::Tensor("mem", inputs.memory, {1, MEMORY_STEPS, MEMORY_FEATURES}),
			OnnxModel::Tensor("own_feat", inputs.ownFeatures, {1, OWN_SLOTS, OWN_FEATURES}),
			OnnxModel::Tensor("own_def", inputs.ownDefs, {1, OWN_SLOTS}),
			OnnxModel::Tensor("tgt_feat", inputs.targetFeatures, {1, TARGET_SLOTS, TARGET_FEATURES}),
			OnnxModel::Tensor("tgt_def", inputs.targetDefs, {1, TARGET_SLOTS}),
			OnnxModel::Tensor("chosen_seed", chosenSeed, {1}),
			OnnxModel::Tensor("chosen_sel", inputs.chosenSelection, {1, OWN_SLOTS}),
			OnnxModel::Tensor("chosen_act", chosenAction, {1}),
			OnnxModel::Tensor("chosen_built", chosenBuilt, {1}),
		};
		struct Answer {
			const char* name;
			std::vector<float> Outputs::*values;
			std::size_t size;
		};
		const std::size_t defs = manifest.unitDefs.size();
		const Answer answers[] = {
			{"delay_logits", &Outputs::delay, manifest.delayEdges.size() + 1},
			{"cam_jump_logit", &Outputs::cameraJump, 1},
			{"cam_cell_logits", &Outputs::cameraCell, GRID * GRID},
			{"cam_dist_logits", &Outputs::cameraDistance, manifest.distanceEdges.size() + 1},
			{"keep_sel_logit", &Outputs::keepSelection, 1},
			{"seed_logits", &Outputs::seed, OWN_SLOTS},
			{"sel_logits", &Outputs::selection, OWN_SLOTS},
			{"act_logits", &Outputs::action, ACTION_KINDS},
			{"shift_logit", &Outputs::shift, 1},
			{"built_logits", &Outputs::built, defs},
			{"tbldg_logits", &Outputs::targetBuilding, defs},
			{"pt1", &Outputs::point, 2},
			{"pt2", &Outputs::secondPoint, 2},
			{"log_r", &Outputs::logRadius, 1},
			{"tgt_logits", &Outputs::target, TARGET_SLOTS},
			{"pt1_grid_logits", &Outputs::pointGrid, VP_CELLS},
			{"pt1_cell_off", &Outputs::pointOffset, VP_OFF_VALUES},
		};
		std::vector<std::string> names;
		for (const Answer& answer : answers) {
			names.emplace_back(answer.name);
		}
		std::vector<std::vector<float>> values;
		if (!graphRunner.Run(tensors, names, values, error)) {
			return false;
		}
		for (std::size_t index = 0; index < std::size(answers); ++index) {
			const Answer& answer = answers[index];
			if (values[index].size() != answer.size) {
				error = std::string("the unified player's ") + answer.name + " has " + std::to_string(values[index].size())
					+ " values, not " + std::to_string(answer.size);
				return false;
			}
			if (!std::ranges::all_of(values[index], [](float value) { return std::isfinite(value); })) {
				error = std::string("the unified player's ") + answer.name + " holds no finite number";
				return false;
			}
			outputs.*answer.values = std::move(values[index]);
		}
		return true;
	}

private:
	Manifest manifest;
	OnnxModel graphRunner;
};

}  // namespace reason8::unified

#endif  // REASON8_UNIFIED_MODEL_H
