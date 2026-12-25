/* Reason8 army general: the general's network, from its ONNX file to the checked answer
 * the controller plays. GPL-2.0-or-later. */

#ifndef REASON8_GENERAL_NETWORK_H
#define REASON8_GENERAL_NETWORK_H

#include "GeneralInputs.h"
#include "GeneralPings.h"
#include "OnnxModel.h"

#include "json/json.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace reason8 {

class GeneralNetwork {
public:
	static constexpr int HORIZONS = 3;

	struct Answer {
		std::vector<float> logShares;  // of every placed class, horizon and cell
		std::vector<float> pingLogits;
		bool pingsValid = false;
	};

	/* The graph `manifest` names in `folder`, for the channels, the classes and the pings
	 * it lists; false with `error` when it cannot be loaded. */
	bool Load(const std::string& folder, const Json::Value& manifest, std::string& error)
	{
		channels = 0;
		for (const char* group : {"cells", "static", "global"}) {
			channels += manifest["channels"][group].size();
		}
		classes = manifest["classes"].size();
		hasPings = manifest.isMember("pings");
		return network.Load(folder + "/" + manifest["general"]["file"].asString(), error);
	}

	/* The network's log shares, and ping logits when the manifest includes learned
	 * pings. Placement failure returns false with `error`; an invalid optional ping
	 * output leaves `pingsValid` false without aborting valid placement. */
	bool Run(const std::vector<float>& inputs, const std::vector<std::uint8_t>& onMap, Answer& answer, std::string& error) const
	{
		answer = {};
		std::vector<std::vector<float>> outputs;
		std::vector<std::vector<std::int64_t>> outputShapes;
		const std::vector<std::int64_t> expectedShape = {1, classes, HORIZONS, general::CELLS};
		const std::vector<std::string> outputNames =
			hasPings ? std::vector<std::string>{"log_shares", "ping_logits"} : std::vector<std::string>{"log_shares"};
		if (!network.Run({OnnxModel::Tensor("inputs", inputs, {1, channels, general::SIDE, general::SIDE}),
							 OnnxModel::Bools("on_map", onMap, {1, general::CELLS})},
				outputNames, outputs, error, &outputShapes)
			|| outputShapes[0] != expectedShape
			|| outputs[0].size() != static_cast<std::size_t>(classes * HORIZONS * general::CELLS)) {
			if (error.empty()) {
				error = "unexpected log_shares output shape";
			}
			return false;
		}
		if (!general::ValidLogShares(outputs[0], onMap)) {
			error = "invalid log_shares values for the map";
			return false;
		}
		if (hasPings) {
			const std::vector<std::int64_t> expectedPingShape = {1, general::learned_pings::KINDS, general::CELLS};
			if (outputShapes.size() >= 2 && outputShapes[1] == expectedPingShape
				&& general::learned_pings::ValidLogits(outputs[1], onMap)) {
				answer.pingLogits = std::move(outputs[1]);
				answer.pingsValid = true;
			}
		}
		answer.logShares = std::move(outputs[0]);
		return true;
	}

private:
	OnnxModel network;
	std::int64_t channels = 0;
	std::int64_t classes = 0;
	bool hasPings = false;
};

}  // namespace reason8

#endif  // REASON8_GENERAL_NETWORK_H
