/* One player's follow-up scores, before command legality and dispatch. GPL-2.0-or-later. */
#ifndef REASON8_OFFICER_MODEL_H
#define REASON8_OFFICER_MODEL_H

#include "OfficerInputs.h"
#include "OnnxModel.h"

#include <array>
#include <string>
#include <vector>

namespace reason8 {

enum class OfficerTiming { Keep, Step, Redirect, Resume, Yield };
enum class OfficerCommand { Move, Fight, Stop, Other };

struct OfficerPrediction {
	std::array<float, 5> timing{};
	OfficerTiming chosen = OfficerTiming::Keep;
	std::array<float, 4> command{};
	float shift = 0;
	OfficerPoint destination;
	OfficerPoint logScale;
	struct Member {
		float selection;
		OfficerPoint destination;
		OfficerPoint displacement;
		float damage;
		float death;
	};
	std::vector<Member> members;
};

class OfficerModel {
public:
	bool Load(const std::string& path, std::string& error);
	bool Predict(const OfficerInputs& inputs, float draw, OfficerPrediction& prediction, std::string& error) const;

private:
	OnnxModel graph;
};

}  // namespace reason8

#endif  // REASON8_OFFICER_MODEL_H
