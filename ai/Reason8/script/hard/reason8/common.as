/*
 * Reason8: what the scripts of the Reason8 AI share: splitting the tables that
 * reason8/bot/build.py generates, BARb's task types by name, the unit to build
 * for an order, and the game's metal spots.
 *
 * Lines of the reaction delays, the state log and the units ordered are logged
 * with the prefix "Reason8 bot:" (Log); those of the model's orders with
 * "Reason8 next order:" (next_order.as).
 */

#include "../../define.as"
#include "../../unit.as"
#include "../../task.as"


namespace Reason8 {

// The parts of `text` between the separators.
array<string> Split(const string& in text, const string& in separator)
{
	array<string> parts;
	if (text.length() == 0)
		return parts;
	uint start = 0;
	while (true) {
		const int found = text.findFirst(separator, start);
		if (found < 0) {
			parts.insertLast(text.substr(start));
			return parts;
		}
		parts.insertLast(text.substr(start, uint(found) - start));
		start = uint(found) + separator.length();
	}
	return parts;
}

Task::BuildType TaskType(const string& in name)
{
	if (name == "MEX") return Task::BuildType::MEX;
	if (name == "FACTORY") return Task::BuildType::FACTORY;
	if (name == "NANO") return Task::BuildType::NANO;
	if (name == "STORE") return Task::BuildType::STORE;
	if (name == "DEFENCE") return Task::BuildType::DEFENCE;
	if (name == "RADAR") return Task::BuildType::RADAR;
	if (name == "SONAR") return Task::BuildType::SONAR;
	if (name == "CONVERT") return Task::BuildType::CONVERT;
	return Task::BuildType::ENERGY;
}

void Log(const string& in message)
{
	AiLog("Reason8 bot: team " + ai.teamId + ": " + message);
}

/*
 * The unit to build, or null when the game does not have it or BARb's limit
 * for it is reached. BARb's configs hold a unit back until a given time
 * ("since" in behaviour.json); the model is allowed to order it earlier.
 */
CCircuitDef@ GetOrderedDef(const string& in unitName)
{
	CCircuitDef@ buildDef = ai.GetCircuitDef(unitName);
	if (buildDef is null) {
		Log("unknown unit '" + unitName + "'");
		return null;
	}
	if (buildDef.sinceFrame > ai.frame) {
		Log("lifting BARb's timer on " + unitName + " (was " + (buildDef.sinceFrame / SECOND) + " s)");
		buildDef.sinceFrame = 0;
	}
	if (!buildDef.IsAvailable(ai.frame)) {
		Log(unitName + " is not available (BARb's limit reached, or disabled)");
		return null;
	}
	return buildDef;
}

array<int> takenSpots;  // metal spots the model's orders have taken

/*
 * The game's metal spot nearest to (x, z) that no order has taken yet,
 * or -1. BAR publishes its spots as game rules (mex_count, mex_x1, mex_z1, ...),
 * and BARb reads them in that order, so spot i of the game is BARb's spot i - 1.
 */
int NearestSpot(float x, float z, AIFloat3& out position)
{
	const int count = int(ai.GetGameRulesParam("mex_count", -1.f));
	int best = -1;
	float bestDistance = 0.f;
	for (int i = 1; i <= count; ++i) {
		if (takenSpots.find(i - 1) >= 0)
			continue;
		const float spotX = ai.GetGameRulesParam("mex_x" + i, 0.f);
		const float spotZ = ai.GetGameRulesParam("mex_z" + i, 0.f);
		const float distance = (spotX - x) * (spotX - x) + (spotZ - z) * (spotZ - z);
		if (best < 0 || distance < bestDistance) {
			best = i - 1;
			bestDistance = distance;
			position = AIFloat3(spotX, ai.GetGameRulesParam("mex_y" + i, 0.f), spotZ);
		}
	}
	return best;
}

}  // namespace Reason8
