/* Reason8 sharing, the part that reads the game: who of the team holds a
 * second-tier builder or builds a second-tier factory, the gift of a builder
 * and the payment for one through the engine, and the tech role of a side
 * without a teammate in its tech seat. The rule is Sharing.h (ADR 0021); the
 * AI option `share_builders` (on by default) turns all of it off. Its lines
 * in the engine log have the prefix
 * "Reason8 sharing: team <id>: ". GPL-2.0-or-later. */

#ifndef REASON8_SHARING_LIVE_H
#define REASON8_SHARING_LIVE_H

#include <functional>
#include <memory>
#include <string>

namespace circuit {
class CCircuitAI;
}

namespace reason8 {

class DyingUnits;

class Sharer {
public:
	virtual ~Sharer() = default;
	/* A start position of the AI's map and its role, from the script's table. */
	virtual void Seat(const std::string& position, float x, float z, const std::string& role) = 0;
	/* Where the AI started, once the script knows. */
	virtual void Started(float x, float z) = 0;
	/* Called on every frame of the AI. */
	virtual void Update(int frame) = 0;
	/* A unit of the AI's was created by `builderId` (-1 for none: a gift). */
	virtual void UnitCreated(int unitId, int builderId) = 0;
	/* Forget an unsent gift when the player loses the unit. */
	virtual void UnitLost(int unitId) = 0;
};

/* The sharing of an AI. `takeRole` is called when the AI takes the tech role
 * of its side, with the tech seat's position and role for the model's
 * inputs. `dyingUnits`, the team's units it was told were destroyed, must
 * outlive the sharer. */
std::unique_ptr<Sharer> StartSharing(circuit::CCircuitAI* circuit, const DyingUnits& dyingUnits,
	std::function<void(const std::string& position, const std::string& role)> takeRole);

}  // namespace reason8

#endif  // REASON8_SHARING_LIVE_H
