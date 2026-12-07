/* Reason8 factory help: whether guarding (assisting) a factory makes sense,
 * as a player judges it, without the engine. GPL-2.0-or-later.
 *
 * More build power on a factory helps only when the factory is the
 * bottleneck: it is building something, and the team has the resources to
 * spend faster than the factory spends them. It does not help while the team
 * stalls on metal or energy, or while the factory builds nothing. The bot
 * guards a factory only then, and ends a guard once it no longer holds
 * (NextOrder.cpp), unless the AI option factory_guard_limits turns these
 * limits off (MayGuardFactory, GuardNotNeeded). Everything here is read
 * cheaply from the engine: a resource's stored amount, storage, income and
 * pull, and the cost and build time of what the factory builds. */

#ifndef REASON8_FACTORY_HELP_H
#define REASON8_FACTORY_HELP_H

namespace reason8 {

/* One resource of the team, as the engine gives it: what is stored, the
 * storage, and the income and pull (what the team's builders and factories
 * ask for) per second. */
struct Stock {
	float current = 0.f;
	float storage = 0.f;
	float income = 0.f;
	float pull = 0.f;
};

/* A resource is nearly gone below this share of its storage: BARb's own
 * "empty" (its economy script's isMetalEmpty and isEnergyEmpty). */
constexpr float NEARLY_GONE_SHARE = 0.2f;
/* A factory's helper must not empty a store within this long: BARb assists
 * a factory when its resources last 8 to 10 s with the helper's draw added
 * (CEconomyManager::CheckMobileAssistRequired). */
constexpr float HELP_SECONDS = 10.f;
/* A running guard is checked this often, and ends when two checks in a row
 * find that guarding no longer makes sense. */
constexpr int HELP_CHECK_FRAMES = 3 * 30;
/* A factory whose guard ended because it was no longer the bottleneck is no
 * target for a guard for this long: 30 s, as an order that ended at once is
 * held back, so that a team whose economy dips and recovers does not start
 * and end guards on it every few seconds. */
constexpr int HELP_REST_FRAMES = 30 * 30;

/* The team stalls on a resource: it is nearly gone and the team pulls more
 * of it than it earns, so builders and factories already wait for it. */
inline bool Stalls(const Stock& stock)
{
	return stock.current < NEARLY_GONE_SHARE * stock.storage && stock.pull > stock.income;
}

/* The store still holds something after HELP_SECONDS of the team's pull with
 * `extra` per second more: it can spend faster than it does now. */
inline bool Lasts(const Stock& stock, float extra)
{
	return stock.current + (stock.income - stock.pull - extra) * HELP_SECONDS > 0.f;
}

/* What a helper of `buildPower` spends per second on a unit of `cost` and
 * `buildTime` (a builder of build power W builds a build time of B in B / W
 * seconds). */
inline float HelperDraw(float cost, float buildTime, float buildPower)
{
	return buildTime > 0.f ? cost * buildPower / buildTime : 0.f;
}

/* What a factory builds, when it builds something. */
struct Buildee {
	bool building = false;
	float metal = 0.f;      // its cost
	float energy = 0.f;
	float buildTime = 0.f;
};

/* Whether a helper of `buildPower` should guard the factory: it builds
 * something, the team stalls on neither resource, and both last with the
 * helper's draw added. A helper that guards it already (`guarding`) goes on
 * until the factory builds nothing or the team stalls: its draw is meant to
 * spend the stores down, and ending it as soon as they would not last 10 s
 * more would start and end guards over and over. */
inline bool FactoryNeedsHelp(const Buildee& buildee, const Stock& metal, const Stock& energy, float buildPower,
	bool guarding)
{
	if (!buildee.building || Stalls(metal) || Stalls(energy)) {
		return false;
	}
	return guarding
		|| (Lasts(metal, HelperDraw(buildee.metal, buildee.buildTime, buildPower))
			&& Lasts(energy, HelperDraw(buildee.energy, buildee.buildTime, buildPower)));
}

/* Whether a helper may guard the team's factory at `frame`. With the guard
 * limits (`limits`, the AI option factory_guard_limits, on unless turned
 * off) only when no rest holds the factory (`restsUntil`: a guard of it
 * ended not needed until HELP_REST_FRAMES before then) and it is the
 * bottleneck (`needsHelp()`, FactoryNeedsHelp, asked only then: it reads the
 * engine); without them whenever the policy chooses it. */
template <typename NeedsHelp>
bool MayGuardFactory(bool limits, int frame, int restsUntil, NeedsHelp needsHelp)
{
	return !limits || (frame >= restsUntil && needsHelp());
}

/* Whether a running guard, given at `givenFrame`, ends not needed at `frame`
 * (a second of the game). With the guard limits it is checked every
 * HELP_CHECK_FRAMES once it has lasted that long, `notNeeded` counting the
 * checks in a row at which the factory did not need help (`needsHelp()`),
 * and ends at the second: not in the moment between two of the factory's
 * units, nor for one second's income. Without them it never does. */
template <typename NeedsHelp>
bool GuardNotNeeded(bool limits, int frame, int givenFrame, int& notNeeded, NeedsHelp needsHelp)
{
	if (!limits || frame % HELP_CHECK_FRAMES != 0 || frame - givenFrame < HELP_CHECK_FRAMES) {
		return false;
	}
	notNeeded = needsHelp() ? 0 : notNeeded + 1;
	return notNeeded >= 2;
}

}  // namespace reason8

#endif  // REASON8_FACTORY_HELP_H
