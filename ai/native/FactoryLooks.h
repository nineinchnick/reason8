/* Reason8 looks at running factories: when the player looks again at a factory
 * that builds its queue over and over and never goes idle. The frames are those
 * the policy learned to answer at (reason8/context/factory_state.py,
 * IDLE_START_OFFSET and IDLE_INTERVAL). GPL-2.0-or-later. */

#ifndef REASON8_FACTORY_LOOKS_H
#define REASON8_FACTORY_LOOKS_H

#include <map>
#include <vector>

namespace reason8 {

/* The first look comes this long after the player's last visit, 15 s, and the
 * others this long after the one before, 30 s, while the player leaves the
 * factory alone. */
constexpr int FIRST_LOOK_FRAMES = 15 * 30;
constexpr int NEXT_LOOK_FRAMES = 30 * 30;

class FactoryLooks {
public:
	/* The player gave the factory orders or switched its repeat. */
	void Visited(int factoryId, int frame) { looks[factoryId] = {.next = frame + FIRST_LOOK_FRAMES, .onTheirWay = true}; }

	/* The governor can hold the commands of a visit for a while (`held`). The
	 * visit counts from the frame they reach the factory, as a player's does. */
	template <typename Held>
	void Follow(int frame, Held held)
	{
		for (auto& [factoryId, look] : looks) {
			if (!look.onTheirWay) {
				continue;
			}
			look.onTheirWay = held(factoryId);
			if (look.onTheirWay) {
				look.next = frame + 1 + FIRST_LOOK_FRAMES;
			}
		}
	}

	/* The factories to look at now, by id. Each is looked at again
	 * NEXT_LOOK_FRAMES later unless the look visits it. */
	std::vector<int> Due(int frame)
	{
		std::vector<int> due;
		for (auto& [factoryId, look] : looks) {
			if (frame >= look.next) {
				due.push_back(factoryId);
				look.next = frame + NEXT_LOOK_FRAMES;
			}
		}
		return due;
	}

	void Forget(int factoryId) { looks.erase(factoryId); }

private:
	struct Look {
		int next = 0;
		bool onTheirWay = false;
	};
	std::map<int, Look> looks;  // ordered, so that the looks of one frame come in the same order everywhere
};

}  // namespace reason8

#endif  // REASON8_FACTORY_LOOKS_H
