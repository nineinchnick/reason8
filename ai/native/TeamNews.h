/* Reason8 team news: what each AI of the library follows about its own team
 * (ArmyAnswers.cpp: the threats that open, the units hurt and lost, the pings
 * it gives), posted where the other AIs of the process in its ally team read
 * it, as players hear of their teammates' fights and see their pings. The
 * army's general (GeneralController.cpp) reads it for the inputs its training
 * builds from every player of the team (reason8/army/sql/general).
 *
 * A teammate that is not an AI of this process posts nothing: its threats,
 * losses and pings are not known. GPL-2.0-or-later. */

#ifndef REASON8_TEAM_NEWS_H
#define REASON8_TEAM_NEWS_H

#include <deque>
#include <map>

namespace reason8::news {

/* News older than this is dropped: the general reads at most the last 90 s. */
constexpr int KEPT_FRAMES = 120 * 30;

struct Threat {
	long id = 0;  // the order of posting, over all news of the board
	int team = -1;
	int frame = 0;  // its first event
	float x = 0.f, z = 0.f;
	/* -1 when the threat opens. Otherwise the id of the news it opened with: an
	 * event the poster learned late (a health drop, at the next snapshot)
	 * happened before the first one it told of, and is the first event now. */
	long opened = -1;
};

struct Hurt {
	enum How { HIT, DAMAGED, LOST };
	long id = 0;
	int team = -1;
	int frame = 0;
	float x = 0.f, z = 0.f;
	How how = HIT;
	int defId = -1;
};

struct Ping {
	long id = 0;
	int team = -1;
	int frame = 0;
	float x = 0.f, z = 0.f;
	bool help = false;  // its label asks for help
};

struct Board {
	int subscribers = 0;
	std::deque<Threat> threats;
	std::deque<Hurt> hurt;
	std::deque<Ping> pings;

	void Post(const Threat& item) { Add(threats, item); }
	void Post(const Hurt& item) { Add(hurt, item); }
	void Post(const Ping& item) { Add(pings, item); }
	/* The id the next news will have: news with a lower one is posted. */
	long Next() const { return next; }

	void Prune(int frame)
	{
		PruneOne(threats, frame);
		PruneOne(hurt, frame);
		PruneOne(pings, frame);
	}

private:
	template <typename T>
	void Add(std::deque<T>& items, T item)
	{
		item.id = next++;
		items.push_back(item);
		Prune(item.frame);
	}

	template <typename T>
	static void PruneOne(std::deque<T>& items, int frame)
	{
		while (!items.empty() && frame - items.front().frame > KEPT_FRAMES) {
			items.pop_front();
		}
	}

	long next = 0;
};

/* The board of an ally team, shared by the AIs of the process. A post keeps
 * the order of the frames it is posted at, not of the frames it is about: a
 * health drop is known a snapshot late. */
inline std::map<int, Board>& Boards()
{
	static std::map<int, Board> boards;
	return boards;
}

inline Board* Subscribers(int allyTeam)
{
	auto& boards = Boards();
	if (boards.empty()) {
		return nullptr;
	}
	const auto found = boards.find(allyTeam);
	return found == boards.end() || found->second.subscribers == 0 ? nullptr : &found->second;
}

inline Board& Of(int allyTeam)
{
	return Boards()[allyTeam];
}

/* Forgets every board, when the process's last AI is released: a next game in
 * the same process starts at frame 0 and must not read this one's news. */
inline void Clear()
{
	Boards().clear();
}

}  // namespace reason8::news

#endif  // REASON8_TEAM_NEWS_H
