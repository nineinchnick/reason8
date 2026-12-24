/* Reason8 sharing: the bot shares second-tier builders with its team and pays
 * for them, as players do (ADR 0021). GPL-2.0-or-later.
 *
 *   - Giving: a team with a second-tier factory gives one builder to each
 *     teammate that has none and does not tech itself, or paid before its own
 *     factory was finished (NextToServe): the first ones it makes. It keeps a
 *     later one (Gives). A teammate whose given builder died gets another
 *     (GivenUnits).
 *   - Paying: a team without a second-tier builder sends a teammate that
 *     started a second-tier factory the price of the builder that factory
 *     makes, once, when it holds enough (PayTo, Payment). The price is the
 *     game's, read when the bot plays: the functions that need it take it
 *     as an argument. The giver learns who paid from the bots of its side
 *     (SideBoard) and, for other teammates, from the engine's counters of
 *     a second (Payers), and serves those first.
 *   - The tech role: when no teammate starts in the side's tech seat, the bot
 *     that starts nearest to it takes the role (TechRoleTaker), decided once
 *     for the bots of a side (SideBoard).
 *
 * The choice of the next teammate (Teammate, NextToServe) and the gifts on
 * their way (SideBoard::ReserveGift) do not depend on what is given; the
 * rest is the rule of second-tier builders.
 *
 * The numbers are players' (docs/research/sharing-second-tier-builders.md).
 * Nothing here needs the engine: SharingLive.cpp reads the game, and
 * test_sharing.cpp tests the rest. */

#ifndef REASON8_SHARING_H
#define REASON8_SHARING_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace reason8 {

namespace sharing {

constexpr int SECOND = 30;

/* What a team pays for its builder has no constant: it is the builder's
 * price, the metal the game's unit definition says it costs, which differs
 * by faction and factory and changes with the game's versions. Players who
 * pay send a median of 448 metal within two minutes of the gift (quartiles
 * 388 and 552), about that price. */

/* The metal a team keeps when it pays: players hold a median of 648 just
 * before they pay and keep a median of 204. */
constexpr float KEPT_METAL = 200.f;
/* Metal a teammate sent and the giver received in one second counts as a
 * payment from this share of the price: a quarter of players' payments are
 * below 0.70 of their median, and what teams send each other at other times
 * has a median of 0.43 of it. Those shares are of what players pay, about a
 * builder's price; whether other transfers shrink with a cheaper builder is
 * not measured, so under a cheap one more of them count as payments. The
 * game's share of a full storage moves far less in a second. */
constexpr float SEEN_FROM = 0.45f;
/* The giver keeps the first builder it makes from this one on: among players
 * the first builder kept is the fifth or sixth made, and the first one made
 * is given away in 71% of cases. */
constexpr int OWN_BUILDER_AT = 5;
/* The bots of a side decide who takes the tech role this long after the
 * start, when all of them know where they started, or at the latest
 * ROLE_LATEST with those that do. Players start their second-tier factory at
 * a median of 3.9 minutes, long after either. */
constexpr int ROLE_AFTER = 5 * SECOND;
constexpr int ROLE_LATEST = 30 * SECOND;
/* A payment arrives about a second after the command: a payee's room is
 * held for the payment of one bot this long, so that two bots of a process
 * do not send into the same room. */
constexpr int PAYMENT_LANDS = 3 * SECOND;
/* A gift the game has not carried out this long after the command was
 * refused (the receiver's unit limit, a team without a player), and that
 * teammate is not tried again for RETRY_AFTER; the same for a payment. The
 * command takes about a second to arrive. */
constexpr int GIFT_WITHIN = 5 * SECOND;
constexpr int RETRY_AFTER = 60 * SECOND;
/* After this many gifts in a row that the game did not carry out, each to
 * another teammate, the bot stops giving: the game does not allow it (a
 * game without unit sharing), and every try stops the builder. */
constexpr int GIVE_UP_AFTER = 3;
/* A payment has left when at least this share of it left the payer in one
 * second (HasLeft): the engine cuts a payment to what the payer still holds,
 * and the game may cut it to what the receiver has room for. */
constexpr float LEFT_AT_LEAST = 0.5f;

/* A start position of the map and its role (front, tech, air, sea, or
 * front/tech), from the build's table. */
struct Seat {
	std::string position;
	float x = 0.f;
	float z = 0.f;
	std::string role;
};

/* Where a team started. */
struct Start {
	int team = -1;
	float x = 0.f;
	float z = 0.f;
};

inline float Distance(float x, float z, float otherX, float otherZ)
{
	return std::hypot(x - otherX, z - otherZ);
}

/* The index of the seat nearest to a point, -1 without seats: the seat of a
 * team that started there, as the script chooses the bot's own. */
inline int NearestSeat(const std::vector<Seat>& seats, float x, float z)
{
	int nearest = -1;
	float least = std::numeric_limits<float>::infinity();
	for (size_t index = 0; index < seats.size(); ++index) {
		const float distance = Distance(seats[index].x, seats[index].z, x, z);
		if (distance < least) {
			least = distance;
			nearest = static_cast<int>(index);
		}
	}
	return nearest;
}

/* Whether a role is a back seat, served first: players give to the air seat
 * and the second tech seat before the lanes. */
inline bool IsBackSeat(const std::string& role)
{
	return role == "air" || role == "tech" || role == "front/tech";
}

/* The index of the side's tech seat: the seat of role "tech" nearest to the
 * middle of where the side's teams started; -1 when the map has none. */
inline int TechSeat(const std::vector<Seat>& seats, const std::vector<Start>& side)
{
	if (side.empty()) {
		return -1;
	}
	float middleX = 0.f;
	float middleZ = 0.f;
	for (const Start& start : side) {
		middleX += start.x / static_cast<float>(side.size());
		middleZ += start.z / static_cast<float>(side.size());
	}
	int found = -1;
	float least = std::numeric_limits<float>::infinity();
	for (size_t index = 0; index < seats.size(); ++index) {
		const float distance = Distance(seats[index].x, seats[index].z, middleX, middleZ);
		if (seats[index].role == "tech" && distance < least) {
			least = distance;
			found = static_cast<int>(index);
		}
	}
	return found;
}

/* The bot that takes the tech role of its side, -1 for none: when no team of
 * the side (`side`, bots and others) started nearest to the side's tech seat
 * `techSeat`, the bot (`bots`, among `side`) that started nearest to it, the
 * lower team of two as near. */
inline int TechRoleTaker(const std::vector<Seat>& seats, int techSeat, const std::vector<Start>& side, const std::vector<int>& bots)
{
	if (techSeat < 0 || techSeat >= static_cast<int>(seats.size())) {
		return -1;
	}
	for (const Start& start : side) {
		if (NearestSeat(seats, start.x, start.z) == techSeat) {
			return -1;  // a teammate sits there: it techs, or the team waits for a gift
		}
	}
	int taker = -1;
	float least = std::numeric_limits<float>::infinity();
	for (const Start& start : side) {
		bool isBot = false;
		for (int bot : bots) {
			isBot = isBot || bot == start.team;
		}
		const float distance = Distance(seats[techSeat].x, seats[techSeat].z, start.x, start.z);
		if (isBot && (distance < least || (distance == least && start.team < taker))) {
			least = distance;
			taker = start.team;
		}
	}
	return taker;
}

/* A teammate, as the giver of a kind of unit sees it (of second-tier
 * builders: it holds one, has a second-tier factory, or is building one). */
struct Teammate {
	int team = -1;
	bool backSeat = false;  // IsBackSeat of its seat's role
	float distance = 0.f;   // from the giver's start to its start
	bool paid = false;         // it sent the giver a payment
	bool holdsOne = false;     // it holds a unit of the kind, whoever gave it
	bool makesOwn = false;     // it can make units of the kind itself
	bool preparesOwn = false;  // it is building what will make them
	bool served = false;       // the giver gave it one that lives, or tried lately
	bool replaces = false;     // the giver gave it one before, which died
};

/* The teammate to give the next unit of a kind to, -1 when none waits: one
 * that holds none, does not make its own and was not served; among those
 * the ones that paid first, then the ones the giver has given none yet, then
 * the back seats, then the nearest, the lower team of two as near.
 *
 * One that is preparing to make its own waits for none, unless it paid:
 * nothing returns its metal, and its own first unit is minutes away. */
inline int NextToServe(const std::vector<Teammate>& teammates)
{
	const Teammate* next = nullptr;
	for (const Teammate& teammate : teammates) {
		const bool helpsItself = teammate.makesOwn || (teammate.preparesOwn && !teammate.paid);
		if (teammate.holdsOne || helpsItself || teammate.served) {
			continue;
		}
		bool sooner = next == nullptr;
		if (!sooner && teammate.paid != next->paid) {
			sooner = teammate.paid;
		} else if (!sooner && teammate.replaces != next->replaces) {
			sooner = next->replaces;
		} else if (!sooner && teammate.backSeat != next->backSeat) {
			sooner = teammate.backSeat;
		} else if (!sooner && teammate.distance != next->distance) {
			sooner = teammate.distance < next->distance;
		} else if (!sooner) {
			sooner = teammate.team < next->team;
		}
		if (sooner) {
			next = &teammate;
		}
	}
	return next == nullptr ? -1 : next->team;
}

/* A unit by its id and its type: the engine uses the ids of dead units again
 * once it runs out of others. */
struct TypedUnit {
	int id = -1;
	int type = -1;
};

/* The units a giver gave its teammates, one at a time to each, and when it
 * may give a teammate another because the last one died.
 *
 * A teammate that keeps losing them must not take every unit the giver
 * makes, nor go without for the rest of the game. So the wait after a loss is
 * RETRY_AFTER and doubles with each further one: a unit lost right away each
 * time costs the giver six in a game of 45 minutes. A first replacement
 * hardly waits: a giver takes longer than that to make its next unit. */
class GivenUnits {
public:
	void Given(int receiver, TypedUnit unit) { gifts[receiver].unit = unit; }

	/* The teammates whose unit died since the last call, by `lives`, which
	 * says whether the side still has a unit of that id and type. Call it
	 * every second or so: a later unit of the same type can get the id. */
	template <typename Lives>
	std::vector<int> TakeLosses(int frame, Lives lives)
	{
		std::vector<int> receivers;
		for (auto& [receiver, gift] : gifts) {
			if (gift.unit.id < 0 || lives(gift.unit)) {
				continue;
			}
			gift.unit = TypedUnit();
			gift.nextFrom = frame + gift.wait;
			gift.wait = std::min(gift.wait * 2, LONGEST_WAIT);
			receivers.push_back(receiver);
		}
		return receivers;
	}

	/* Whether the teammate has had its unit: it lives, or died too lately. */
	bool Served(int receiver, int frame) const
	{
		const auto gift = gifts.find(receiver);
		return gift != gifts.end() && (gift->second.unit.id >= 0 || frame < gift->second.nextFrom);
	}

	/* Whether the next unit for the teammate replaces one that died. */
	bool Replaces(int receiver) const
	{
		const auto gift = gifts.find(receiver);
		return gift != gifts.end() && gift->second.unit.id < 0;
	}

private:
	/* Longer than a game; a bound only so that doubling cannot overflow. */
	static constexpr int LONGEST_WAIT = 256 * RETRY_AFTER;

	struct Gift {
		TypedUnit unit;  // none once it died
		int nextFrom = 0;
		int wait = RETRY_AFTER;  // after the next loss
	};
	std::map<int, Gift> gifts;  // by receiver
};

/* Whether the giver gives away the builder it just made, the `made`-th of
 * its factories (1 for the first), while it holds `held` others and a
 * teammate waits or not: every one while someone waits, but the first it
 * makes from OWN_BUILDER_AT on when it holds none. */
inline bool Gives(int made, int held, bool someoneWaits)
{
	if (!someoneWaits) {
		return false;
	}
	return held > 0 || made < OWN_BUILDER_AT;
}

/* A teammate that started a second-tier factory, as a payer sees it. */
struct Payee {
	int team = -1;
	bool techSeat = false;  // its seat's role is "tech"
	float distance = 0.f;   // from the payer's start to its start
};

/* The teammate to pay, -1 for none: one that started a second-tier factory,
 * so that no metal goes to a teammate that never techs; the tech seat's
 * first, then the nearest, the lower team of two as near. */
inline int PayTo(const std::vector<Payee>& payees)
{
	const Payee* chosen = nullptr;
	for (const Payee& payee : payees) {
		bool better = chosen == nullptr;
		if (!better && payee.techSeat != chosen->techSeat) {
			better = payee.techSeat;
		} else if (!better && payee.distance != chosen->distance) {
			better = payee.distance < chosen->distance;
		} else if (!better) {
			better = payee.team < chosen->team;
		}
		if (better) {
			chosen = &payee;
		}
	}
	return chosen == nullptr ? -1 : chosen->team;
}

/* The metal a storage can still take from a teammate: the game's rules cut
 * a share to what fits below the receiver's share level. */
inline float Room(float stored, float storage, float shareLevel)
{
	return storage * shareLevel - stored;
}

/* A team's metal over one second of the engine's counters. */
struct MetalSecond {
	float before = 0.f;  // stored when the second began
	float gained = 0.f;  // made and received
	float spent = 0.f;
	float sent = 0.f;    // to teammates, moved by the engine, overflow included
	float after = 0.f;   // stored when the second ended
};

/* Whether a payment of `amount` left the team in that second. The engine
 * counts what it sends itself. A game that taxes shares moves the metal
 * without counting it, so there the payment is what is missing from the store
 * once income and spending are accounted for. The stored metal alone does not
 * tell: a rich team earns the payment back while it is being checked.
 *
 * What a full storage overflows looks the same: the engine counts the part it
 * hands to teammates as sent, and the rest is missing. So when a payment was
 * refused and the team overflowed half of it in one second, the team counts as
 * having paid. No counter tells the two apart, and one payment too few is
 * better than one every RETRY_AFTER. */
inline bool HasLeft(const MetalSecond& second, float amount)
{
	const float missing = second.before + second.gained - second.spent - second.after;
	return std::max(second.sent, missing) >= amount * LEFT_AT_LEAST;
}

/* Follows one payment from the command until it left the team or the game
 * must have refused it, one second of the engine's counters at a time, so
 * that no more than a second's income can blur it. */
class PaymentWatch {
public:
	enum class Outcome { WAITING, LEFT, REFUSED };

	PaymentWatch() = default;
	PaymentWatch(int frame, float stored, float amount) : sentAt(frame), stored(stored), amount(amount) {}

	/* The counters of the second that ended just before `frame`, and what the
	 * team holds now. Call once a second, first on the frame after the
	 * command. The watch knows what the team held when that second began, so
	 * `second.before` is not read. */
	Outcome Read(int frame, MetalSecond second)
	{
		const float before = std::exchange(stored, second.after);
		if (frame - sentAt < SECOND) {
			// The AI sends the command before the engine plays that frame and
			// closes the counters after it: they hold the second before the
			// command, and the frame's own income with it. What the team holds
			// now is where the first whole second begins. Spending cannot take
			// this much in the one frame in between.
			return before - second.after >= amount * LEFT_AT_LEAST ? Outcome::LEFT : Outcome::WAITING;
		}
		second.before = before;
		if (HasLeft(second, amount)) {
			return Outcome::LEFT;
		}
		return frame - sentAt < PAYMENT_LANDS ? Outcome::WAITING : Outcome::REFUSED;
	}

private:
	int sentAt = 0;
	float stored = 0.f;  // at the last reading
	float amount = 0.f;
};

/* What a team must hold to spare a builder's price: the price and what
 * players keep. */
inline float SpareFrom(float price)
{
	return price + KEPT_METAL;
}

/* The metal from which what a teammate sent counts as a payment for a
 * builder of that price. */
inline float SeenFrom(float price)
{
	return price * SEEN_FROM;
}

/* The metal a team sends for its builder now, 0 for not now: the builder's
 * `price` when it holds SpareFrom of it and the payee's storage has room for
 * all of it, so that the one payment is a whole one. Nothing for a builder
 * without a price. */
inline float Payment(float stored, float payeeRoom, float price)
{
	return price > 0.f && stored >= SpareFrom(price) && payeeRoom >= price ? price : 0.f;
}

/* The teammates that paid the giver in one second of the engine's counters:
 * the giver received `received` metal, and `sent` is what each teammate sent
 * anyone in that second, and `price` is what the giver's builder costs.
 * Those that sent SeenFrom of the price or more, the largest first (the
 * lower team of two that sent as much), as long as what the giver received
 * is not yet explained by the ones before: a teammate that sent its metal
 * to someone else in the same second did not pay. The counters hold
 * what the engine moved itself: in a game that taxes shares the game moves
 * the metal, the counters stay empty, and nobody is seen to pay this way. */
inline std::vector<int> Payers(float received, std::map<int, float> sent, float price)
{
	std::vector<int> payers;
	if (price <= 0.f) {
		return payers;
	}
	const float least = SeenFrom(price);
	float unexplained = received;
	while (unexplained >= least) {
		int payer = -1;
		float most = 0.f;
		for (const auto& [team, metal] : sent) {
			if (metal >= least && metal > most) {
				most = metal;
				payer = team;
			}
		}
		if (payer < 0) {
			break;
		}
		payers.push_back(payer);
		unexplained -= most;
		sent.erase(payer);
	}
	return payers;
}

/* The bots of one ally team in a process: which of them takes the tech role,
 * decided once, by the first bot that asks when all of them know where they
 * started, so that every bot gets the same answer; the payments on their way
 * to a teammate, so that the bots do not overfill its storage; who paid
 * whom, which the engine's counters do not show in a game that taxes shares;
 * and the gifts on their way, so that two givers do not serve one teammate. */
class SideBoard {
public:
	enum { UNDECIDED = -2, NOBODY = -1 };

	void Join(int team) { bots[team]; }
	void Leave(int team) { bots.erase(team); }
	bool Empty() const { return bots.empty(); }
	bool IsBot(int team) const { return bots.contains(team); }

	void Started(int team, float x, float z)
	{
		Bot& bot = bots[team];
		bot.started = true;
		bot.x = x;
		bot.z = z;
	}

	/* The team that takes the tech role, NOBODY, or UNDECIDED while a bot of
	 * the side does not know its start yet and `frame` is before ROLE_LATEST.
	 * `side` is where every team of the side started as the asking bot sees
	 * it; the bots' own starts replace its view of them. */
	int TechRole(int frame, const std::vector<Seat>& seats, std::vector<Start> side)
	{
		if (decided) {
			return taker;
		}
		if (frame < ROLE_AFTER) {
			return UNDECIDED;
		}
		std::vector<int> started;
		for (const auto& [team, bot] : bots) {
			if (!bot.started && frame < ROLE_LATEST) {
				return UNDECIDED;
			}
			if (!bot.started) {
				continue;
			}
			started.push_back(team);
			bool listed = false;
			for (Start& start : side) {
				if (start.team == team) {
					start.x = bot.x;
					start.z = bot.z;
					listed = true;
				}
			}
			if (!listed) {
				side.push_back({team, bot.x, bot.z});
			}
		}
		decided = true;
		techSeat = TechSeat(seats, side);
		taker = TechRoleTaker(seats, techSeat, side, started);
		return taker;
	}

	/* The side's tech seat of the decision, -1 for none. */
	int DecidedSeat() const { return techSeat; }

	/* Whether a bot may send `amount` to `payee` at `frame`, whose storage has
	 * `room` as the engine says now: the payments of the side's bots still on
	 * their way count against the room. Holds the room when it may. */
	bool Reserve(int frame, int payee, float room, float amount)
	{
		float onTheWay = 0.f;
		for (auto payment = payments.begin(); payment != payments.end();) {
			if (frame - payment->frame >= PAYMENT_LANDS) {
				payment = payments.erase(payment);
				continue;
			}
			if (payment->payee == payee) {
				onTheWay += payment->amount;
			}
			++payment;
		}
		if (amount <= 0.f || room - onTheWay < amount) {
			return false;
		}
		payments.push_back({frame, payee, amount});
		return true;
	}

	/* A bot's payment left it: `payer` paid `payee`. */
	void Paid(int payer, int payee) { paid[payee].push_back(payer); }

	/* The bots that paid `payee`, in the order they paid. */
	std::vector<int> PaidTo(int payee) const
	{
		const auto found = paid.find(payee);
		return found == paid.end() ? std::vector<int>() : found->second;
	}

	/* Whether a bot may give `receiver` a unit at `frame`: not while a
	 * gift of another bot of the side is on its way to it. Holds the
	 * receiver when it may. */
	bool ReserveGift(int frame, int receiver)
	{
		const auto found = gifts.find(receiver);
		if (found != gifts.end() && frame - found->second < GIFT_WITHIN) {
			return false;
		}
		gifts[receiver] = frame;
		return true;
	}

private:
	struct Bot {
		bool started = false;
		float x = 0.f;
		float z = 0.f;
	};
	struct OnTheWay {
		int frame;
		int payee;
		float amount;
	};
	std::map<int, Bot> bots;
	std::vector<OnTheWay> payments;
	std::map<int, std::vector<int>> paid;  // by payee
	std::map<int, int> gifts;              // the frame of the last gift sent, by receiver
	bool decided = false;
	int taker = NOBODY;
	int techSeat = -1;
};

}  // namespace sharing

}  // namespace reason8

#endif  // REASON8_SHARING_H
