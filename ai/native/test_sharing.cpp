/* Tests of Sharing.h: who gets the next builder, which builder the giver
 * keeps, whom a team pays, how much and when, who paid, and who takes the
 * tech role of a side. ai/native/build.sh compiles and runs it before it
 * builds the library:
 *
 *   g++ -std=c++20 -O2 -I ai/native ai/native/test_sharing.cpp -o test_sharing
 *
 * GPL-2.0-or-later. */

#include "Sharing.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace reason8;
using namespace reason8::sharing;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		if (failures < 20) {
			std::fprintf(stderr, "test_sharing.cpp:%d: %s\n", line, what.c_str());
		}
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

/* A builder's price for the tests: the game's are near it. */
constexpr float PRICE = 450.f;

Teammate Mate(int team, bool backSeat, float distance)
{
	Teammate teammate;
	teammate.team = team;
	teammate.backSeat = backSeat;
	teammate.distance = distance;
	return teammate;
}

/* One side of a map as players' games have it: a tech seat and an air seat at
 * the back, a second tech seat and two fronts ahead; and the other side's
 * tech seat far away. */
std::vector<Seat> Seats()
{
	return {
		{"P1", 1000.f, 1000.f, "tech"},
		{"P2", 2000.f, 500.f, "air"},
		{"P3", 3000.f, 2000.f, "front/tech"},
		{"P4", 3500.f, 1000.f, "front"},
		{"P5", 3500.f, 3000.f, "front"},
		{"P6", 9000.f, 9000.f, "tech"},
	};
}

void TestNextToServe()
{
	EXPECT(NextToServe({}) == -1);
	// back seats first, then the nearest
	std::vector<Teammate> team = {Mate(1, false, 500.f), Mate(2, true, 3000.f), Mate(3, false, 400.f), Mate(4, true, 2000.f)};
	EXPECT(NextToServe(team) == 4);
	team[3].served = true;
	EXPECT(NextToServe(team) == 2);
	team[1].holdsOne = true;  // whoever gave it
	EXPECT(NextToServe(team) == 3);
	team[2].makesOwn = true;  // builds its own factory
	EXPECT(NextToServe(team) == 1);
	team[0].served = true;
	EXPECT(NextToServe(team) == -1);

	// one that paid comes before a back seat that did not, and the nearest of two that paid
	std::vector<Teammate> payers = {Mate(1, true, 100.f), Mate(2, false, 900.f), Mate(3, false, 800.f)};
	payers[1].paid = true;
	EXPECT(NextToServe(payers) == 2);
	payers[2].paid = true;
	EXPECT(NextToServe(payers) == 3);
	payers[0].paid = true;
	EXPECT(NextToServe(payers) == 1);
	// paying does not get a second builder
	payers[0].holdsOne = true;
	EXPECT(NextToServe(payers) == 3);

	// one that paid and then started its own factory is still owed its builder,
	// before those that did not pay
	std::vector<Teammate> owed = {Mate(1, true, 100.f), Mate(2, false, 900.f)};
	owed[1].paid = true;
	owed[1].preparesOwn = true;
	EXPECT(NextToServe(owed) == 2);
	owed[1].served = true;
	EXPECT(NextToServe(owed) == 1);
	owed[1].served = false;
	// until its factory is finished
	owed[1].preparesOwn = false;
	owed[1].makesOwn = true;
	EXPECT(NextToServe(owed) == 1);
	// one that started a factory and did not pay is owed nothing
	owed[0].preparesOwn = true;
	EXPECT(NextToServe(owed) == -1);

	// as near: the lower team, in either order
	EXPECT(NextToServe({Mate(5, false, 700.f), Mate(2, false, 700.f)}) == 2);
	EXPECT(NextToServe({Mate(2, false, 700.f), Mate(5, false, 700.f)}) == 2);
	// a teammate whose start is not known comes after those whose is
	const float unknown = std::numeric_limits<float>::max();
	EXPECT(NextToServe({Mate(1, false, unknown), Mate(4, false, 9000.f)}) == 4);
	EXPECT(NextToServe({Mate(3, false, unknown), Mate(1, false, unknown)}) == 1);
}

/* The team served next when each row says what the giver knows of it. */
Teammate Known(Teammate teammate, const GivenUnits& given, int frame)
{
	teammate.served = given.Served(teammate.team, frame);
	teammate.replaces = given.Replaces(teammate.team);
	return teammate;
}

void TestReplacement()
{
	constexpr int BUILDER = 7;
	std::map<int, int> alive = {{100, BUILDER}, {200, BUILDER}};  // the side's units: id and type
	const auto lives = [&](const TypedUnit& unit) {
		const auto found = alive.find(unit.id);
		return found != alive.end() && found->second == unit.type;
	};
	const Teammate front = Mate(1, false, 900.f);
	const Teammate air = Mate(2, true, 100.f);
	const auto next = [&](const GivenUnits& given, int frame) { return NextToServe({Known(front, given, frame), Known(air, given, frame)}); };

	GivenUnits given;
	EXPECT(!given.Served(2, 0) && !given.Replaces(2));
	EXPECT(next(given, 0) == 2);
	given.Given(2, {200, BUILDER});
	EXPECT(next(given, 0) == 1);
	given.Given(1, {100, BUILDER});
	EXPECT(given.TakeLosses(5000, lives).empty());
	EXPECT(next(given, 5000) == -1);  // both have theirs, however long ago

	// one died: its receiver is served again after the wait, the other is not
	alive.erase(200);
	EXPECT(given.TakeLosses(6000, lives) == std::vector<int>{2});
	EXPECT(given.TakeLosses(6030, lives).empty());  // one loss, not one a second
	EXPECT(next(given, 6000 + RETRY_AFTER - 1) == -1);
	EXPECT(next(given, 6000 + RETRY_AFTER) == 2);
	given.Given(2, {201, BUILDER});
	alive[201] = BUILDER;
	EXPECT(next(given, 90000) == -1);

	// it died and another unit of the side has its id already: lost all the same.
	// No replacement for a receiver that got a builder elsewhere or techs now
	alive[201] = BUILDER + 1;
	EXPECT(given.TakeLosses(90000, lives) == std::vector<int>{2});
	Teammate lost = Known(air, given, 200000);
	EXPECT(NextToServe({lost}) == 2);
	lost.holdsOne = true;
	EXPECT(NextToServe({lost}) == -1);
	lost.holdsOne = false;
	lost.makesOwn = true;
	EXPECT(NextToServe({lost}) == -1);
	lost.makesOwn = false;
	lost.preparesOwn = true;
	EXPECT(NextToServe({lost}) == -1);

	// a replacement comes after a teammate's first, whatever their seats;
	// a payment for it goes first as any payment does
	lost.preparesOwn = false;
	const Teammate first = Mate(3, false, 5000.f);
	EXPECT(NextToServe({lost, first}) == 3);
	EXPECT(NextToServe({first, lost}) == 3);
	lost.paid = true;
	EXPECT(NextToServe({lost, first}) == 2);
	EXPECT(NextToServe({first, lost}) == 2);
}

/* A receiver that loses every builder within 30 s, and a giver that makes one
 * every 10 s for a game of 45 minutes. */
void TestReplacementsEnd()
{
	GivenUnits given;
	int gifts = 0;
	int diesAt = 0;
	std::vector<int> givenAt;
	for (int frame = 0; frame < 45 * 60 * SECOND; frame += SECOND) {
		given.TakeLosses(frame, [&](const TypedUnit&) { return frame < diesAt; });
		const bool finishedOne = frame % (10 * SECOND) == 0;
		if (finishedOne && NextToServe({Known(Mate(1, false, 0.f), given, frame)}) == 1) {
			given.Given(1, {++gifts, 7});
			diesAt = frame + 30 * SECOND;
			givenAt.push_back(frame / SECOND);
		}
	}
	// 30 s of life, then a wait of 1, 2, 4, 8 and 16 minutes
	EXPECT((givenAt == std::vector<int>{0, 90, 240, 510, 1020, 2010}));

	// many more losses than any game has: the wait stays a wait
	for (int loss = 0; loss < 100; ++loss) {
		given.Given(1, {1, 7});
		given.TakeLosses(0, [](const TypedUnit&) { return false; });
		EXPECT(given.Served(1, RETRY_AFTER));
	}
}

void TestGives()
{
	// nobody waits: the team's own
	EXPECT(!Gives(1, 0, false));
	EXPECT(!Gives(7, 2, false));
	// the first ones made are given away
	for (int made = 1; made < OWN_BUILDER_AT; ++made) {
		EXPECT(Gives(made, 0, true));
	}
	// then one is kept, and the later ones given again
	EXPECT(!Gives(OWN_BUILDER_AT, 0, true));
	EXPECT(Gives(OWN_BUILDER_AT + 1, 1, true));
	// the kept one died: the next is kept
	EXPECT(!Gives(OWN_BUILDER_AT + 2, 0, true));
	// a builder it got from someone else counts as its own
	EXPECT(Gives(OWN_BUILDER_AT, 1, true));
	EXPECT(Gives(1, 1, true));
}

void TestPayTo()
{
	EXPECT(PayTo({}) == -1);  // nobody started a factory: nobody is paid
	const Payee front{3, false, 500.f};
	const Payee tech{7, true, 4000.f};
	const Payee other{5, false, 300.f};
	EXPECT(PayTo({front}) == 3);
	EXPECT(PayTo({front, tech, other}) == 7);  // the tech seat's, however far
	EXPECT(PayTo({front, other}) == 5);        // else the nearest
	EXPECT(PayTo({{6, false, 300.f}, {2, false, 300.f}}) == 2);
}

void TestPayment()
{
	EXPECT(Room(100.f, 1000.f, 0.99f) == 890.f);
	// the payment is the builder's price, whatever the game says it is
	for (const float price : {PRICE, 310.f, 590.f}) {
		EXPECT(SpareFrom(price) == price + KEPT_METAL);  // what is left is players' reserve
		EXPECT(Payment(SpareFrom(price), 1000.f, price) == price);
		EXPECT(Payment(SpareFrom(price) - 1.f, 1000.f, price) == 0.f);  // cannot spare it yet
		EXPECT(Payment(2000.f, price - 1.f, price) == 0.f);  // would not fit: the game would cut it
		EXPECT(Payment(2000.f, price, price) == price);
	}
	// a dearer builder is paid for later, with the same metal held
	EXPECT(Payment(600.f, 1000.f, 310.f) == 310.f);
	EXPECT(Payment(600.f, 1000.f, 590.f) == 0.f);
	EXPECT(Payment(0.f, 0.f, PRICE) == 0.f);
	// a builder without a price is not paid for
	EXPECT(Payment(2000.f, 1000.f, 0.f) == 0.f);
	EXPECT(Payment(2000.f, 1000.f, -1.f) == 0.f);
}

/* How a game carries out a payment. */
enum class Payout { COUNTED, TAXED, REFUSED };

struct Payer {
	float stored = 700.f;
	float storage = 5000.f;
	float income = 0.f;    // metal a second
	float spending = 0.f;  // metal a second
};

/* What the watch says of a payment sent at frame 3000 that lands in the
 * `landsIn`-th second after it, reading the counters as SharingLive.cpp does,
 * and the frame at which it says so. */
std::pair<PaymentWatch::Outcome, int> Watch(Payer payer, Payout payout, int landsIn = 1)
{
	constexpr int SENT_AT = 100 * SECOND;
	PaymentWatch watch(SENT_AT, payer.stored, PRICE);
	// the counters of the second before the command, with another payment in them
	EXPECT(watch.Read(SENT_AT + 1, {.sent = PRICE, .after = payer.stored}) == PaymentWatch::Outcome::WAITING);
	for (int second = 1; second <= 10; ++second) {
		MetalSecond counters{.gained = payer.income, .spent = payer.spending};
		if (second == landsIn && payout != Payout::REFUSED) {
			payer.stored -= PRICE;
			counters.sent = payout == Payout::COUNTED ? PRICE : 0.f;
		}
		payer.stored = std::min(payer.stored + payer.income - payer.spending, payer.storage);
		counters.after = payer.stored;
		const int frame = SENT_AT + second * SECOND + 1;
		const PaymentWatch::Outcome outcome = watch.Read(frame, counters);
		if (outcome != PaymentWatch::Outcome::WAITING) {
			return {outcome, frame - SENT_AT};
		}
	}
	return {PaymentWatch::Outcome::WAITING, 0};
}

void TestPaymentWatch()
{
	using Outcome = PaymentWatch::Outcome;
	const std::pair leftInFirstSecond{Outcome::LEFT, SECOND + 1};
	const std::pair refused{Outcome::REFUSED, PAYMENT_LANDS + 1};

	// a payment that left is seen in the second it left, whatever the team
	// earns: from 78 a second on, the stored metal alone hid it after three
	for (const Payout payout : {Payout::COUNTED, Payout::TAXED}) {
		for (const float income : {0.f, 20.f, 78.f, 150.f, 500.f, 2000.f}) {
			EXPECT(Watch({.income = income}, payout) == leftInFirstSecond);
		}
		EXPECT(Watch({.income = 150.f, .spending = 140.f}, payout) == leftInFirstSecond);
		EXPECT(Watch({.income = 150.f}, payout, 2) == std::pair(Outcome::LEFT, 2 * SECOND + 1));
		EXPECT(Watch({.income = 150.f}, payout, 3) == std::pair(Outcome::LEFT, 3 * SECOND + 1));
		// earned back up to a full storage within the same second
		EXPECT(Watch({.stored = 1000.f, .storage = 1000.f, .income = 500.f}, payout) == leftInFirstSecond);
	}

	// a refused one is not taken for paid, however fast the team earns or spends
	EXPECT(Watch({}, Payout::REFUSED) == refused);
	EXPECT(Watch({.income = 500.f}, Payout::REFUSED) == refused);
	EXPECT(Watch({.spending = 200.f}, Payout::REFUSED) == refused);
	EXPECT(Watch({.stored = 1000.f, .storage = 1000.f, .income = 100.f}, Payout::REFUSED) == refused);

	// the command's own frame: the engine plays it after the command and closes
	// the counters after that, so its income is in no second the watch reads.
	// 500 metal gained there must not hide a payment the game took uncounted
	PaymentWatch gainedAtOnce(3000, 700.f, PRICE);
	EXPECT(gainedAtOnce.Read(3001, {.gained = 500.f, .after = 1200.f}) == Outcome::WAITING);
	EXPECT(gainedAtOnce.Read(3031, {.after = 1200.f - PRICE}) == Outcome::LEFT);
	// nor may metal spent there look like one that was refused
	PaymentWatch spentAtOnce(3000, 700.f, PRICE);
	EXPECT(spentAtOnce.Read(3001, {.spent = 200.f, .after = 500.f}) == Outcome::WAITING);
	EXPECT(spentAtOnce.Read(3031, {.spent = 100.f, .after = 400.f}) == Outcome::WAITING);
	// a payment that landed before the first reading
	PaymentWatch landedAtOnce(3000, 700.f, PRICE);
	EXPECT(landedAtOnce.Read(3001, {.after = 700.f - PRICE}) == Outcome::LEFT);

	// known limit: a refused payment counts as paid when the team overflows
	// half of it in one second, handed to teammates by the engine or wasted
	const float half = PRICE * LEFT_AT_LEAST;
	EXPECT(HasLeft({.before = 1000.f, .gained = half, .sent = half, .after = 1000.f}, PRICE));
	EXPECT(HasLeft({.before = 1000.f, .gained = half, .after = 1000.f}, PRICE));
	EXPECT(!HasLeft({.before = 1000.f, .gained = half - 1.f, .sent = half - 1.f, .after = 1000.f}, PRICE));
	EXPECT(!HasLeft({.before = 1000.f, .gained = half - 1.f, .after = 1000.f}, PRICE));

	// half of it is enough: the engine and the game may cut a payment
	EXPECT(HasLeft({.before = 700.f, .sent = PRICE * LEFT_AT_LEAST, .after = 700.f - PRICE * LEFT_AT_LEAST}, PRICE));
	EXPECT(!HasLeft({.before = 700.f, .sent = 100.f, .after = 600.f}, PRICE));
}

void TestPayers()
{
	using Teams = std::vector<int>;
	const float least = SeenFrom(PRICE);
	EXPECT(least > 0.f && least < PRICE);
	EXPECT(Payers(0.f, {{1, 450.f}}, PRICE).empty());  // sent to someone else
	EXPECT(Payers(450.f, {}, PRICE).empty());
	EXPECT(Payers(450.f, {{1, 450.f}, {2, 3.f}}, PRICE) == Teams{1});
	EXPECT(Payers(least, {{1, least}}, PRICE) == Teams{1});
	EXPECT(Payers(least - 1.f, {{1, 450.f}}, PRICE).empty());
	EXPECT(Payers(450.f, {{1, least - 1.f}}, PRICE).empty());  // the game's share of a full storage
	// what counts follows the price: the same metal pays for a cheap builder, not for a dear one
	EXPECT(Payers(200.f, {{1, 200.f}}, 310.f) == Teams{1});
	EXPECT(Payers(200.f, {{1, 200.f}}, 590.f).empty());
	// without a price nothing is a payment
	EXPECT(Payers(450.f, {{1, 450.f}}, 0.f).empty());
	// two in one second: both, the larger first, the lower team of two as large
	EXPECT((Payers(900.f, {{1, 400.f}, {2, 500.f}}, PRICE) == Teams{2, 1}));
	EXPECT((Payers(900.f, {{4, 450.f}, {2, 450.f}}, PRICE) == Teams{2, 4}));
	// one of two sent its metal to someone else: what arrived is explained by one
	EXPECT((Payers(450.f, {{4, 450.f}, {2, 450.f}}, PRICE) == Teams{2}));
	// three in a second, one of them to someone else: the two largest
	EXPECT((Payers(950.f, {{3, 450.f}, {5, 500.f}, {6, 300.f}}, PRICE) == Teams{5, 3}));
}

void TestSeats()
{
	const std::vector<Seat> seats = Seats();
	EXPECT(NearestSeat({}, 0.f, 0.f) == -1);
	EXPECT(NearestSeat(seats, 1100.f, 900.f) == 0);
	EXPECT(NearestSeat(seats, 3400.f, 2900.f) == 4);
	EXPECT(IsBackSeat("air") && IsBackSeat("front/tech") && IsBackSeat("tech"));
	EXPECT(!IsBackSeat("front") && !IsBackSeat("sea") && !IsBackSeat(""));

	// the side's tech seat, not the other side's
	const std::vector<Start> side = {{0, 2000.f, 500.f}, {1, 3500.f, 1000.f}, {2, 3500.f, 3000.f}};
	EXPECT(TechSeat(seats, side) == 0);
	EXPECT(TechSeat(seats, {{8, 8000.f, 9000.f}}) == 5);
	EXPECT(TechSeat(seats, {}) == -1);
	EXPECT(TechSeat({{"P1", 0.f, 0.f, "front"}}, side) == -1);  // a map without one
	// two tech seats on the side: the one nearer its middle
	std::vector<Seat> two = seats;
	two.push_back({"P7", 3000.f, 1400.f, "tech"});
	EXPECT(TechSeat(two, side) == 6);
}

void TestTechRoleTaker()
{
	const std::vector<Seat> seats = Seats();
	// nobody in the tech seat: the bot nearest to it, here the air seat's
	const std::vector<Start> side = {{0, 2000.f, 500.f}, {1, 3500.f, 1000.f}, {2, 3500.f, 3000.f}};
	EXPECT(TechRoleTaker(seats, 0, side, {0, 1, 2}) == 0);
	EXPECT(TechRoleTaker(seats, 0, side, {1, 2}) == 1);  // team 0 is no bot
	EXPECT(TechRoleTaker(seats, 0, side, {}) == -1);
	// a teammate in the seat, a bot or not: nobody takes the role
	std::vector<Start> held = side;
	held.push_back({3, 1050.f, 950.f});
	EXPECT(TechRoleTaker(seats, 0, held, {0, 1, 2}) == -1);
	EXPECT(TechRoleTaker(seats, 0, held, {0, 1, 2, 3}) == -1);
	// no tech seat
	EXPECT(TechRoleTaker(seats, -1, side, {0, 1, 2}) == -1);
	// as near: the lower team, in either order
	const std::vector<Start> twins = {{4, 2000.f, 500.f}, {2, 2000.f, 500.f}};
	EXPECT(TechRoleTaker(seats, 0, twins, {2, 4}) == 2);
	EXPECT(TechRoleTaker(seats, 0, {twins[1], twins[0]}, {2, 4}) == 2);
}

void TestBoard()
{
	const std::vector<Seat> seats = Seats();
	SideBoard board;
	board.Join(0);
	board.Join(1);
	EXPECT(!board.Empty());
	const std::vector<Start> seen = {{0, 2010.f, 510.f}, {1, 3500.f, 1000.f}, {2, 3500.f, 3000.f}};
	// too early, then a bot that does not know its start yet
	board.Started(1, 3500.f, 1000.f);
	EXPECT(board.TechRole(ROLE_AFTER - 1, seats, seen) == SideBoard::UNDECIDED);
	EXPECT(board.TechRole(ROLE_AFTER, seats, seen) == SideBoard::UNDECIDED);
	board.Started(0, 2000.f, 500.f);
	EXPECT(board.TechRole(ROLE_AFTER, seats, seen) == 0);
	EXPECT(board.DecidedSeat() == 0);
	// decided once: a later view does not change it
	EXPECT(board.TechRole(ROLE_AFTER + SECOND, seats, {{0, 9000.f, 9000.f}}) == 0);

	// a bot that never learns its start does not hold the others up for ever,
	// and does not take the role, however near the others see it
	SideBoard late;
	late.Join(0);
	late.Join(1);
	late.Started(1, 3500.f, 1000.f);
	EXPECT(late.IsBot(0) && late.IsBot(1) && !late.IsBot(2));
	EXPECT(late.TechRole(ROLE_LATEST - 1, seats, seen) == SideBoard::UNDECIDED);
	EXPECT(late.TechRole(ROLE_LATEST, seats, seen) == 1);

	// a bot that left before the decision takes no part in it
	SideBoard left;
	left.Join(0);
	left.Join(1);
	left.Started(0, 2000.f, 500.f);
	left.Started(1, 3500.f, 1000.f);
	left.Leave(0);
	EXPECT(left.TechRole(ROLE_AFTER, seats, {{1, 3500.f, 1000.f}, {2, 3500.f, 3000.f}}) == 1);

	// a teammate that is no bot sits in the tech seat
	SideBoard held;
	held.Join(1);
	held.Started(1, 3500.f, 1000.f);
	EXPECT(held.TechRole(ROLE_AFTER, seats, {{1, 3500.f, 1000.f}, {5, 1000.f, 1000.f}}) == SideBoard::NOBODY);

	// the asking bot did not see a bot of its side: the board's own start counts
	SideBoard unseen;
	unseen.Join(0);
	unseen.Join(3);
	unseen.Started(0, 2000.f, 500.f);
	unseen.Started(3, 1000.f, 1000.f);
	EXPECT(unseen.TechRole(ROLE_AFTER, seats, {{0, 2000.f, 500.f}}) == SideBoard::NOBODY);

	// two bots pay one teammate in the same second: the second waits for room
	SideBoard paying;
	EXPECT(paying.Reserve(100, 7, 800.f, PRICE));
	EXPECT(!paying.Reserve(100, 7, 800.f, PRICE));
	EXPECT(paying.Reserve(100, 8, 800.f, PRICE));  // another teammate's storage
	EXPECT(!paying.Reserve(100 + PAYMENT_LANDS - 1, 7, 800.f, PRICE));
	// landed: the engine's room says what is left
	EXPECT(!paying.Reserve(100 + PAYMENT_LANDS, 7, 350.f, PRICE));
	EXPECT(paying.Reserve(100 + PAYMENT_LANDS, 7, 900.f, PRICE));
	EXPECT(paying.Reserve(100 + PAYMENT_LANDS, 7, 900.f, PRICE));
	EXPECT(!paying.Reserve(100 + PAYMENT_LANDS, 7, 900.f, PRICE));
	EXPECT(!paying.Reserve(999, 7, 900.f, 0.f));
	// each payee's room on its own, and each forgotten when it has landed
	EXPECT(paying.Reserve(2000, 7, 500.f, PRICE));
	EXPECT(paying.Reserve(2030, 8, 500.f, PRICE));
	EXPECT(!paying.Reserve(2000 + PAYMENT_LANDS, 8, 500.f, PRICE));
	EXPECT(paying.Reserve(2000 + PAYMENT_LANDS, 7, 500.f, PRICE));
	EXPECT(paying.Reserve(2030 + PAYMENT_LANDS, 8, 500.f, PRICE));

	// who paid whom, as the bots say
	EXPECT(paying.PaidTo(7).empty());
	paying.Paid(3, 7);
	paying.Paid(5, 7);
	paying.Paid(4, 8);
	EXPECT((paying.PaidTo(7) == std::vector<int>{3, 5}));
	EXPECT(paying.PaidTo(8) == std::vector<int>{4});

	// two givers, one teammate: the second waits until the first gift is through
	SideBoard giving;
	EXPECT(giving.ReserveGift(600, 2));
	EXPECT(!giving.ReserveGift(600, 2));
	EXPECT(giving.ReserveGift(600, 3));
	EXPECT(!giving.ReserveGift(600 + GIFT_WITHIN - 1, 2));
	EXPECT(giving.ReserveGift(600 + GIFT_WITHIN, 2));

	board.Leave(0);
	board.Leave(1);
	EXPECT(board.Empty());
}

}  // namespace

int main()
{
	TestNextToServe();
	TestReplacement();
	TestReplacementsEnd();
	TestGives();
	TestPayTo();
	TestPayment();
	TestPaymentWatch();
	TestPayers();
	TestSeats();
	TestTechRoleTaker();
	TestBoard();
	if (failures > 0) {
		std::fprintf(stderr, "test_sharing: %d failed\n", failures);
		return 1;
	}
	std::printf("test_sharing: ok\n");
	return 0;
}
