/* Reason8 sharing, the part that reads the game. See SharingLive.h. */

#include "SharingLive.h"

#include "AiOptions.h"
#include "Events.h"
#include "FriendlyFrames.h"
#include "Governor.h"
#include "Sharing.h"

#include "CircuitAI.h"
#include "unit/CircuitDef.h"
#include "unit/CircuitUnit.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace reason8 {

namespace {

using circuit::CCircuitAI;
using circuit::CCircuitDef;
using circuit::CCircuitUnit;

/* Whether the bot shares when the AI option share_builders is not given: on,
 * as the other thing the bot does for its team (team_pings) and as players
 * play: a teammate of the bot's tech seat expects a builder from it, and a
 * side of bots reaches its second tier through its tech seat's builders. */
constexpr bool SHARING_DEFAULT_ON = true;

/* The kind of unit given or paid for, as the events name it: the one kind
 * the bot shares. */
constexpr const char* SECOND_TIER_BUILDER = "second_tier_builder";

/* The board of each ally team, shared by the bots of the process. Never
 * freed: an AI that ends while the library unloads still finds them. */
std::mutex& boardsMutex = *new std::mutex;
std::map<int, sharing::SideBoard>& boards = *new std::map<int, sharing::SideBoard>;

class LiveSharer final : public Sharer {
public:
	LiveSharer(CCircuitAI* circuit, const DyingUnits& dyingUnits,
		std::function<void(const std::string&, const std::string&)> takeRole)
		: circuit(circuit), dyingUnits(dyingUnits), takeRole(std::move(takeRole))
	{
		const SSkirmishAICallback* engine = Engine();
		const char* option = engine->SkirmishAI_OptionValues_getValueByKey(Id(), "share_builders");
		bool validSharing = true;
		on = ParseOnOffOption(option, SHARING_DEFAULT_ON, validSharing);
		team = circuit->GetTeamId();
		allyTeam = engine->Game_getMyAllyTeam(Id());
		metal = engine->getResourceByName(Id(), "Metal");
		if (on) {  // a bot that does not share takes no role either
			const std::lock_guard<std::mutex> lock(boardsMutex);
			boards[allyTeam].Join(team);
			SetTransferRetry(Id(), [this](int frame) {
				// the governor is updated even after the AI resigned
				if (this->circuit->IsInitialized() && waitingForBudget && TransferFits(Id(), finished.front(), frame)) {
					WatchPayments(frame);  // the normal update follows the governor
					waitingForBudget = false;
					GiveBuilders(frame);  // recheck the owner, the team to serve and the keep rule
				}
			});
		}
	}

	~LiveSharer() override
	{
		if (!on) {
			return;
		}
		SetTransferRetry(Id(), {});
		const std::lock_guard<std::mutex> lock(boardsMutex);
		const auto board = boards.find(allyTeam);
		if (board != boards.end()) {
			board->second.Leave(team);
			if (board->second.Empty()) {
				boards.erase(board);  // the next game of the process decides anew
			}
		}
	}

	void Seat(const std::string& position, float x, float z, const std::string& role) override
	{
		seats.push_back({position, x, z, role});
	}

	void Started(float x, float z) override
	{
		started = true;
		startX = x;
		startZ = z;
		if (on) {
			const std::lock_guard<std::mutex> lock(boardsMutex);
			boards[allyTeam].Started(team, x, z);
		}
	}

	void Update(int frame) override
	{
		if (!on) {
			return;
		}
		if (!roleDecided && frame >= sharing::ROLE_AFTER && frame % sharing::SECOND == 0) {
			DecideRole(frame);
		}
		if (frame % sharing::SECOND == sharing::SECOND / 2) {
			// the engine's counters of the second that ended at the last whole one
			WatchPayments(frame);
		}
		if (frame % sharing::SECOND == 1) {
			// the engine closes a second's counters at the end of the whole one's
			// frame: only now do they and the stored metal speak of the same time
			ConfirmPayment(frame);
		}
		if (frame % sharing::SECOND != 0) {
			return;
		}
		ConfirmGift(frame);
		FindLostGifts(frame);
		CollectBuilders();
		if (!waitingForBudget) {
			GiveBuilders(frame);
		}
		Pay(frame);
	}

	void UnitCreated(int unitId, int builderId) override
	{
		// before BARb knows the unit: the engine says what it is
		const SSkirmishAICallback* engine = Engine();
		UnitLost(unitId);  // a reused id must not inherit a pending gift
		if (sentUnit == unitId) {
			sentUnit = -1;
		}
		if (!on || builderId < 0 || !Kind(engine->Unit_getDef(Id(), unitId)).builder) {
			return;
		}
		if (engine->Unit_getTeam(Id(), builderId) == team && Kind(engine->Unit_getDef(Id(), builderId)).factory) {
			making.insert(unitId);  // of the team's own factory: one to give or to keep
		}
	}

	void UnitLost(int unitId) override
	{
		making.erase(unitId);
		if (waitingForBudget && finished.front() == unitId) {
			waitingForBudget = false;
		}
		std::erase(finished, unitId);
	}

private:
	/* What a unit type is to the rule. */
	struct DefKind {
		bool builder = false;  // a second-tier builder
		bool factory = false;  // a second-tier factory
		/* The builder's price, the metal the game's unit definition says it
		 * costs: a builder's own, a factory's cheapest builder's (`makes`,
		 * its type). The cheapest, as the least a builder from that factory
		 * costs its owner: a team does not pay more than a gift can cost. */
		float price = 0.f;
		int makes = -1;
	};

	/* What the team sees of a teammate. */
	struct Seen {
		bool alive = false;
		bool hasBuilder = false;
		bool techs = false;       // a second-tier factory, built or being built
		bool hasFactory = false;  // a finished one
		float price = 0.f;  // of the cheapest builder its second-tier factories make
		int makes = -1;     // that builder's type
		bool hasStart = false;
		float x = 0.f;  // where it started: its commander, when the role was decided
		float z = 0.f;
	};

	const SSkirmishAICallback* Engine() const { return EngineCallback(Id()); }
	int Id() const { return circuit->GetSkirmishAIId(); }

	void Log(const std::string& text) const
	{
		const std::string line = "Reason8 sharing: team " + std::to_string(team) + ": " + text;
		Engine()->Log_log(Id(), line.c_str());
	}

	events::Event Event(events::Kind kind, int frame) const { return events::Event(Id(), team, frame, kind); }

	/* The tier of a unit type: the game's custom parameter techlevel, 1 when
	 * it has none. */
	int Tier(int defId) const
	{
		const SSkirmishAICallback* engine = Engine();
		const int size = engine->UnitDef_getCustomParams(Id(), defId, nullptr, nullptr);
		if (size <= 0) {
			return 1;
		}
		std::vector<const char*> keys(size), values(size);
		engine->UnitDef_getCustomParams(Id(), defId, keys.data(), values.data());
		for (int at = 0; at < size; ++at) {
			if (keys[at] != nullptr && values[at] != nullptr && std::strcmp(keys[at], "techlevel") == 0) {
				return std::atoi(values[at]);
			}
		}
		return 1;
	}

	/* BARb's unit type of an engine's id; null for no type. */
	CCircuitDef* Def(int defId) const
	{
		const bool known = defId > 0 && defId <= static_cast<int>(circuit->GetCircuitDefs().size());
		return known ? circuit->GetCircuitDef(defId) : nullptr;
	}

	/* A second-tier builder is a unit that moves, is no commander and builds
	 * a second-tier metal extractor: what a receiver uses it for. A
	 * second-tier factory is a structure that builds such a builder. */
	const DefKind& Kind(int defId)
	{
		const auto known = kinds.find(defId);
		if (known != kinds.end()) {
			return known->second;
		}
		DefKind kind;
		// the engine says -1 for the type of a unit that is gone
		CCircuitDef* def = Def(defId);
		if (def != nullptr) {
			const SSkirmishAICallback* engine = Engine();
			if (def->IsMobile() && !def->IsRoleComm()) {
				for (CCircuitDef::Id option : def->GetBuildOptions()) {
					kind.builder = kind.builder || (engine->UnitDef_getExtractsResource(Id(), option, metal) > 0.f && Tier(option) >= 2);
				}
				if (kind.builder) {
					kind.price = engine->UnitDef_getCost(Id(), defId, metal);
					kind.makes = defId;
				}
			} else if (!def->IsMobile()) {
				// its options are mobile: Kind of each ends at the branch above
				for (CCircuitDef::Id option : def->GetBuildOptions()) {
					CCircuitDef* built = Def(option);
					if (built == nullptr || !built->IsMobile()) {
						continue;
					}
					const DefKind& made = Kind(option);
					if (!made.builder) {
						continue;
					}
					if (!kind.factory || CheaperThan(made.price, kind.price)) {
						kind.price = made.price;
						kind.makes = option;
					}
					kind.factory = true;
				}
			}
		}
		return kinds[defId] = kind;
	}

	/* Whether a builder's price is less than another's; a builder the game
	 * gives no price is dearer than any. */
	static bool CheaperThan(float price, float other)
	{
		return price > 0.f && (other <= 0.f || price < other);
	}

	/* The type's name; empty for no type. */
	std::string Name(int defId) const
	{
		CCircuitDef* def = Def(defId);
		return def == nullptr ? std::string() : def->GetDef()->GetName();
	}

	/* The price of the cheapest builder the AI's own second-tier factories
	 * make, built or being built; 0 without one. */
	float OwnPrice()
	{
		float price = 0.f;
		for (const auto& [ownId, own] : circuit->GetTeamUnits()) {
			const DefKind& kind = Kind(own->GetCircuitDef()->GetId());
			if (kind.factory && CheaperThan(kind.price, price)) {
				price = kind.price;
			}
		}
		return price;
	}

	/* The least any second-tier builder of the game costs: below it and the
	 * reserve no payment is possible, whoever is paid. Read once, in the
	 * first second of the game, over every unit type. */
	float LeastPrice()
	{
		if (leastPrice < 0.f) {
			leastPrice = 0.f;
			const int unitDefinitionCount = static_cast<int>(circuit->GetCircuitDefs().size());
			for (int defId = 1; defId <= unitDefinitionCount; ++defId) {
				const DefKind& kind = Kind(defId);
				if (kind.builder && CheaperThan(kind.price, leastPrice)) {
					leastPrice = kind.price;
				}
			}
		}
		return leastPrice;
	}

	/* The living units of the AI's side, its own among them. A factory counts
	 * from the frame it is started, which the engine calls neutral at first. */
	std::vector<int> Allied() const
	{
		const SSkirmishAICallback* engine = Engine();
		return LivingFriendlyUnitsAndFrames(engine, Id(), engine->Game_getCurrentFrame(Id()), dyingUnits);
	}

	/* The other teams of the AI's side that have units, with what they hold;
	 * `holdsFactory` says whether the AI's own team has a second-tier factory. */
	std::map<int, Seen> Teammates(bool& holdsFactory)
	{
		const SSkirmishAICallback* engine = Engine();
		std::map<int, Seen> seen;
		holdsFactory = false;
		for (int unitId : Allied()) {
			const int owner = engine->Unit_getTeam(Id(), unitId);
			const DefKind& kind = Kind(engine->Unit_getDef(Id(), unitId));
			if (owner == team) {
				holdsFactory = holdsFactory || kind.factory;
				continue;
			}
			Seen& teammate = seen[owner];
			teammate.alive = true;
			// a builder still in its factory is not held yet; a factory being built is one
			teammate.hasBuilder = teammate.hasBuilder || (kind.builder && !engine->Unit_isBeingBuilt(Id(), unitId));
			teammate.techs = teammate.techs || kind.factory;
			teammate.hasFactory = teammate.hasFactory || (kind.factory && !engine->Unit_isBeingBuilt(Id(), unitId));
			if (kind.factory && CheaperThan(kind.price, teammate.price)) {
				teammate.price = kind.price;
				teammate.makes = kind.makes;
			}
		}
		for (auto& [other, teammate] : seen) {
			const auto start = starts.find(other);
			if (start != starts.end()) {
				teammate.hasStart = true;
				teammate.x = start->second.x;
				teammate.z = start->second.z;
			}
		}
		return seen;
	}

	/* Where each other team of the side is, by its commander or else any of
	 * its units, read once: where it started, a few seconds into the game. */
	void ReadStarts()
	{
		const SSkirmishAICallback* engine = Engine();
		for (int unitId : Allied()) {
			const int owner = engine->Unit_getTeam(Id(), unitId);
			if (owner == team || byCommander.contains(owner)) {
				continue;
			}
			CCircuitDef* def = Def(engine->Unit_getDef(Id(), unitId));
			const bool commander = def != nullptr && def->IsRoleComm();
			if (!commander && starts.contains(owner)) {
				continue;
			}
			float position[3] = {0.f, 0.f, 0.f};
			engine->Unit_getPos(Id(), unitId, position);
			starts[owner] = {owner, position[0], position[2]};
			if (commander) {
				byCommander.insert(owner);
			}
		}
	}

	/* The role of the seat nearest to a start; empty without seats. */
	std::string RoleAt(float x, float z) const
	{
		const int seat = sharing::NearestSeat(seats, x, z);
		return seat < 0 ? std::string() : seats[seat].role;
	}

	/* The tech role of the side, once every bot of it knows its start: the
	 * AI takes it when the side's board says so. */
	void DecideRole(int frame)
	{
		if (!started && frame < sharing::ROLE_LATEST) {
			return;  // the script has not chosen the start yet
		}
		ReadStarts();
		if (!started || seats.empty()) {
			roleDecided = true;  // a map without usual positions: no roles
			return;
		}
		std::vector<sharing::Start> side;
		side.push_back({team, startX, startZ});
		for (const auto& [other, start] : starts) {
			side.push_back(start);
		}
		int taker;
		int techSeat;
		{
			const std::lock_guard<std::mutex> lock(boardsMutex);
			sharing::SideBoard& board = boards[allyTeam];
			taker = board.TechRole(frame, seats, side);
			techSeat = board.DecidedSeat();
		}
		if (taker == sharing::SideBoard::UNDECIDED) {
			return;
		}
		roleDecided = true;
		if (taker != team || techSeat < 0) {
			return;
		}
		const sharing::Seat& seat = seats[techSeat];
		const int distance = static_cast<int>(sharing::Distance(seat.x, seat.z, startX, startZ));
		Log("takes the tech role: no teammate started at " + seat.position + ", " + std::to_string(distance) + " away");
		Event(events::Kind::tech_role, frame)
			.Str("position", seat.position)
			.Num("x", seat.x)
			.Num("z", seat.z)
			.Int("distance", distance)
			.Str("was", RoleAt(startX, startZ));
		takeRole(seat.position, seat.role);
	}

	/* Who paid the AI: the bots of its side say so on the board; a teammate
	 * that is no bot of this process is seen in the engine's counters of the
	 * last second, against the price of the builder the AI's factories make,
	 * or of the game's cheapest one while it has no factory (a teammate that
	 * pays ahead). Those are served before the ones that did not pay. */
	void WatchPayments(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		// During a retry the side board can already have a new payment.
		// Read engine counters only at the usual sample, once per frame.
		if (lastPaymentCheck == frame) {
			return;
		}
		lastPaymentCheck = frame;
		std::vector<int> bots;
		{
			const std::lock_guard<std::mutex> lock(boardsMutex);
			const sharing::SideBoard& board = boards[allyTeam];
			bots = board.PaidTo(team);
		}
		// each payment once: FindLostGifts forgets those that were answered
		for (; botPaymentsSeen < bots.size(); ++botPaymentsSeen) {
			const int payer = bots[botPaymentsSeen];
			paid.insert(payer);
			Log("team " + std::to_string(payer) + " paid");
			Event(events::Kind::payment_seen, frame).Str("unit_kind", SECOND_TIER_BUILDER).Int("payer", payer).Str("by", "bot");
		}
		if (frame % sharing::SECOND != sharing::SECOND / 2) {
			return;
		}
		std::map<int, float> sent;
		{
			const std::lock_guard<std::mutex> lock(boardsMutex);
			const sharing::SideBoard& board = boards[allyTeam];
			const int teams = engine->Game_getTeams(Id());
			for (int other = 0; other < teams; ++other) {
				if (other != team && !board.IsBot(other) && engine->Game_getTeamAllyTeam(Id(), other) == allyTeam) {
					sent[other] = engine->Game_getTeamResourceSent(Id(), other, metal);
				}
			}
		}
		const float received = engine->Game_getTeamResourceReceived(Id(), team, metal);
		if (received <= 0.f) {
			return;
		}
		const float ownPrice = OwnPrice();
		const float price = ownPrice > 0.f ? ownPrice : LeastPrice();
		for (int payer : sharing::Payers(received, sent, price)) {
			paid.insert(payer);
			Log("team " + std::to_string(payer) + " paid " + std::to_string(static_cast<int>(sent[payer])) + " metal");
			Event(events::Kind::payment_seen, frame)
				.Str("unit_kind", SECOND_TIER_BUILDER)
				.Int("payer", payer)
				.Str("by", "counters")
				.Num("sent", sent[payer])
				.Num("received", received)
				.Num("price", price);
		}
	}

	/* Whether the gift under way arrived: the builder is the receiver's, or
	 * the game refused it and the receiver waits for a later try. */
	void ConfirmGift(int frame)
	{
		if (sentUnit < 0) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		if (circuit->GetTeamUnit(sentUnit) == nullptr) {
			if (engine->Unit_getTeam(Id(), sentUnit) == sentTo) {
				givenUnits.Given(sentTo, {.id = sentUnit, .type = engine->Unit_getDef(Id(), sentUnit)});
				refusedInARow = 0;
				++given;
				Log("gave " + sentName + " " + std::to_string(sentUnit) + " to team " + std::to_string(sentTo));
				Event(events::Kind::unit_given, frame)
					.Str("unit_kind", SECOND_TIER_BUILDER)
					.Int("unit", sentUnit)
					.Str("unit_def", sentName)
					.Int("to", sentTo)
					.Str("to_role", sentRole)
					.Bool("paid", paid.contains(sentTo))
					.Int("made", made)
					.Int("given", given);
			}
			sentUnit = -1;  // or it died on the way
			return;
		}
		if (frame - sentFrame < sharing::GIFT_WITHIN) {
			return;
		}
		refusedUntil[sentTo] = frame + sharing::RETRY_AFTER;
		++refusedInARow;
		const bool givesUp = refusedInARow >= sharing::GIVE_UP_AFTER;
		Log("the game did not give " + sentName + " " + std::to_string(sentUnit) + " to team " + std::to_string(sentTo)
			+ (givesUp ? ": gives no more builders in this game" : ""));
		Event(events::Kind::unit_not_given, frame)
			.Str("unit_kind", SECOND_TIER_BUILDER)
			.Int("unit", sentUnit)
			.Str("unit_def", sentName)
			.Int("to", sentTo)
			.Bool("gives_up", givesUp);
		finished.push_back(sentUnit);  // for the next teammate, or to keep
		sentUnit = -1;
	}

	/* The given builders that died, or were captured: their receivers wait
	 * for another one. What a receiver paid was for the one it lost. */
	void FindLostGifts(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		// the engine says -1 for the side of a unit that is gone
		const auto lives = [&](const sharing::TypedUnit& unit) {
			return engine->Unit_getAllyTeam(Id(), unit.id) == allyTeam && engine->Unit_getDef(Id(), unit.id) == unit.type;
		};
		for (int receiver : givenUnits.TakeLosses(frame, lives)) {
			paid.erase(receiver);
			Log("the builder given to team " + std::to_string(receiver) + " is lost");
		}
	}

	void CollectBuilders()
	{
		const SSkirmishAICallback* engine = Engine();
		for (auto unitId = making.begin(); unitId != making.end();) {
			CCircuitUnit* unit = circuit->GetTeamUnit(*unitId);
			if (unit == nullptr || !Kind(unit->GetCircuitDef()->GetId()).builder) {
				unitId = making.erase(unitId);
			} else if (!engine->Unit_isBeingBuilt(Id(), *unitId)) {
				++made;
				finished.push_back(*unitId);
				unitId = making.erase(unitId);
			} else {
				++unitId;
			}
		}
	}

	/* The builders the team's factories finished: each goes to the next
	 * teammate that waits, or stays. One gift at a time, so that the next one
	 * sees what the last one changed. */
	void GiveBuilders(int frame)
	{
		const SSkirmishAICallback* engine = Engine();
		if (refusedInARow >= sharing::GIVE_UP_AFTER) {
			finished.clear();  // the game does not let the bot give: its builders stay
			return;
		}
		while (sentUnit < 0 && !finished.empty()) {
			const int unitId = finished.front();
			finished.erase(finished.begin());
			CCircuitUnit* unit = circuit->GetTeamUnit(unitId);
			if (unit == nullptr || engine->Unit_getTeam(Id(), unitId) != team
				|| engine->Unit_isBeingBuilt(Id(), unitId) || !Kind(unit->GetCircuitDef()->GetId()).builder) {
				continue;
			}
			bool holdsFactory = false;
			const std::map<int, Seen> seen = Teammates(holdsFactory);
			std::vector<sharing::Teammate> teammates;
			for (const auto& [other, teammate] : seen) {
				const auto refused = refusedUntil.find(other);
				sharing::Teammate row;
				row.team = other;
				row.backSeat = teammate.hasStart && sharing::IsBackSeat(RoleAt(teammate.x, teammate.z));
				row.distance = teammate.hasStart && started ? sharing::Distance(teammate.x, teammate.z, startX, startZ)
					: std::numeric_limits<float>::max();
				row.paid = paid.contains(other);
				row.holdsOne = teammate.hasBuilder;
				row.makesOwn = teammate.hasFactory;
				row.preparesOwn = teammate.techs && !teammate.hasFactory;
				row.served = givenUnits.Served(other, frame) || (refused != refusedUntil.end() && frame < refused->second);
				row.replaces = givenUnits.Replaces(other);
				teammates.push_back(row);
			}
			const int next = sharing::NextToServe(teammates);
			int held = 0;  // the builders the team keeps: not this one, nor those still to decide
			for (const auto& [ownId, own] : circuit->GetTeamUnits()) {
				const bool waits = std::ranges::find(finished, ownId) != finished.end();
				if (ownId != unitId && !waits && Kind(own->GetCircuitDef()->GetId()).builder && !engine->Unit_isBeingBuilt(Id(), ownId)) {
					++held;
				}
			}
			if (!sharing::Gives(made, held, next >= 0)) {
				continue;  // the team's own
			}
			if (!TransferFits(Id(), unitId, frame)) {
				finished.insert(finished.begin(), unitId);
				waitingForBudget = true;  // no recipient reservation or refusal timer yet
				return;
			}
			{
				const std::lock_guard<std::mutex> lock(boardsMutex);
				if (!boards[allyTeam].ReserveGift(frame, next)) {
					// another bot's builder is on its way there: decided again next second
					finished.insert(finished.begin(), unitId);
					break;
				}
			}
			if (!SendTransfer(Id(), unitId, next)) {
				// a team that is gone: not tried again for a while, and the builder for the next
				refusedUntil[next] = frame + sharing::RETRY_AFTER;
				finished.insert(finished.begin(), unitId);
				continue;
			}
			sentUnit = unitId;
			sentTo = next;
			sentFrame = frame;
			sentName = unit->GetCircuitDef()->GetDef()->GetName();
			const Seen& receiver = seen.at(next);
			sentRole = receiver.hasStart ? RoleAt(receiver.x, receiver.z) : std::string();
		}
	}

	/* Whether the payment under way left the team. Then it is the team's one
	 * payment; else the game refused it, and that teammate is not paid again
	 * for a while. */
	void ConfirmPayment(int frame)
	{
		if (payTo < 0) {
			return;
		}
		const SSkirmishAICallback* engine = Engine();
		sharing::MetalSecond second;
		second.gained = engine->Game_getTeamResourceIncome(Id(), team, metal) + engine->Game_getTeamResourceReceived(Id(), team, metal);
		second.spent = engine->Game_getTeamResourceUsage(Id(), team, metal);
		second.sent = engine->Game_getTeamResourceSent(Id(), team, metal);
		second.after = engine->Game_getTeamResourceCurrent(Id(), team, metal);
		const sharing::PaymentWatch::Outcome outcome = payWatch.Read(frame, second);
		if (outcome == sharing::PaymentWatch::Outcome::WAITING) {
			return;
		}
		if (outcome == sharing::PaymentWatch::Outcome::LEFT) {
			hasPaid = true;
			{
				const std::lock_guard<std::mutex> lock(boardsMutex);
				boards[allyTeam].Paid(team, payTo);
			}
			Log("paid team " + std::to_string(payTo) + " " + std::to_string(static_cast<int>(payAmount)) + " metal, the price of " + payFor);
			Event(events::Kind::payment_sent, frame)
				.Str("unit_kind", SECOND_TIER_BUILDER)
				.Str("unit_def", payFor)
				.Int("to", payTo)
				.Str("to_role", payRole)
				.Num("metal", payAmount)
				.Num("stored", payStored);
		} else {
			notPaidUntil[payTo] = frame + sharing::RETRY_AFTER;
			Log("the game did not send team " + std::to_string(payTo) + " the payment");
			Event(events::Kind::payment_not_sent, frame)
				.Str("unit_kind", SECOND_TIER_BUILDER)
				.Str("unit_def", payFor)
				.Int("to", payTo)
				.Num("metal", payAmount);
		}
		payTo = -1;
	}

	/* The team's one payment for its builder: to a teammate that started a
	 * second-tier factory, while the team has no second-tier builder, never
	 * had one and does not tech itself. It pays the price of the cheapest
	 * builder that teammate's factories make. */
	void Pay(int frame)
	{
		if (hasPaid || everHeldBuilder || payTo >= 0) {
			return;
		}
		for (const auto& [ownId, own] : circuit->GetTeamUnits()) {
			if (Kind(own->GetCircuitDef()->GetId()).builder) {
				everHeldBuilder = true;  // made or given: nothing left to pay for
				return;
			}
		}
		const SSkirmishAICallback* engine = Engine();
		const float stored = engine->Game_getTeamResourceCurrent(Id(), team, metal);
		if (LeastPrice() <= 0.f || stored < sharing::SpareFrom(LeastPrice())) {
			return;  // not enough for any builder: the team is not looked over
		}
		bool holdsFactory = false;
		const std::map<int, Seen> seen = Teammates(holdsFactory);
		if (holdsFactory) {
			return;
		}
		std::vector<sharing::Payee> payees;
		for (const auto& [other, teammate] : seen) {
			const auto refused = notPaidUntil.find(other);
			if (teammate.techs && (refused == notPaidUntil.end() || frame >= refused->second)) {
				sharing::Payee payee;
				payee.team = other;
				payee.techSeat = teammate.hasStart && RoleAt(teammate.x, teammate.z) == "tech";
				payee.distance = teammate.hasStart && started ? sharing::Distance(teammate.x, teammate.z, startX, startZ)
					: std::numeric_limits<float>::max();
				payees.push_back(payee);
			}
		}
		const int payee = sharing::PayTo(payees);
		if (payee < 0) {
			return;
		}
		const float room = sharing::Room(engine->Game_getTeamResourceCurrent(Id(), payee, metal),
			engine->Game_getTeamResourceStorage(Id(), payee, metal), engine->Game_getTeamResourceShare(Id(), payee, metal));
		const Seen& receiver = seen.at(payee);
		const float amount = sharing::Payment(stored, room, receiver.price);
		if (amount <= 0.f) {
			return;
		}
		{
			const std::lock_guard<std::mutex> lock(boardsMutex);
			if (!boards[allyTeam].Reserve(frame, payee, room, amount)) {
				return;  // another bot's payment fills the room: a later second
			}
		}
		SSendResourcesCommand command;
		command.resourceId = metal;
		command.amount = amount;
		command.receivingTeamId = payee;
		command.ret_isExecuted = false;
		engine->Engine_handleCommand(Id(), COMMAND_TO_ID_ENGINE, -1, COMMAND_SEND_RESOURCES, &command);
		if (!command.ret_isExecuted) {
			notPaidUntil[payee] = frame + sharing::RETRY_AFTER;  // a team that is gone
			return;
		}
		// the engine says it took the command, not that the game allowed the
		// payment: ConfirmPayment looks at the team's metal
		payTo = payee;
		payWatch = sharing::PaymentWatch(frame, stored, amount);
		payAmount = amount;
		payStored = stored;
		payFor = Name(receiver.makes);
		payRole = receiver.hasStart ? RoleAt(receiver.x, receiver.z) : std::string();
	}

	CCircuitAI* circuit;
	const DyingUnits& dyingUnits;  // of the team's own: the engine reports no ally's unit as destroyed
	std::function<void(const std::string&, const std::string&)> takeRole;
	bool on = false;
	int team = -1;
	int allyTeam = -1;
	int metal = -1;

	std::vector<sharing::Seat> seats;
	bool started = false;
	float startX = 0.f;
	float startZ = 0.f;
	bool roleDecided = false;
	std::map<int, sharing::Start> starts;  // the other teams of the side
	std::set<int> byCommander;             // those read from the commander

	std::unordered_map<int, DefKind> kinds;
	float leastPrice = -1.f;  // LeastPrice, not read yet
	std::set<int> making;       // builders in the team's factories
	std::vector<int> finished;  // made and not decided yet, in the order made
	int made = 0;
	int given = 0;
	bool waitingForBudget = false;  // finished.front() has priority on the next action
	int sentUnit = -1;  // the gift under way
	int sentTo = -1;
	int sentFrame = 0;
	std::string sentName;
	std::string sentRole;
	sharing::GivenUnits givenUnits;
	std::set<int> paid;  // the teammates whose payment is not answered, or whose builder lives
	size_t botPaymentsSeen = 0;  // of those on the board
	int lastPaymentCheck = -1;
	std::map<int, int> refusedUntil;

	int refusedInARow = 0;  // gifts the game did not carry out

	bool everHeldBuilder = false;
	bool hasPaid = false;
	int payTo = -1;  // the payment under way
	sharing::PaymentWatch payWatch;
	float payAmount = 0.f;
	float payStored = 0.f;
	std::string payRole;
	std::string payFor;  // the builder paid for, by its type's name
	std::map<int, int> notPaidUntil;
};

}  // namespace

std::unique_ptr<Sharer> StartSharing(CCircuitAI* circuit, const DyingUnits& dyingUnits,
	std::function<void(const std::string&, const std::string&)> takeRole)
{
	return std::make_unique<LiveSharer>(circuit, dyingUnits, std::move(takeRole));
}

}  // namespace reason8
