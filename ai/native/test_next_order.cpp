/* Tests of Choice.h, LiveEntities.h, OrderBook.h, ModelInputs.h, WorkTask.h
 * and, of NextOrder.h, the D-gun shots, the end of an order's commands, the
 * reaction delay's count and the stuck builders, without the engine.
 * ai/native/test.sh compiles and runs it (with jsoncpp's include path) before building
 * the library.
 *
 * GPL-2.0-or-later. */

#include "Budget.h"
#include "Choice.h"
#include "LiveEntities.h"
#include "ModelInputs.h"
#include "NextOrder.h"
#include "OrderBook.h"
#include "WorkTask.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using reason8::Answers;
using reason8::Choose;
using reason8::Mask;
using reason8::Outcome;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_next_order.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

bool Near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

bool Any(const std::string&) { return true; }

void MaskRemovesAndRescales()
{
	const Answers answers = {{"armmex", 0.2f}, {"reclaim", 0.3f}, {"armwin", 0.1f}, {"armlab", 0.f}};
	const Answers kept = Mask(answers, [](const std::string& name) { return name != "reclaim"; });
	EXPECT(kept.size() == 2);
	EXPECT(kept[0].name == "armmex" && Near(kept[0].probability, 2.f / 3.f));
	EXPECT(kept[1].name == "armwin" && Near(kept[1].probability, 1.f / 3.f));
	EXPECT(Mask(answers, [](const std::string&) { return false; }).empty());
}

void NoAnswersAndNothingPossible()
{
	EXPECT(Choose({}, Any, 0.5f).outcome == Outcome::NO_ANSWERS);
	const Answers answers = {{"assist", 1.f}};
	EXPECT(Choose(answers, [](const std::string&) { return false; }, 0.5f).outcome
		== Outcome::NOTHING_POSSIBLE);
}

void BelowThresholdNamesTheBest()
{
	Answers answers;
	for (int index = 0; index < 24; ++index) {
		answers.push_back({"unit" + std::to_string(index), index == 3 ? 1.1f : 1.f});
	}
	const reason8::Choice choice = Choose(answers, Any, 0.5f);
	EXPECT(choice.outcome == Outcome::BELOW_THRESHOLD);
	EXPECT(choice.chosen.name == "unit3");
	EXPECT(choice.candidates == 0);
}

void SamplesOnlyAboveTheThreshold()
{
	// after rescaling: a 0.50, b 0.30, c 0.11, d 0.05 (at 5%), e 0.04 (below 5%)
	const Answers answers = {{"a", 50.f}, {"b", 30.f}, {"c", 11.f}, {"d", 5.f}, {"e", 4.f}};
	std::map<std::string, int> drawn;
	const int draws = 9600;
	for (int index = 0; index < draws; ++index) {
		const float uniform = (index + 0.5f) / draws;
		const reason8::Choice choice = Choose(answers, Any, uniform);
		EXPECT(choice.outcome == Outcome::CHOSEN && choice.candidates == 4);
		++drawn[choice.chosen.name];
	}
	EXPECT(!drawn.contains("e"));
	// in proportion among the candidates: 0.50, 0.30, 0.11 and 0.05 of 0.96
	EXPECT(std::abs(drawn["a"] - 5000) <= 1);
	EXPECT(std::abs(drawn["b"] - 3000) <= 1);
	EXPECT(std::abs(drawn["c"] - 1100) <= 1);
	EXPECT(std::abs(drawn["d"] - 500) <= 1);
	// the ends of the range stay inside it
	EXPECT(Choose(answers, Any, 0.f).chosen.name == "a");
	EXPECT(Choose(answers, Any, 0.99999f).chosen.name == "d");
	EXPECT(Choose(answers, Any, 1.f).chosen.name == "d");
}

void TheMaskComesBeforeTheThreshold()
{
	// 0.04 is below the threshold, but becomes 0.08 once "assist" is removed
	const Answers answers = {{"assist", 0.5f}, {"armmex", 0.46f}, {"armwin", 0.04f}};
	int wind = 0;
	for (int index = 0; index < 100; ++index) {
		const reason8::Choice choice = Choose(answers, [](const std::string& name) { return name != "assist"; },
			(index + 0.5f) / 100);
		EXPECT(choice.candidates == 2);
		wind += choice.chosen.name == "armwin";
	}
	EXPECT(wind == 8);
}

void JobsAreKnown()
{
	EXPECT(reason8::IsJob("assist") && reason8::IsJob("resurrect"));
	EXPECT(!reason8::IsJob("armmex"));
}

double NumberOf(const reason8::Inputs& inputs, const std::string& name)
{
	const double* value = inputs.Number(name);
	return value == nullptr ? -1.0 : *value;
}

std::string NameOf(const reason8::Inputs& inputs, const std::string& name)
{
	const std::string* value = inputs.Name(name);
	return value == nullptr ? "(missing)" : *value;
}

void HistoryCountsStepsAndOrders()
{
	const std::set<std::string> types = {"mex", "win", "com", "other"};
	reason8::OrderHistory history;
	reason8::Inputs first;
	history.Fill(first, 7, types);
	EXPECT(NumberOf(first, "step_idx") == 0 && NumberOf(first, "decision_index") == 0);
	EXPECT(NameOf(first, "previous_1") == "<start>" && NameOf(first, "builder_previous") == "<start>");
	EXPECT(NumberOf(first, "ordered_mex") == 0 && NumberOf(first, "ordered_assist") == 0);

	history.Record(7, "armmex", 10);
	history.Record(8, "armmex", 16);  // 6 frames later: the same step
	history.Record(8, "armmex", 23);  // 7 frames later: a new step
	history.Record(7, "assist", 23);
	history.Record(9, "armlab", 23);  // a type not listed: other
	reason8::Inputs inputs;
	history.Fill(inputs, 8, types);
	EXPECT(NumberOf(inputs, "step_idx") == 4);
	EXPECT(NumberOf(inputs, "decision_index") == 5);
	EXPECT(NameOf(inputs, "previous_1") == "armlab");
	EXPECT(NameOf(inputs, "builder_previous") == "armmex");
	EXPECT(NumberOf(inputs, "ordered_mex") == 3);
	EXPECT(NumberOf(inputs, "ordered_other") == 1);
	EXPECT(NumberOf(inputs, "ordered_win") == 0);
	EXPECT(NumberOf(inputs, "ordered_assist") == 1);
	reason8::Inputs other;
	history.Fill(other, 7, types);
	EXPECT(NameOf(other, "builder_previous") == "assist");
}

void HistoryChainsRuns()
{
	// each order is compared with the one directly before it, so a run chains
	reason8::OrderHistory history;
	for (int frame = 0; frame <= 30; frame += 5) {
		history.Record(1, "armwin", frame);
	}
	EXPECT(history.Steps() == 1 && history.Orders() == 7);
}

void UnitDefIdsRunFromOneToTheCount()
{
	EXPECT(reason8::IsUnitDefId(1, 5));
	EXPECT(reason8::IsUnitDefId(5, 5));  // the last type, the one BARb's check drops
	EXPECT(!reason8::IsUnitDefId(0, 5));
	EXPECT(!reason8::IsUnitDefId(6, 5));
	EXPECT(!reason8::IsUnitDefId(-3, 5));
}

void TypesAndFactions()
{
	const std::set<std::string> types = {"lab", "com", "other"};
	EXPECT(reason8::UnitType("corlab") == "lab" && reason8::UnitType("legcom") == "com");
	EXPECT(reason8::UnitType("dbg_sphere") == "dbg_sphere");
	EXPECT(reason8::TypeOf("armlab", types) == "lab" && reason8::TypeOf("armvp", types) == "other");
	EXPECT(reason8::FactionOf("legcom") == "Legion" && reason8::FactionOf("armcom") == "Armada");
	EXPECT(reason8::FactionOf("xyz").empty());
}

void RoundedAsTheExportWrites()
{
	EXPECT(reason8::ExportRounded(533.997, -1) == 533.0);  // "%d" cuts
	EXPECT(reason8::ExportRounded(2.04, 1) == 2.0);
	EXPECT(reason8::ExportRounded(2.06, 1) == 2.1);
	EXPECT(reason8::ExportRounded(30.5, 0) == 30.0);  // printf rounds half to even
	EXPECT(reason8::ExportRounded(38.0055, 0) == 38.0);
}

void EndedAtOnceIsShortAndEmpty()
{
	using reason8::CARRIED_OUT_FRAMES;
	using reason8::EndedAtOnce;
	EXPECT(EndedAtOnce("armmex", false, 0));
	EXPECT(EndedAtOnce("armmex", false, CARRIED_OUT_FRAMES - 1));
	EXPECT(!EndedAtOnce("armmex", false, CARRIED_OUT_FRAMES));  // lasted: carried out, then ended
	EXPECT(!EndedAtOnce("armwin", true, 5));  // a build finished: helped finish it
	EXPECT(EndedAtOnce("reclaim", true, 5));  // a job with nothing to do
	EXPECT(EndedAtOnce("assist", false, 0));
	EXPECT(!EndedAtOnce("assist", true, CARRIED_OUT_FRAMES * 60));
}

void AnOrderIsCarriedOutOnceItsTaskLasts()
{
	reason8::OrderBook book;
	using reason8::CARRIED_OUT_FRAMES;
	EXPECT(!book.Chosen(1, "armmex", 100).has_value());
	EXPECT(!book.Chosen(2, "assist", 110).has_value());
	EXPECT(book.Due(100 + CARRIED_OUT_FRAMES - 1).empty());
	const auto due = book.Due(110 + CARRIED_OUT_FRAMES);
	EXPECT(due.size() == 2 && due[0].unitId == 1 && due[1].unitId == 2);  // oldest first
	EXPECT(book.Due(1000).empty());  // once only

	// a builder deciding again while its order is pending carried it out
	book.Chosen(3, "armwin", 200);
	const auto previous = book.Chosen(3, "armmex", 210);
	EXPECT(previous.has_value() && previous->answer == "armwin" && previous->frame == 200);
	EXPECT(book.TakePending(3).has_value());
	EXPECT(!book.TakePending(3).has_value());
}

void TheHistoryHasAnOrderThatWasNotCarriedOut()
{
	reason8::OrderBook book;
	reason8::OrderHistory history;
	const std::set<std::string> types = {"mex", "win", "other"};
	book.Chosen(1, "armwin", 100);
	history.Record(1, "armwin", 100);  // as it is given, not a second later

	reason8::Inputs sameFrame;  // of another builder that decides next
	history.Fill(sameFrame, 2, types);
	EXPECT(*sameFrame.Name("previous_1") == "armwin" && *sameFrame.Number("ordered_win") == 1.);
	EXPECT(*sameFrame.Name("builder_previous") == reason8::START_ANSWER);

	EXPECT(book.Failed(1, "armwin", 105));  // its task ended at once
	reason8::Inputs afterwards;
	history.Fill(afterwards, 1, types);
	EXPECT(*afterwards.Name("builder_previous") == "armwin" && *afterwards.Number("decision_index") == 1.);
}

void AnOrderNotCarriedOutIsHeldBack()
{
	reason8::OrderBook book;
	using reason8::COOL_DOWN_FRAMES;
	book.Chosen(1, "assist", 100);
	EXPECT(book.Failed(1, "assist", 105));  // was pending: not carried out
	EXPECT(book.Due(1000).empty());
	EXPECT(book.HeldBack(1, "assist", 105));
	EXPECT(book.HeldBack(1, "assist", 105 + COOL_DOWN_FRAMES - 1));
	EXPECT(!book.HeldBack(1, "assist", 105 + COOL_DOWN_FRAMES));
	EXPECT(!book.HeldBack(2, "assist", 105));  // another builder
	EXPECT(!book.HeldBack(1, "reclaim", 105));  // another answer
	EXPECT(book.HeldBackAnswers(1, 106) == std::vector<std::string>{"assist"});
	// released when what kept it from being carried out changed: a target came
	reason8::OrderBook released = book;
	released.Release(1, "assist");
	released.Release(9, "assist");  // a builder with nothing held back
	EXPECT(!released.HeldBack(1, "assist", 106));

	// a failure of another answer leaves the pending order alone
	book.Chosen(1, "armmex", 200);
	EXPECT(!book.Failed(1, "armwin", 200));
	EXPECT(book.Due(200 + reason8::CARRIED_OUT_FRAMES).size() == 1);
}

void AGoneBuildersHeldBackAnswersDoNotPassToTheNextUnitOfItsId()
{
	reason8::OrderBook book;
	book.Failed(1, "assist", 100);
	book.Failed(1, "armmex", 100);
	book.Failed(2, "assist", 100);
	book.Chosen(1, "armwin", 101);
	book.ReleaseAll(1);
	book.ReleaseAll(9);  // a unit with nothing held back
	EXPECT(book.HeldBackAnswers(1, 102).empty());
	EXPECT(book.HeldBack(2, "assist", 102));  // another builder's stay
	EXPECT(book.TakePending(1).has_value());  // what became of its last order is still to be reported
}

void HeldBackAnswersAreNotChosen()
{
	reason8::OrderBook book;
	book.Failed(7, "assist", 0);
	const Answers answers = {{"assist", 0.8f}, {"armmex", 0.2f}};
	const auto choice = Choose(answers, [&](const std::string& answer) { return !book.HeldBack(7, answer, 10); }, 0.f);
	EXPECT(choice.outcome == Outcome::CHOSEN && choice.chosen.name == "armmex");
	EXPECT(Near(choice.possible.front().probability, 1.f));  // rescaled without it
}

/* What the library does when the order chosen cannot be given: it is held back
 * and the choice drawn again from the same answers without it, as if the mask had
 * removed it (NextOrders::DecideWithout). */
void AnOrderNotGivenIsHeldBackUntilTheNextDecision()
{
	reason8::OrderBook book;
	book.Failed(5, "reclaim", 100, reason8::NOT_GIVEN_FRAMES);  // no target: nothing was sent
	EXPECT(book.HeldBack(5, "reclaim", 100 + reason8::NOT_GIVEN_FRAMES - 1));
	EXPECT(!book.HeldBack(5, "reclaim", 100 + reason8::NOT_GIVEN_FRAMES));
	// an order given that ended at once keeps its longer hold
	book.Failed(5, "assist", 100);
	book.Failed(5, "assist", 110, reason8::NOT_GIVEN_FRAMES);
	EXPECT(book.HeldBack(5, "assist", 100 + reason8::COOL_DOWN_FRAMES - 1));
}

void AnAnswerNeverTriedIsNotHeldBack()
{
	reason8::OrderBook book;
	book.Chosen(5, "armwin", 100);
	EXPECT(book.Dropped(5, "armwin"));
	EXPECT(!book.HeldBack(5, "armwin", 100));  // the fallback may still try it
	EXPECT(!book.TakePending(5));
	EXPECT(!book.Dropped(5, "armwin"));
}

void AChoiceIsDrawnAgainWithoutWhatCannotBeGiven()
{
	reason8::OrderBook book;
	const Answers answers = {{"repair", 0.5f}, {"resurrect", 0.46f}, {"reclaim", 0.04f}};
	const auto possible = [&](const std::string& answer) { return !book.HeldBack(5, answer, 100); };
	const auto first = Choose(answers, possible, 0.f);
	EXPECT(first.outcome == Outcome::CHOSEN && first.chosen.name == "repair");
	book.Chosen(5, first.chosen.name, 100);
	EXPECT(book.Failed(5, "repair", 100));  // no target: never given
	const auto again = Choose(answers, possible, 0.f);
	EXPECT(again.outcome == Outcome::CHOSEN && again.chosen.name == "resurrect");
	EXPECT(Near(again.possible.front().probability, 0.92f));  // rescaled without repair
	EXPECT(again.candidates == 2);  // reclaim reaches the threshold once repair is out

	// nothing is left once the only answer cannot be given
	const Answers one = {{"assist", 1.f}};
	book.Failed(6, "assist", 200);
	const auto none = Choose(one, [&](const std::string& answer) { return !book.HeldBack(6, answer, 200); }, 0.f);
	EXPECT(none.outcome == Outcome::NOTHING_POSSIBLE);
}

void BudgetRefusalStopsDecisionWithoutHoldingBack()
{
	// Normal refusal in the same decision redraws and holds back the refused answer.
	const reason8::FailureAction normalRedraw = reason8::DecisionFailure(true, false);
	EXPECT(normalRedraw.continueDecision);
	EXPECT(normalRedraw.holdFrames == reason8::NOT_GIVEN_FRAMES);
	EXPECT(std::string(normalRedraw.then) == "drawn again");

	// Normal refusal outside the same decision stops and waits, still holding back.
	const reason8::FailureAction differentDecision = reason8::DecisionFailure(false, false);
	EXPECT(!differentDecision.continueDecision);
	EXPECT(differentDecision.holdFrames == reason8::NOT_GIVEN_FRAMES);
	EXPECT(std::string(differentDecision.then) == "waits");

	// Search-budget refusal stops redrawing, does not hold back, and waits.
	const reason8::FailureAction budgetStop = reason8::DecisionFailure(true, true);
	EXPECT(!budgetStop.continueDecision);
	EXPECT(budgetStop.holdFrames == 0);
	EXPECT(std::string(budgetStop.then) == "waits");

	// Fallback behaves the same: normal refusal tries the next fallback, budget refusal waits.
	const reason8::FailureAction fallbackContinue = reason8::FallbackFailure(false);
	EXPECT(fallbackContinue.continueDecision);
	EXPECT(fallbackContinue.holdFrames == reason8::NOT_GIVEN_FRAMES);
	EXPECT(std::string(fallbackContinue.then) == "the next one falls back");

	const reason8::FailureAction fallbackStop = reason8::FallbackFailure(true);
	EXPECT(!fallbackStop.continueDecision);
	EXPECT(fallbackStop.holdFrames == 0);
	EXPECT(std::string(fallbackStop.then) == "waits");

	// Draw 1 ("corafus") fails with no site -> held back and redrawn.
	// Draw 2 ("corgant") fails with search-budget refusal -> pending cleared, not held back,
	// so after waiting 30 frames the builder can retry "corgant" while "corafus" stays held back.
	reason8::OrderBook book;
	const Answers answers = {{"corafus", 0.5f}, {"corgant", 0.35f}, {"assist", 0.15f}};
	const int decisionFrame = 1000;
	const auto first = Choose(
		answers, [&](const std::string& answer) { return !book.HeldBack(9, answer, decisionFrame); }, 0.f);
	EXPECT(first.outcome == Outcome::CHOSEN && first.chosen.name == "corafus");
	book.Chosen(9, first.chosen.name, decisionFrame);
	EXPECT(book.Failed(9, "corafus", decisionFrame, normalRedraw.holdFrames));

	const auto second = Choose(
		answers, [&](const std::string& answer) { return !book.HeldBack(9, answer, decisionFrame); }, 0.f);
	EXPECT(second.outcome == Outcome::CHOSEN && second.chosen.name == "corgant");
	book.Chosen(9, second.chosen.name, decisionFrame);
	EXPECT(book.Failed(9, "corgant", decisionFrame, budgetStop.holdFrames));
	EXPECT(!book.TakePending(9));
	EXPECT(!book.HeldBack(9, "corgant", decisionFrame));
	EXPECT(book.HeldBack(9, "corafus", decisionFrame + 30));
	EXPECT(!book.HeldBack(9, "corgant", decisionFrame + 30));

	// Retry 30 frames later with a fresh budget picks "corgant" directly.
	const auto retry = Choose(
		answers, [&](const std::string& answer) { return !book.HeldBack(9, answer, decisionFrame + 30); }, 0.f);
	EXPECT(retry.outcome == Outcome::CHOSEN && retry.chosen.name == "corgant");
}

void DyingUnitsAreExcludedFromCountsBuildPowerAndEntities()
{
	reason8::DyingUnits dying;
	dying.Destroyed(10, 100);
	dying.Destroyed(20, 100);

	// friendly: dying by destruction event (even with positive health) or health <= 0 (allied death script)
	EXPECT(!reason8::IsAliveFriendly(10, 100, 120.f, dying));
	EXPECT(!reason8::IsAliveFriendly(10, 100 + reason8::DYING_FRAMES, 120.f, dying));
	EXPECT(reason8::IsAliveFriendly(10, 100 + reason8::DYING_FRAMES + 1, 120.f, dying));
	EXPECT(!reason8::IsAliveFriendly(11, 120, 0.f, dying));
	EXPECT(!reason8::IsAliveFriendly(12, 120, -5.f, dying));
	EXPECT(reason8::IsAliveFriendly(13, 120, 50.f, dying));

	// counting friendly units, build power and policy entities leaves dying units out
	struct FakeUnit {
		int id;
		float health;
		float buildPower;
		float x;
	};
	const std::vector<FakeUnit> listed = {
		{10, 100.f, 100.f, 10.f},   // destroyed own builder still listed by engine
		{11, 0.f, 80.f, 20.f},      // dying builder with zero health
		{13, 200.f, 150.f, 30.f},   // alive builder
	};
	int finishedCount = 0;
	double buildPower = 0.0;
	std::vector<reason8::LiveUnit> entityUnits;
	for (const FakeUnit& candidate : listed) {
		if (!reason8::IsAliveFriendly(candidate.id, 120, candidate.health, dying)) {
			continue;
		}
		++finishedCount;
		buildPower += candidate.buildPower;
		reason8::LiveUnit live;
		live.id = candidate.id;
		live.x = candidate.x;
		entityUnits.push_back(live);
	}
	EXPECT(finishedCount == 1);
	EXPECT(buildPower == 150.0);
	reason8::PolicyInputs policyInputs;
	reason8::EntitySlots entitySlots;
	reason8::FillEntities(policyInputs, entitySlots, 0.f, 0.f, entityUnits, {}, {});
	EXPECT(entitySlots.units == 1 && entitySlots.unitIds[0] == 13);

	// Forget frees a reused id immediately; Prune drops ids no longer listed or expired
	dying.Forget(10);
	EXPECT(reason8::IsAliveFriendly(10, 120, 100.f, dying));
	dying.Prune(std::set<int>{20}, 150);
	EXPECT(dying.Size() == 1 && dying.IsDying(20, 150));
	dying.Prune(std::set<int>{}, 160);
	EXPECT(dying.Size() == 0);
}

void ABuilderIsSentToNoDyingUnitAndNotToItself()
{
	constexpr int BUILDER = 1;
	constexpr int FRAME = 120;
	reason8::DyingUnits dying;
	dying.Destroyed(3, FRAME - 1);
	const auto canBeSentTo = [&](int target, float health) {
		return reason8::CanBeSentTo(target, BUILDER, FRAME, health, dying);
	};
	EXPECT(canBeSentTo(2, 50.f));
	EXPECT(canBeSentTo(2, 0.1f));  // a frame just started
	EXPECT(!canBeSentTo(2, 0.f) && !canBeSentTo(2, -5.f));  // its health would pass for damage to repair
	EXPECT(!canBeSentTo(3, 50.f));  // it destroyed itself, and kept its health
	EXPECT(!canBeSentTo(BUILDER, 50.f));
}

void EnemyExtractorsAreRememberedOnMetalSpots()
{
	namespace policy = reason8::policy;
	auto makeSpots = []() {
		std::vector<reason8::LiveSpot> spots(2);
		spots[0] = {0, 1000.f, 500.f, 2.f, policy::SPOT_FREE};
		spots[1] = {1, 2000.f, 500.f, 2.f, policy::SPOT_FREE};
		return spots;
	};
	auto markWith = [&](const reason8::EnemyExtractors& remembered,
		const std::vector<reason8::Extractor>& friendly) {
		std::vector<reason8::LiveSpot> spots = makeSpots();
		std::vector<reason8::Extractor> all = friendly;
		remembered.AppendTo(all);
		reason8::MarkSpots(spots, all);
		return spots;
	};

	reason8::EnemyExtractors remembered;
	// (a) spotted then leaves sight/radar -> spot stays enemy-held
	remembered.Seen(100, 1010.f, 500.f);
	remembered.Seen(101, 2005.f, 500.f);
	remembered.LeftSight(100, 300);
	remembered.PresentInSight(std::set<int>{}, 300);
	auto spots = markWith(remembered, {});
	EXPECT(spots[0].state == policy::SPOT_ENEMY && spots[1].state == policy::SPOT_ENEMY);

	// stale LOS map right after leaving sight does not falsely clear it
	remembered.ForgetGone(300 - reason8::SNAPSHOT_FRAMES, [](float, float) { return true; });
	EXPECT(remembered.Size() == 2);

	// (b) spot re-entered in sight with no enemy extractor -> spot clears; other spot untouched
	remembered.ForgetGone(300, [](float x, float) { return x < 1500.f; });
	spots = markWith(remembered, {});
	EXPECT(spots[0].state == policy::SPOT_FREE && spots[1].state == policy::SPOT_ENEMY);

	// unit destroyed clears its spot immediately
	remembered.Forget(101);
	spots = markWith(remembered, {});
	EXPECT(spots[1].state == policy::SPOT_FREE);

	// (c) friendly extractor built on an enemy-remembered spot overrides it as friendly
	remembered.Seen(102, 1000.f, 500.f);
	remembered.LeftSight(102, 600);
	spots = markWith(remembered, {{1000.f, 500.f, policy::SPOT_OWN}});
	EXPECT(spots[0].state == policy::SPOT_OWN);
	spots = markWith(remembered, {{1000.f, 500.f, policy::SPOT_ALLY}});
	EXPECT(spots[0].state == policy::SPOT_ALLY);
}

/* What the next orders read of the units, as they keep it for the rest of a frame. */
struct UnitsOfAFrame {
	int frame = reason8::NO_CACHED_FRAME;
	std::vector<int> units;

	const std::vector<int>& Read(const std::vector<int>& listed, int now, const reason8::DyingUnits& dying)
	{
		if (frame != now) {
			frame = now;
			units.clear();
			std::ranges::copy_if(listed, std::back_inserter(units),
				[&](int unitId) { return reason8::IsAliveFriendly(unitId, now, 100.f, dying); });
		}
		return units;
	}
};

void AUnitTheTeamGotIsAFriendInTheSameFrame()
{
	reason8::DyingUnits dying;
	reason8::EnemyExtractors enemyExtractors;
	enemyExtractors.Seen(30, 1000.f, 500.f);
	enemyExtractors.Seen(31, 2000.f, 500.f);
	UnitsOfAFrame friends, extractors;
	EXPECT((friends.Read({10}, 200, dying) == std::vector<int>{10}));
	EXPECT(extractors.Read({}, 200, dying).empty());

	EXPECT((friends.Read({10, 30}, 200, dying) == std::vector<int>{10}));  // not told yet
	reason8::BecameFriendly(30, dying, enemyExtractors, friends.frame, extractors.frame);
	EXPECT((friends.Read({10, 30}, 200, dying) == std::vector<int>{10, 30}));
	EXPECT((extractors.Read({30}, 200, dying) == std::vector<int>{30}));

	std::vector<reason8::Extractor> remembered;
	enemyExtractors.AppendTo(remembered);
	EXPECT(remembered.size() == 1 && remembered[0].x == 2000.f);  // the other one is still the enemy's
}

void AnExtractorAnAllyLostIsTheEnemysInTheSameFrame()
{
	namespace policy = reason8::policy;
	reason8::DyingUnits dying;
	reason8::EnemyExtractors enemyExtractors;
	UnitsOfAFrame friends, alliedExtractors, enemies;
	const auto spotState = [&](const std::vector<int>& alliedListed) {
		std::vector<reason8::Extractor> extractors;
		for (const int unitId : alliedExtractors.Read(alliedListed, 200, dying)) {
			extractors.push_back({unitId * 100.f, 500.f, policy::SPOT_ALLY});
		}
		enemyExtractors.AppendTo(extractors);
		std::vector<reason8::LiveSpot> spots = {{0, 3000.f, 500.f, 2.f, policy::SPOT_FREE}};
		reason8::MarkSpots(spots, extractors);
		return spots[0].state;
	};
	EXPECT((friends.Read({10, 30}, 200, dying) == std::vector<int>{10, 30}));
	EXPECT(enemies.Read({}, 200, dying).empty());
	EXPECT(spotState({30}) == policy::SPOT_ALLY);

	reason8::EnemyCameIntoSight(enemies.frame, friends.frame, alliedExtractors.frame);
	enemyExtractors.Seen(30, 3000.f, 500.f);
	EXPECT((friends.Read({10}, 200, dying) == std::vector<int>{10}));
	EXPECT((enemies.Read({30}, 200, dying) == std::vector<int>{30}));
	EXPECT(spotState({}) == policy::SPOT_ENEMY);
}

void AUnitTheTeamGotIsNotDyingWhateverHadItsId()
{
	reason8::DyingUnits dying;
	reason8::EnemyExtractors enemyExtractors;
	dying.Destroyed(30, 100);
	dying.Destroyed(31, 100);
	UnitsOfAFrame friends;
	EXPECT(friends.Read({30, 31}, 150, dying).empty());

	reason8::BecameFriendly(30, dying, enemyExtractors, friends.frame);
	EXPECT((friends.Read({30, 31}, 150, dying) == std::vector<int>{30}));
	dying.Destroyed(30, 160);  // now it dies itself
	EXPECT(friends.Read({30, 31}, 161, dying).empty());
}

void NearestMatchesStableSortIncludingTiesAndLargeInputs()
{
	struct Point {
		float x = 0.f;
		float z = 0.f;
	};
	auto referenceNearest = [](const std::vector<Point>& points, float x, float z, int limit) {
		if (limit <= 0 || points.empty()) {
			return std::vector<int>{};
		}
		std::vector<float> squared(points.size());
		for (std::size_t index = 0; index < points.size(); ++index) {
			const float dx = points[index].x - x;
			const float dz = points[index].z - z;
			squared[index] = dx * dx + dz * dz;
		}
		std::vector<int> order(points.size());
		std::iota(order.begin(), order.end(), 0);
		std::ranges::stable_sort(order, [&](int a, int b) { return squared[a] < squared[b]; });
		if (static_cast<int>(order.size()) > limit) {
			order.resize(limit);
		}
		return order;
	};

	// Empty input and zero limit
	EXPECT(reason8::Nearest(std::vector<Point>{}, 10.f, 20.f, 256).empty());
	EXPECT(reason8::Nearest(std::vector<Point>{{1.f, 2.f}}, 0.f, 0.f, 0).empty());

	// N <= limit (smaller and equal), with ties
	const std::vector<Point> few = {
		{10.f, 0.f}, {0.f, 10.f}, {-10.f, 0.f}, {5.f, 0.f}, {0.f, -5.f},
	};
	EXPECT(reason8::Nearest(few, 0.f, 0.f, 10) == referenceNearest(few, 0.f, 0.f, 10));
	EXPECT(reason8::Nearest(few, 0.f, 0.f, 5) == referenceNearest(few, 0.f, 0.f, 5));

	// Ties straddling the limit boundary must preserve original index order
	const std::vector<Point> tied = {
		{10.f, 0.f}, {0.f, 10.f}, {-10.f, 0.f}, {0.f, -10.f}, {1.f, 0.f}, {10.f, 0.f},
	};
	const std::vector<int> tiedResult = reason8::Nearest(tied, 0.f, 0.f, 3);
	EXPECT(tiedResult == referenceNearest(tied, 0.f, 0.f, 3));
	EXPECT((tiedResult == std::vector<int>{4, 0, 1}));

	// Large N = 30000 with limit = 256 and frequent distance ties (quantized grid)
	std::mt19937 rng(199);
	std::uniform_int_distribution<int> coordinate(-50, 50);
	std::vector<Point> large(30000);
	for (Point& point : large) {
		point.x = static_cast<float>(coordinate(rng) * 16);
		point.z = static_cast<float>(coordinate(rng) * 16);
	}
	EXPECT(reason8::Nearest(large, 64.f, -32.f, 256) == referenceNearest(large, 64.f, -32.f, 256));
}

void ReclaimAndReclaimUnitScoreSeparateTargetSlots()
{
	namespace policy = reason8::policy;
	reason8::EntitySlots slots;
	slots.units = 2;
	slots.unitIds[0] = 42;  // own structure
	slots.unitIds[1] = 99;
	slots.features = 2;
	slots.featureIds[0] = 42;  // same numeric ID as unit 42 in feature namespace
	slots.featureIds[1] = 77;

	std::vector<float> logits(policy::TARGETS, policy::NEGATIVE);
	logits[0] = 5.0f;                   // unit 42: highest overall
	logits[1] = 1.0f;                   // unit 99
	logits[policy::MAX_UNITS + 0] = 2.0f;  // feature 42
	logits[policy::MAX_UNITS + 1] = 4.0f;  // feature 77: highest feature

	// "reclaim" masks out unit slots and picks feature 77 even though unit 42 has higher raw logit
	const reason8::TargetChoice featurePick = reason8::ScorePolicyTargets(
		"reclaim", logits, slots, {42, 42, 77}, {false, true, true});
	EXPECT(featurePick.chosen == 2);
	EXPECT(featurePick.seen == 2);
	EXPECT(featurePick.rank == 1);

	// "reclaim_unit" masks out feature slots and picks unit 42 even though feature 77 is present
	const reason8::TargetChoice unitPick = reason8::ScorePolicyTargets(
		"reclaim_unit", logits, slots, {42, 99, 77}, {false, false, true});
	EXPECT(unitPick.chosen == 0);
	EXPECT(unitPick.seen == 2);
	EXPECT(unitPick.rank == 1);

	// "reclaim_unit" returns -1 when no candidate unit is in the policy's slots (never blindly falls back)
	const reason8::TargetChoice unseenUnit = reason8::ScorePolicyTargets(
		"reclaim_unit", logits, slots, {555}, {false});
	EXPECT(unseenUnit.chosen == -1);
	EXPECT(unseenUnit.seen == 0);

	// "reclaim_unit" rejects rank > 1 candidates so filtered-out top units never spill onto other own structures
	const reason8::TargetChoice spillUnit = reason8::ScorePolicyTargets(
		"reclaim_unit", logits, slots, {99}, {false});
	EXPECT(spillUnit.chosen == -1);
	EXPECT(spillUnit.seen == 1);
	EXPECT(spillUnit.rank == 0);

	// Tail rolls, holdbacks, and non-finite inputs must not trigger reclaim_unit;
	// only a top-1 pre-holdback choice passes IsTopChoiceBeforeHoldback.
	const reason8::Answers tailAnswers = {
		{"assist", 0.55f}, {"reclaim_unit", 0.15f}, {"armwin", 0.30f},
	};
	EXPECT(!reason8::IsTopChoiceBeforeHoldback(tailAnswers, [](const std::string&) { return true; },
		"reclaim_unit", 0.05f));
	const reason8::Answers topAnswers = {
		{"reclaim_unit", 0.45f}, {"assist", 0.35f}, {"armwin", 0.20f},
	};
	EXPECT(reason8::IsTopChoiceBeforeHoldback(topAnswers, [](const std::string&) { return true; },
		"reclaim_unit", 0.05f));
	const reason8::Answers maskedOutTop = {
		{"armalab", 0.70f}, {"reclaim_unit", 0.20f}, {"armwin", 0.10f},
	};
	EXPECT(reason8::IsTopChoiceBeforeHoldback(
		maskedOutTop, [](const std::string& name) { return name != "armalab"; }, "reclaim_unit", 0.05f));
	const reason8::Answers badNumbers = {
		{"armwin", std::numeric_limits<float>::infinity()},
		{"assist", std::numeric_limits<float>::quiet_NaN()},
		{"reclaim_unit", -0.2f},
	};
	EXPECT(!reason8::IsTopChoiceBeforeHoldback(badNumbers, [](const std::string&) { return true; },
		"reclaim_unit", 0.05f));
}

void V5ScalarsAndHistoryNormalizationMatchPython()
{
	const std::vector<reason8::UnfinishedStructure> structures = {
		{1000.0, 50},  // heavy, 500 metal remaining
		{400.0, 25},   // light, 300 metal remaining
		{2000.0, 100}, // already at 100%, ignored
	};
	const reason8::UnfinishedBuildScalars scalars = reason8::ComputeUnfinishedScalars(structures, 20.0);
	EXPECT(std::abs(scalars.metalRemaining - 800.0) < 1e-6);
	EXPECT(scalars.heavyCount == 1);
	EXPECT(std::abs(scalars.metalSeconds - 40.0) < 1e-6);

	// Low/zero metal income clamps denominator to 1.0
	const reason8::UnfinishedBuildScalars lowIncome = reason8::ComputeUnfinishedScalars(structures, 0.2);
	EXPECT(std::abs(lowIncome.metalSeconds - 800.0) < 1e-6);

	// OrderHistory ignores stay_idle and normalizes reclaim_unit -> reclaim for v4/v5 parity
	reason8::OrderHistory history;
	history.Record(10, "armmex", 30);
	history.Record(20, "stay_idle", 60);
	EXPECT(history.Steps() == 1 && history.Orders() == 1);
	history.Record(10, "reclaim_unit", 90);
	EXPECT(history.Steps() == 2 && history.Orders() == 2);

	reason8::Inputs filled;
	history.Fill(filled, 10, {"mex", "other"});
	EXPECT(filled.Name("previous_1") != nullptr && *filled.Name("previous_1") == "reclaim");
	EXPECT(filled.Name("builder_previous") != nullptr && *filled.Name("builder_previous") == "reclaim");
	EXPECT(filled.Number("ordered_reclaim") != nullptr && *filled.Number("ordered_reclaim") == 1.0);
	EXPECT(filled.Number("ordered_other") != nullptr && *filled.Number("ordered_other") == 0.0);
	EXPECT(reason8::IsJob("reclaim_unit"));
}

void NeutralMapContactsFollowOwnershipUntilDestruction()
{
	using reason8::NeutralContact;
	using reason8::NeutralMapContact;
	// Team 3 sees team 2's planes, including a plane still on its pad.
	EXPECT(NeutralMapContact(2, 3, 16, false) == NeutralContact::VISIBLE);
	EXPECT(NeutralMapContact(3, 3, 16, false) == NeutralContact::SKIP);
	EXPECT(NeutralMapContact(16, 3, 16, false) == NeutralContact::SKIP);
	EXPECT(NeutralMapContact(-1, 3, 16, false) == NeutralContact::RADAR);
	EXPECT(NeutralMapContact(2, 3, 16, true) == NeutralContact::SKIP);
	EXPECT(NeutralMapContact(-1, 3, 16, true) == NeutralContact::SKIP);
}

void NeutralUnitsOfTheEnemyAreKeptByTheirAllyTeam()
{
	using reason8::IsNeutralEnemy;
	constexpr int GAIA = 16;
	constexpr bool ALLIED = true;
	// an enemy nanoframe or crashing aircraft in sight, of team 9
	EXPECT(IsNeutralEnemy(!ALLIED, 9, GAIA));
	// one on radar only: the engine tells neither its team nor its ally team
	EXPECT(IsNeutralEnemy(!ALLIED, -1, GAIA));
	// a teammate's, or one of an ally team the engine counts as allied though its
	// number differs, which the engine lists whatever the team sees
	EXPECT(!IsNeutralEnemy(ALLIED, 2, GAIA));
	EXPECT(!IsNeutralEnemy(ALLIED, 12, GAIA));
	// Gaia's in sight: critters, ruins
	EXPECT(!IsNeutralEnemy(!ALLIED, GAIA, GAIA));
}

void GlobalAwarenessScalarsMatchPython()
{
	using reason8::GlobalAwarenessUnit;
	enum Side { ENEMY, ALLY };
	const auto visibleGroundUnit = [](Side side, double metalCost) {
		return GlobalAwarenessUnit{.isEnemy = side == ENEMY, .inSight = true, .moves = true,
			.isArmed = true, .metalCost = metalCost};
	};
	const auto visibleAircraft = [](Side side, double metalCost) {
		return GlobalAwarenessUnit{.isEnemy = side == ENEMY, .inSight = true, .moves = true,
			.canFly = true, .isArmed = true, .metalCost = metalCost};
	};
	const auto visibleDefense = [](Side side, double metalCost) {
		return GlobalAwarenessUnit{.isEnemy = side == ENEMY, .inSight = true, .isArmed = true,
			.metalCost = metalCost};
	};
	const auto visibleUnarmedStructure = [](Side side, double metalCost) {
		return GlobalAwarenessUnit{.isEnemy = side == ENEMY, .inSight = true, .metalCost = metalCost};
	};

	const std::vector<GlobalAwarenessUnit> units = {
		// Seen enemies (in LOS)
		visibleGroundUnit(ENEMY, 499.9),         // light mobile
		visibleGroundUnit(ENEMY, 500.0),         // heavy mobile (lower bound)
		visibleGroundUnit(ENEMY, 2999.9),        // heavy mobile (upper bound)
		visibleGroundUnit(ENEMY, 3000.0),        // t3 mobile (lower bound)
		visibleAircraft(ENEMY, 600.0),           // air (excluded from mobile_*)
		visibleDefense(ENEMY, 440.0),            // armed static defense
		visibleUnarmedStructure(ENEMY, 155.0),   // unarmed static (metal only)
		// Radar-only enemies
		{.isEnemy = true},
		{.isEnemy = true, .moves = true, .isArmed = true, .metalCost = 999.0},
		// Allies
		visibleGroundUnit(ALLY, 499.9),          // light mobile
		visibleGroundUnit(ALLY, 500.0),          // heavy mobile
		visibleGroundUnit(ALLY, 3000.0),         // t3 mobile
		visibleAircraft(ALLY, 600.0),            // air
		visibleDefense(ALLY, 440.0),             // armed static -> combat metal
		visibleUnarmedStructure(ALLY, 155.0),    // unarmed static -> excluded from combat metal
		visibleGroundUnit(ALLY, -10.0),          // negative cost clamps to 0, counts as light
	};
	const reason8::GlobalAwarenessScalars scalars = reason8::ComputeGlobalAwarenessScalars(units);
	EXPECT(scalars.enemySeenMobileLight == 1);
	EXPECT(scalars.enemySeenMobileHeavy == 2);
	EXPECT(scalars.enemySeenMobileT3 == 1);
	EXPECT(scalars.enemySeenAir == 1);
	EXPECT(scalars.enemySeenDefense == 1);
	EXPECT(std::abs(scalars.enemySeenMetal - (499.9 + 500.0 + 2999.9 + 3000.0 + 600.0 + 440.0 + 155.0)) < 1e-6);
	EXPECT(scalars.enemyRadarCount == 2);
	EXPECT(scalars.allyMobileLight == 2);
	EXPECT(scalars.allyMobileHeavy == 1);
	EXPECT(scalars.allyMobileT3 == 1);
	EXPECT(scalars.allyAir == 1);
	EXPECT(std::abs(scalars.allyCombatMetal - (499.9 + 500.0 + 3000.0 + 600.0 + 440.0)) < 1e-6);

	reason8::Inputs filled;
	scalars.Fill(filled);
	EXPECT(NumberOf(filled, "enemy_seen_mobile_light") == 1.0);
	EXPECT(NumberOf(filled, "enemy_seen_mobile_heavy") == 2.0);
	EXPECT(NumberOf(filled, "enemy_seen_mobile_t3") == 1.0);
	EXPECT(NumberOf(filled, "enemy_seen_air") == 1.0);
	EXPECT(NumberOf(filled, "enemy_seen_defense") == 1.0);
	EXPECT(std::abs(NumberOf(filled, "enemy_seen_metal") - 8194.8) < 1e-6);
	EXPECT(NumberOf(filled, "enemy_radar_count") == 2.0);
	EXPECT(NumberOf(filled, "ally_mobile_light") == 2.0);
	EXPECT(NumberOf(filled, "ally_mobile_heavy") == 1.0);
	EXPECT(NumberOf(filled, "ally_mobile_t3") == 1.0);
	EXPECT(NumberOf(filled, "ally_air") == 1.0);
	EXPECT(std::abs(NumberOf(filled, "ally_combat_metal") - 5039.9) < 1e-6);
}

using reason8::Command;
using reason8::DGunReach;
using reason8::DGunShot;
using reason8::End;
using reason8::JobTarget;
using reason8::OwnOrder;
using reason8::QueuedCommand;
using Step = DGunShot::Step;

constexpr int UNIT_LIMIT = 32000;
constexpr int SOLAR = -7;
constexpr QueuedCommand D_GUN_QUEUED{.id = reason8::MANUAL_FIRE_COMMAND_ID, .parameterCount = 1, .parameters = {900.f}};

OwnOrder Structure(float x, float z)
{
	OwnOrder order;
	order.command = Command::BUILD;
	order.pick = reason8::Pick::SITE;
	order.commandId = SOLAR;
	order.x = order.siteX = x;
	order.z = order.siteZ = z;
	return order;
}

OwnOrder Job(Command command, int targetId)
{
	OwnOrder order;
	order.command = command;
	order.commandId = reason8::EngineCommandId(command, 0);
	order.targetId = targetId;
	return order;
}

QueuedCommand QueuedBuild(float x, float z) { return {.id = SOLAR, .parameterCount = 3, .parameters = {x, 0.f, z}}; }

QueuedCommand QueuedJob(int id, float target) { return {.id = id, .parameterCount = 1, .parameters = {target}}; }

void OnlyACommanderWithADGunFires()
{
	EXPECT(reason8::FiresDGun(true, true));
	EXPECT(!reason8::FiresDGun(true, false));
	EXPECT(!reason8::FiresDGun(false, true));  // a decoy commander
	EXPECT(!reason8::FiresDGun(false, false));
}

void QueuedCommandsAreMatchedByTargetAndSite()
{
	const OwnOrder site = Structure(100.f, 200.f);
	EXPECT(reason8::IsQueuedAs(site, QueuedBuild(100.f, 200.f), UNIT_LIMIT));
	EXPECT(!reason8::IsQueuedAs(site, QueuedBuild(100.f, 216.f), UNIT_LIMIT));
	EXPECT(!reason8::IsQueuedAs(site, D_GUN_QUEUED, UNIT_LIMIT));

	for (const Command command : {Command::REPAIR, Command::HELP_BUILD, Command::RECLAIM_UNIT, Command::GUARD}) {
		const OwnOrder job = Job(command, 12);
		EXPECT(reason8::IsQueuedAs(job, QueuedJob(job.commandId, 12.f), UNIT_LIMIT));
		EXPECT(!reason8::IsQueuedAs(job, QueuedJob(job.commandId, 13.f), UNIT_LIMIT));
	}
	for (const Command command : {Command::RECLAIM, Command::RESURRECT}) {  // the queue has features after all unit ids
		const OwnOrder job = Job(command, 12);
		EXPECT(reason8::IsQueuedAs(job, QueuedJob(job.commandId, UNIT_LIMIT + 12.f), UNIT_LIMIT));
		EXPECT(!reason8::IsQueuedAs(job, QueuedJob(job.commandId, 12.f), UNIT_LIMIT));
	}
	EXPECT(!reason8::IsQueuedAs(Job(Command::WAIT, -1), QueuedCommand{}, UNIT_LIMIT));
}

void AShotWaitsForTheOrdersOwnCommands()
{
	OwnOrder order = Structure(100.f, 200.f);
	EXPECT(!reason8::MayDGun(order, 0, false, false));  // still on their way
	order.arrived = true;
	EXPECT(reason8::MayDGun(order, 0, false, false));
	EXPECT(!reason8::MayDGun(order, 0, false, true));  // the governor holds the rest of the batch
	EXPECT(!reason8::MayDGun(order, 0, true, false));  // the last shot is not over
	EXPECT(!reason8::MayDGun(order, std::nullopt, false, false));  // about to end, or a move replaced it

	const OwnOrder wait = Job(Command::WAIT, -1);
	EXPECT(reason8::MayDGun(wait, std::nullopt, false, false));
	EXPECT(!reason8::MayDGun(wait, std::nullopt, true, false));
	EXPECT(!reason8::MayDGun(wait, std::nullopt, false, true));
}

void AShotGivesTheRestOfTheBatchAgainOnce()
{
	const OwnOrder first = Job(Command::REPAIR, 12);
	const std::vector<OwnOrder> batch = {Structure(100.f, 200.f), Structure(148.f, 200.f)};
	const auto firstQueued = [&](const std::vector<QueuedCommand>& queued) {
		return reason8::FirstOrderQueued(first, batch, queued, UNIT_LIMIT);
	};
	const std::vector<QueuedCommand> whole = {
		QueuedJob(first.commandId, 12.f), QueuedBuild(100.f, 200.f), QueuedBuild(148.f, 200.f)};
	const std::vector<QueuedCommand> repaired(whole.begin() + 1, whole.end());
	EXPECT(firstQueued(whole) == 0);
	EXPECT(firstQueued(repaired) == 1);
	EXPECT(!firstQueued({D_GUN_QUEUED}).has_value());

	DGunShot shot;
	EXPECT(!shot.Active());
	shot.Fired(1000, *firstQueued(whole));
	EXPECT(shot.Active());
	EXPECT(shot.Follow({.frame = 1001, .held = true, .firstQueued = firstQueued(whole)}) == Step::NOTHING);
	EXPECT(shot.Follow({.frame = 1020, .firstQueued = firstQueued(repaired)}) == Step::NOTHING);
	EXPECT(!shot.ClearedQueue());  // an idle unit has finished its order until the shot arrives
	for (int frame = 1030; frame < 1200; ++frame) {
		EXPECT(shot.Follow({.frame = frame, .queued = true}) == Step::NOTHING);
		EXPECT(shot.ClearedQueue());
	}
	EXPECT(shot.Follow({.frame = 1200}) == Step::GIVE_AGAIN);
	EXPECT(shot.ClearedFrame() == 1030);
	EXPECT(shot.FirstLeft() == 1);  // not the repair, which was done before the shot arrived
	EXPECT(!shot.Active() && !shot.ClearedQueue());
}

void AShotOverWithinAFrameIsSeenByItsEnd()
{
	DGunShot shot;
	shot.Fired(1000, 0);
	EXPECT(shot.Follow({.frame = 1001, .firstQueued = 0}) == Step::NOTHING);
	shot.Finished(1002);
	EXPECT(shot.ClearedQueue());  // the idle event of the same frame is not the order's end
	EXPECT(shot.Follow({.frame = 1002, .reloading = true}) == Step::GIVE_AGAIN);
	EXPECT(shot.WentOff());

	DGunShot none;  // the shot of BARb's retreat task before the order
	none.Finished(1002);
	EXPECT(!none.Active() && !none.ClearedQueue());
}

void ARefusedShotLeavesTheOrderAlone()
{
	DGunShot shot;
	shot.Fired(1000, 0);
	EXPECT(shot.Follow({.frame = 1001, .held = true, .firstQueued = 0}) == Step::NOTHING);
	const int letGo = 1050;
	for (int frame = letGo; frame < letGo + reason8::LOST_FRAMES; ++frame) {
		EXPECT(shot.Follow({.frame = frame, .firstQueued = 0}) == Step::NOTHING);
		EXPECT(shot.Active());
	}
	EXPECT(shot.Follow({.frame = letGo + reason8::LOST_FRAMES, .firstQueued = 0}) == Step::NOTHING);
	EXPECT(!shot.Active() && !shot.ClearedQueue());
}

void AShotHeldUntilItExpiresIsWithdrawn()
{
	const int expires = 1000 + reason8::D_GUN_EXPIRES_FRAMES;
	DGunShot shot;
	shot.Fired(1000, 0);
	EXPECT(shot.Follow({.frame = expires - 1, .held = true, .firstQueued = 0}) == Step::NOTHING);
	EXPECT(shot.Follow({.frame = expires, .held = true, .firstQueued = 0}) == Step::WITHDRAW);
	EXPECT(shot.OnItsWay());  // the governor still has it to take back
}

/* A commander with a wait or an order, driven frame by frame through a shot as
 * NextOrder.cpp drives it. Returns the frame from which the order may end. */
int FrameOrderMayEnd(const OwnOrder& order, int arrives, int over, int letGo)
{
	DGunShot shot;
	shot.Fired(1000, 0);
	int frame = 1000;
	while (shot.Suspends(order)) {
		++frame;
		const Step step = shot.Follow({
			.frame = frame,
			.held = frame < letGo,
			.queued = frame >= arrives && frame < over,
			.reloading = frame == over,
		});
		if (step == Step::WITHDRAW) {
			shot = {};
		}
	}
	return frame;
}

void AWaitLastsUntilItsShotIsOver()
{
	const OwnOrder wait = Job(Command::WAIT, -1);
	const int never = 1000000;
	EXPECT(FrameOrderMayEnd(wait, 1030, 1060, 1010) == 1060);
	EXPECT(FrameOrderMayEnd(wait, never, never, 1010) == 1010 + reason8::LOST_FRAMES);  // refused
	EXPECT(FrameOrderMayEnd(wait, never, never, never) == 1000 + reason8::D_GUN_EXPIRES_FRAMES);  // held

	DGunShot shot;
	shot.Fired(1000, 0);
	EXPECT(!shot.Suspends(Structure(100.f, 200.f)));  // until the shot arrives, the order can end
	shot.Finished(1030);
	EXPECT(shot.Suspends(Structure(100.f, 200.f)));
	EXPECT(shot.Suspends(wait));
	EXPECT(!DGunShot().Suspends(wait));
}

void AnEnemyOutOfReachInterruptsAnOrderTwiceAtMost()
{
	OwnOrder order = Structure(100.f, 200.f);
	order.progressFrame = 1000;
	int frame = 1000;
	int shots = 0;
	for (DGunReach reach = DGunReach::SIGHT; reach != DGunReach::NONE && shots < 10; ++shots) {
		frame += 120;  // back at work, without progress
		DGunShot shot;
		shot.Fired(frame, 0);
		for (int left = reason8::D_GUN_EXPIRES_FRAMES; left > 0; --left) {
			EXPECT(shot.Follow({.frame = ++frame, .queued = true}) == Step::NOTHING);
		}
		EXPECT(shot.Follow({.frame = ++frame}) == Step::GIVE_AGAIN);
		EXPECT(!shot.WentOff());
		// it walked 300 after the enemy: not on the way to its site
		reason8::LeaveOutShot(order, shot, frame, 300.f * (shots + 1), 0.f);
		EXPECT(!reason8::Stuck(order, frame, order.lastX, order.lastZ, false));
		reach = reason8::ReachAfterShot(reach, shot.WentOff());
	}
	EXPECT(shots == 2);

	// the 2 x 120 frames before the shots count, the shots do not: 1 frame each to arrive
	const int stuck = frame + reason8::STUCK_FRAMES - 2 * 121;
	EXPECT(!reason8::Stuck(order, stuck - 1, order.lastX, order.lastZ, false));
	EXPECT(reason8::Stuck(order, stuck, order.lastX, order.lastZ, false));
}

void AShotThatWentOffKeepsTheReach()
{
	EXPECT(reason8::ReachAfterShot(DGunReach::SIGHT, true) == DGunReach::SIGHT);
	EXPECT(reason8::ReachAfterShot(DGunReach::SIGHT, false) == DGunReach::WEAPON);
	EXPECT(reason8::ReachAfterShot(DGunReach::WEAPON, true) == DGunReach::SIGHT);
	EXPECT(reason8::ReachAfterShot(DGunReach::WEAPON, false) == DGunReach::NONE);

	DGunShot shot;
	shot.Fired(1000, 0);
	EXPECT(shot.Follow({.frame = 1030, .queued = true}) == Step::NOTHING);
	EXPECT(shot.Follow({.frame = 1040, .queued = true, .reloading = true}) == Step::NOTHING);
	EXPECT(shot.Follow({.frame = 1100}) == Step::GIVE_AGAIN);  // loaded again by the end of a salvo
	EXPECT(shot.WentOff());
	shot.Fired(1200, 0);
	EXPECT(!shot.WentOff());  // the next shot is judged by itself
}

/* A commander whose orders the governor still holds, because another unit's
 * order took the only action of the second. */
class CommanderWithHeldOrders {
public:
	enum class Sent { OTHER_UNITS_ORDER, FIRE_STATE, ORDER, QUEUED_ORDER, SHOT, STOP, RETREAT_MOVE };

	CommanderWithHeldOrders()
	{
		Give(OTHER_UNIT, Sent::OTHER_UNITS_ORDER, true);
		throttle.Submit(frame, COMMANDER, KindOf(Sent::FIRE_STATE), false, false, Sent::FIRE_STATE);  // a setting
		Give(COMMANDER, Sent::ORDER, true);
		Give(COMMANDER, Sent::QUEUED_ORDER, false);
	}

	/* Ends the order whose commands are held. */
	void EndOrder(const OwnOrder& order, End end) { EndCommands(order, true, {}, end); }

	/* Ends a later order that gave no command but perhaps a `shot`. */
	void EndCommandlessOrder(const OwnOrder& order, End end, const DGunShot& shot = {})
	{
		EndCommands(order, false, shot, end);
	}

	void Shoot() { Give(COMMANDER, Sent::SHOT, true); }
	void Retreat() { Give(COMMANDER, Sent::RETREAT_MOVE, true); }

	/* What reaches the engine until all that is held has gone. */
	const std::vector<Sent>& SentInTheEnd()
	{
		while (throttle.Held() != 0) {
			throttle.Update(++frame);
		}
		return sent;
	}

private:
	static constexpr int COMMANDER = 1;
	static constexpr int OTHER_UNIT = 2;

	/* A kind for each command, all of them counted as actions. */
	static reason8::Kind KindOf(Sent command) { return static_cast<reason8::Kind>(command) + reason8::UPKEEP + 1; }

	void Give(int unitId, Sent command, bool replacesQueue)
	{
		throttle.Submit(frame, unitId, KindOf(command), replacesQueue, true, command);
	}

	void EndCommands(const OwnOrder& order, bool commandsSent, const DGunShot& shot, End end)
	{
		reason8::EndCommands(order, commandsSent, shot, end,
			[this] { throttle.WithdrawOrders(COMMANDER); },
			[this] { Give(COMMANDER, Sent::STOP, true); });
	}

	int frame = 0;
	std::vector<Sent> sent;
	reason8::Throttle<Sent> throttle{reason8::ActionCounter({{reason8::FRAMES_PER_SECOND, 1, 0}}), [this](Sent& command) {
		sent.push_back(command);
		return 0;
	}};
};

using Sent = CommanderWithHeldOrders::Sent;

void NoHeldOrderReachesABuilderAfterItEnded()
{
	for (const End end : {End::DONE, End::UNFINISHED, End::INTERRUPTED, End::NOTHING_STARTED, End::RETREATED}) {
		CommanderWithHeldOrders commander;
		commander.EndOrder(Structure(100.f, 200.f), end);
		// the retreat's first move comes only after its path is found
		EXPECT((commander.SentInTheEnd() == std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE}));
		commander.Retreat();
		EXPECT((commander.SentInTheEnd()
			== std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE, Sent::RETREAT_MOVE}));
	}
}

void TheStopOfAnEndedOrderIsNotWithdrawnWithIt()
{
	const std::vector<std::pair<OwnOrder, End>> stopped{
		{Structure(100.f, 200.f), End::STUCK},
		{Job(Command::GUARD, 7), End::STUCK},
		{Job(Command::GUARD, 7), End::TIMED_OUT},
		{Job(Command::GUARD, 7), End::NOT_NEEDED},
	};
	for (const auto& [order, end] : stopped) {
		CommanderWithHeldOrders commander;
		commander.EndOrder(order, end);
		EXPECT((commander.SentInTheEnd()
			== std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE, Sent::STOP}));
	}
}

void AHeldStopOutlastsOrdersThatGaveNoCommand()
{
	const OwnOrder wait = Job(Command::WAIT, -1);
	const std::vector<std::pair<OwnOrder, End>> commandless{
		{wait, End::TIMED_OUT},
		{wait, End::RETREATED},
		{Job(Command::REPAIR, 7), End::NOTHING_STARTED},  // its target was gone when it was to be sent
	};
	for (const auto& [order, end] : commandless) {
		CommanderWithHeldOrders commander;
		commander.EndOrder(Structure(100.f, 200.f), End::STUCK);
		commander.EndCommandlessOrder(order, end);
		EXPECT((commander.SentInTheEnd()
			== std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE, Sent::STOP}));
	}
}

void AHeldShotOfAWaitIsWithdrawnWithIt()
{
	CommanderWithHeldOrders commander;
	commander.EndOrder(Structure(100.f, 200.f), End::DONE);
	DGunShot shot;
	shot.Fired(0, 0);
	commander.Shoot();
	commander.EndCommandlessOrder(Job(Command::WAIT, -1), End::RETREATED, shot);
	EXPECT((commander.SentInTheEnd() == std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE}));
}

void RetreatReplacesWorkAndHeldFireWithoutAStop()
{
	CommanderWithHeldOrders commander;
	commander.EndOrder(Structure(100.f, 200.f), End::DONE);
	commander.Shoot();
	DGunShot shot;
	shot.Fired(0, 0);
	commander.EndCommandlessOrder(Job(Command::WAIT, -1), End::RETREATED, shot);
	commander.Retreat();
	EXPECT((commander.SentInTheEnd()
		== std::vector<Sent>{Sent::OTHER_UNITS_ORDER, Sent::FIRE_STATE, Sent::RETREAT_MOVE}));
}

void JobsWhoseTargetNeedsNothingAreLeftOut()
{
	const JobTarget gone{};
	const JobTarget healthy{.exists = true, .ofTeam = true};
	const JobTarget damaged{.exists = true, .ofTeam = true, .damaged = true};
	const JobTarget frame{.exists = true, .ofTeam = true, .beingBuilt = true, .damaged = true};
	const JobTarget ofAnAlly{.exists = true, .beingBuilt = true};
	const JobTarget wreck{.exists = true, .resurrectable = true};
	for (const Command job : {Command::HELP_BUILD, Command::REPAIR, Command::RECLAIM_UNIT, Command::GUARD,
			Command::RECLAIM, Command::RESURRECT}) {
		EXPECT(!reason8::IsJobLeft(job, gone));
	}
	EXPECT(reason8::IsJobLeft(Command::REPAIR, damaged));
	EXPECT(!reason8::IsJobLeft(Command::REPAIR, healthy));
	EXPECT(!reason8::IsJobLeft(Command::REPAIR, frame));
	EXPECT(reason8::IsJobLeft(Command::HELP_BUILD, frame));
	EXPECT(reason8::IsJobLeft(Command::HELP_BUILD, ofAnAlly));
	EXPECT(!reason8::IsJobLeft(Command::HELP_BUILD, healthy));  // finished meanwhile
	for (const Command job : {Command::RECLAIM_UNIT, Command::GUARD}) {
		EXPECT(reason8::IsJobLeft(job, healthy));
		EXPECT(!reason8::IsJobLeft(job, ofAnAlly));  // given away meanwhile
	}
	EXPECT(reason8::IsJobLeft(Command::RECLAIM, wreck));
	EXPECT(reason8::IsJobLeft(Command::RESURRECT, wreck));
	EXPECT(!reason8::IsJobLeft(Command::RESURRECT, JobTarget{.exists = true}));
}

void AnOrderGivenAgainIsNotIdle()
{
	OwnOrder order = Structure(100.f, 200.f);
	order.arrived = true;
	order.letGoFrame = 500;
	const std::vector<OwnOrder> batch;
	const int over = 1200;
	EXPECT(reason8::IsLost(order, over));  // before the shot an empty queue meant the end

	reason8::CommandsGiven(order, order.commandId);
	reason8::FollowCommands(order, batch, over + 1, false, {});
	EXPECT(!reason8::IsLost(order, over + 1));  // on its way to the engine
	reason8::FollowCommands(order, batch, over + 30, false, {SOLAR});
	EXPECT(order.arrived);
	EXPECT(reason8::MayDGun(order, 0, false, false));  // and the commander may fire again
}

/* The cases of tests/bot/test_model_inputs.py, for the checker's side. */
void ACommanderGivenItsOrderAgainIsBusy()
{
	reason8::Idle idle{.since = 150, .busyFrom = -1};  // the event at the end of the shot
	EXPECT(!idle.CountsAt(150));
	EXPECT(idle.CountsAt(200));  // until an order

	idle.Ordered(151);
	EXPECT(idle.CountsAt(151));  // the state before the frame of the order
	EXPECT(!idle.CountsAt(152));
	EXPECT(!idle.CountsAt(200));
	idle.Ordered(190);
	EXPECT(!idle.CountsAt(180));  // busy from the first order on
}

void AnOrderThatEndedAtOnceUsesNoAttention()
{
	using reason8::AttentionUsed;
	using reason8::End;
	const OwnOrder reclaim = Job(Command::RECLAIM, 12);
	const std::vector<OwnOrder> batch{Job(Command::RECLAIM, 13), Structure(100.f, 200.f)};
	EXPECT(AttentionUsed(reclaim, {}, End::DONE, 0, true) == 0);  // its wreck was gone already
	EXPECT(AttentionUsed(reclaim, batch, End::DONE, 0, true) == 0);
	EXPECT(AttentionUsed(reclaim, batch, End::DONE, 1, true) == 1);  // the structure stands

	EXPECT(AttentionUsed(reclaim, {}, End::DONE, 0, false) == 1);
	EXPECT(AttentionUsed(reclaim, batch, End::DONE, 1, false) == 3);
	EXPECT(AttentionUsed(Job(Command::GUARD, 12), {}, End::NOT_NEEDED, 0, false) == 1);
	EXPECT(AttentionUsed(Structure(100.f, 200.f), batch, End::STUCK, 1, false) == 1);
}

void StandingAtASiteIsNoWorkUntilItsStructureStands()
{
	using reason8::WorkSeen;
	const OwnOrder site = Structure(100.f, 200.f);
	EXPECT(!reason8::WorksOn(site, WorkSeen{.inReach = true, .inBuildRange = true}));
	EXPECT(reason8::WorksOn(site, WorkSeen{.inBuildRange = true, .needsWork = true}));  // stalled or not
	EXPECT(!reason8::WorksOn(site, WorkSeen{.inReach = true, .needsWork = true}));  // others build it
	EXPECT(reason8::WorksOn(site, WorkSeen{.clearsSite = true}));
	EXPECT(!reason8::WorksOn(site, WorkSeen{}));

	for (const Command command : {Command::HELP_BUILD, Command::REPAIR, Command::RECLAIM, Command::RECLAIM_UNIT,
			Command::RESURRECT, Command::GUARD}) {
		EXPECT(reason8::WorksOn(Job(command, 12), WorkSeen{.inReach = true}));
		EXPECT(!reason8::WorksOn(Job(command, 12), WorkSeen{}));
	}
}

void ABuilderWorksOnAnyUnfinishedOrDamagedStructureOverItsSite()
{
	using reason8::FootprintAt;
	constexpr bool UNFINISHED = true;
	constexpr bool DAMAGED = true;
	const auto isWorkedOn = [](const auto& ordered, const auto& standing, bool isUnfinished, bool isDamaged) {
		const reason8::BuildReach atTheSite{.x = ordered.x, .z = ordered.z, .range = 200.f};
		return reason8::IsWorkedOnFrom(atTheSite, ordered, standing, isUnfinished, isDamaged);
	};
	const auto converter = [](float x, float z) { return FootprintAt(x, z, 8, 8, 0); };
	const reason8::Footprint site = converter(3328.f, 9024.f);
	EXPECT(isWorkedOn(site, site, UNFINISHED, DAMAGED));
	EXPECT(isWorkedOn(site, site, UNFINISHED, !DAMAGED));
	EXPECT(isWorkedOn(site, converter(3312.f, 9072.f), UNFINISHED, DAMAGED));  // a teammate's
	EXPECT(isWorkedOn(site, site, !UNFINISHED, DAMAGED));  // finished under fire: repaired first
	EXPECT(!isWorkedOn(site, site, !UNFINISHED, !DAMAGED));
	EXPECT(!isWorkedOn(site, converter(3328.f + 64.f, 9024.f), UNFINISHED, DAMAGED));  // wall to wall
	EXPECT(!isWorkedOn(site, converter(3328.f, 9024.f - 64.f), !UNFINISHED, DAMAGED));

	// a long structure turned on its side reaches as far along the other axis
	const auto lab = [](float x, float z, int facing) { return FootprintAt(x, z, 12, 6, facing); };
	EXPECT(isWorkedOn(lab(0.f, 0.f, 0), lab(90.f, 0.f, 0), UNFINISHED, DAMAGED));
	EXPECT(!isWorkedOn(lab(0.f, 0.f, 0), lab(90.f, 0.f, 1), UNFINISHED, DAMAGED));
	EXPECT(!isWorkedOn(lab(0.f, 0.f, 0), lab(0.f, 70.f, 2), UNFINISHED, DAMAGED));
	EXPECT(isWorkedOn(lab(0.f, 0.f, 0), lab(0.f, 70.f, 3), UNFINISHED, DAMAGED));
}

void ABuilderDoesNotWorkOnAStructureOutOfItsRangeThoughItsSiteIsInRange()
{
	constexpr bool UNFINISHED = true;
	constexpr bool DAMAGED = true;
	const auto converter = [](float x) { return reason8::FootprintAt(x, 1000.f, 8, 8, 0); };
	const reason8::BuildReach builder{.x = 1000.f, .z = 1000.f, .range = 160.f};
	const reason8::Footprint site = converter(1144.f);
	const reason8::Footprint nearer = converter(1112.f);
	const reason8::Footprint farther = converter(1176.f);  // it overlaps the site as much as the nearer one
	EXPECT(builder.Covers(site.x, site.z) && !builder.Covers(farther.x, farther.z));
	EXPECT(reason8::IsWorkedOnFrom(builder, site, site, UNFINISHED, DAMAGED));
	EXPECT(reason8::IsWorkedOnFrom(builder, site, nearer, UNFINISHED, DAMAGED));
	EXPECT(!reason8::IsWorkedOnFrom(builder, site, farther, UNFINISHED, DAMAGED));
	EXPECT(!reason8::IsWorkedOnFrom(builder, site, farther, !UNFINISHED, DAMAGED));  // hit after it was finished
}

void OnlyTheOrderABuilderIsOnTellsWhetherItWorks()
{
	using reason8::WorkSeen;
	const OwnOrder first = Structure(100.f, 200.f);
	const std::vector<OwnOrder> batch{Job(Command::REPAIR, 12), Structure(300.f, 200.f)};
	const auto nearTheRepair = [](const OwnOrder& order) { return WorkSeen{.inReach = order.targetId == 12}; };
	const auto current = [&](const std::vector<QueuedCommand>& queued) {
		return reason8::CurrentOrderOf(first, batch, queued, UNIT_LIMIT);
	};
	const QueuedCommand repair = QueuedJob(40, 12.f);
	const QueuedCommand last = QueuedBuild(300.f, 200.f);
	// it stands next to the unit it is to repair later, and never starts the structure
	EXPECT(!reason8::WorksOnCurrentOrder(first, batch, current({QueuedBuild(100.f, 200.f), repair, last}), nearTheRepair));
	EXPECT(reason8::WorksOnCurrentOrder(first, batch, current({repair, last}), nearTheRepair));
	EXPECT(!reason8::WorksOnCurrentOrder(first, batch, current({last}), nearTheRepair));
	// the queue names none of them
	EXPECT(reason8::WorksOnCurrentOrder(first, batch, current({QueuedBuild(116.f, 200.f)}), nearTheRepair));
	EXPECT(!reason8::WorksOnCurrentOrder(first, batch, current({}), [](const OwnOrder&) { return WorkSeen{}; }));
}

void RepairingAResurrectedUnitIsNotTheNextOrder()
{
	using reason8::WorkSeen;
	constexpr int RESURRECTED = 900;
	const OwnOrder first = Job(Command::RESURRECT, 12);
	const std::vector<OwnOrder> batch{Structure(5000.f, 200.f), Job(Command::REPAIR, 13)};
	const QueuedCommand repairsIt = QueuedJob(40, static_cast<float>(RESURRECTED));
	const QueuedCommand farSite = QueuedBuild(5000.f, 200.f);
	const QueuedCommand farRepair = QueuedJob(40, 13.f);
	const auto currentOf = [&](const std::vector<QueuedCommand>& queued) {
		return reason8::CurrentOrderOf(first, batch, queued, UNIT_LIMIT);
	};
	const reason8::OrderUnderWay repairing = currentOf({repairsIt, farSite, farRepair});
	EXPECT(repairing.position == 0 && repairing.resurrected == RESURRECTED);
	const auto nearTheResurrected = [&](const OwnOrder& order) {
		return WorkSeen{.inReach = order.command == Command::RESURRECT && repairing.resurrected == RESURRECTED};
	};
	EXPECT(reason8::WorksOnCurrentOrder(first, batch, repairing, nearTheResurrected));
	EXPECT(!reason8::WorksOnCurrentOrder(first, batch, repairing, [](const OwnOrder&) { return WorkSeen{}; }));

	const reason8::OrderUnderWay last = reason8::CurrentOrderOf(first, {}, {repairsIt}, UNIT_LIMIT);
	EXPECT(last.position == 0 && last.resurrected == RESURRECTED);  // nothing queued after it
	const reason8::OrderUnderWay resurrecting = currentOf({QueuedJob(125, UNIT_LIMIT + 12.f), farSite, farRepair});
	EXPECT(resurrecting.position == 0 && resurrecting.resurrected == -1);
	const reason8::OrderUnderWay building = currentOf({farSite, farRepair});
	EXPECT(building.position == 1 && building.resurrected == -1);
	const reason8::OrderUnderWay ordered = currentOf({farRepair});  // the batch's own repair
	EXPECT(ordered.position == 2 && ordered.resurrected == -1);

	// the engine repairs a frame at a site of its own accord too: no resurrection
	const reason8::OrderUnderWay frame =
		reason8::CurrentOrderOf(batch[0], {batch[1]}, {repairsIt, farSite, farRepair}, UNIT_LIMIT);
	EXPECT(frame.position == 0 && frame.resurrected == -1);
}

void ABuilderAtASiteItCannotStartIsStuck()
{
	OwnOrder site = Structure(100.f, 200.f);
	site.lastX = 60.f;
	site.lastZ = 200.f;
	site.progressFrame = 1000;
	const auto stuckAt = [&](int frame, const reason8::WorkSeen& seen) {
		return reason8::Stuck(site, frame, 60.f, 200.f, reason8::WorksOn(site, seen));
	};
	const reason8::WorkSeen refused{.inReach = true, .inBuildRange = true};
	const reason8::WorkSeen building{.inReach = true, .inBuildRange = true, .needsWork = true};
	EXPECT(!stuckAt(1000 + reason8::STUCK_FRAMES - 1, refused));
	EXPECT(!stuckAt(1000 + reason8::STUCK_FRAMES, building));  // started at last: the time begins anew
	EXPECT(!stuckAt(1000 + 2 * reason8::STUCK_FRAMES - 1, refused));
	EXPECT(stuckAt(1000 + 2 * reason8::STUCK_FRAMES, refused));
}

constexpr float REFUSED_RADIUS = reason8::REFUSED_PLACE_RADIUS;
constexpr reason8::MapPoint STUCK_AT{1000.f, 1000.f};
constexpr reason8::MapPoint WORK{1600.f, 1000.f};

/* The ways out where the map has no edge and the ground is open. */
reason8::WaysOut AllWays(const reason8::MapPoint& from)
{
	return reason8::WaysOutFrom(
		from, [](const reason8::MapPoint& point) { return point; }, [](const reason8::WayOut&) { return true; });
}

/* Paths as the engine finds them for a builder in the open, and for one behind a
 * wall 100 map units away on every side; `count` is how many were looked for. */
struct Paths {
	bool walled = false;
	int count = 0;

	std::vector<reason8::MapPoint> operator()(const reason8::MapPoint& from, const reason8::WayOut& way)
	{
		++count;
		if (!walled) {
			return {way.goal};
		}
		const float distance = std::hypot(way.goal.x - from.x, way.goal.z - from.z);
		return {{from.x + 100.f * (way.goal.x - from.x) / distance,
			from.z + 100.f * (way.goal.z - from.z) / distance}};
	}
};

reason8::StuckBuilders::Builder BuilderAt(int unitId, const reason8::MapPoint& at)
{
	return {.unitId = unitId, .at = at, .buildDistance = 128.f};
}

void ABuilderIsRememberedAsStuckUntilItGetsAway()
{
	using reason8::OUT_DISTANCE;
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths open;
	const auto areaAt = [&](const reason8::MapPoint& at, int frame) {
		return builders.AreaOf(BuilderAt(BUILDER, at), frame, AllWays, open);
	};
	EXPECT(!areaAt(STUCK_AT, 100).IsLimited() && open.count == 0);

	builders.GotStuck(BUILDER, STUCK_AT, WORK, true, 100);
	builders.GotStuck(BUILDER, {1050.f, 1000.f}, {1000.f, 1700.f}, true, 700);  // elsewhere, no better
	const reason8::WorkArea area = areaAt({1000.f, 1000.f + OUT_DISTANCE - 1.f}, 800);
	EXPECT(area.refused.size() == 2 && !area.Allows(WORK, 24.f) && !area.Allows({1000.f, 1700.f}, 24.f));
	EXPECT(!builders.AreaOf(BuilderAt(BUILDER + 1, STUCK_AT), 800, AllWays, open).IsLimited());

	// away from the first spot, though not from the second: it cannot creep along with it
	EXPECT(!areaAt({1000.f + OUT_DISTANCE, 1000.f}, 900).IsLimited());
	EXPECT(!areaAt(STUCK_AT, 901).IsLimited());  // back later: a new start
}

void EachPlaceABuilderGotStuckOnIsForgottenOnItsOwn()
{
	using reason8::STUCK_MEMORY_FRAMES;
	constexpr int BUILDER = 7;
	constexpr reason8::MapPoint LATER_WORK{1000.f, 1700.f};
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths open;
	const auto areaIn = [&](int frame) { return builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), frame, AllWays, open); };
	builders.GotStuck(BUILDER, STUCK_AT, WORK, true, 1000);
	builders.GotStuck(BUILDER, STUCK_AT, LATER_WORK, true, 3000);
	EXPECT(!areaIn(1000 + STUCK_MEMORY_FRAMES - 1).Allows(WORK, 24.f));
	EXPECT(areaIn(1000 + STUCK_MEMORY_FRAMES).Allows(WORK, 24.f));  // the later one keeps nothing but itself
	EXPECT(!areaIn(1000 + STUCK_MEMORY_FRAMES).Allows(LATER_WORK, 24.f));
	EXPECT(!areaIn(3000 + STUCK_MEMORY_FRAMES).IsLimited());
}

void GettingStuckOnOnePlaceAgainAddsNoOther()
{
	using reason8::STUCK_MEMORY_FRAMES;
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths open;
	for (int time = 0; time < 20; ++time) {
		const float aside = time % 2 == 0 ? 0.f : reason8::SAME_PLACE_DISTANCE - 1.f;
		builders.GotStuck(BUILDER, STUCK_AT, {WORK.x + aside, WORK.z}, true, 1000 + time * 600);
	}
	const int last = 1000 + 19 * 600;
	EXPECT(builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), last, AllWays, open).refused.size() == 1);
	EXPECT(builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), last + STUCK_MEMORY_FRAMES - 1, AllWays, open).IsLimited());
	builders.GotStuck(BUILDER, STUCK_AT, {WORK.x + 100.f, WORK.z}, true, last);
	EXPECT(builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), last + 1, AllWays, open).refused.size() == 2);
}

void ABuilderThatNeverArrivesIsTakenForWalledInLongerEachTime()
{
	using reason8::REFUSED_FRAMES;
	EXPECT(reason8::WalledInFrames(1) == 0);  // the first time other work may do
	EXPECT(reason8::WalledInFrames(2) == REFUSED_FRAMES);
	EXPECT(reason8::WalledInFrames(3) == 2 * REFUSED_FRAMES);
	EXPECT(reason8::WalledInFrames(50) == reason8::STUCK_MEMORY_FRAMES);

	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths open;
	const auto isWalledIn = [&](int frame) {
		return builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), frame, AllWays, open).IsWalledIn();
	};
	const auto stuck = [&](int frame, bool arrived) { builders.GotStuck(BUILDER, STUCK_AT, WORK, arrived, frame); };
	stuck(1000, true);
	stuck(1600, true);
	stuck(2200, false);
	EXPECT(!isWalledIn(2200));  // it got there before: only once on the way
	stuck(2800, false);
	EXPECT(isWalledIn(2800) && isWalledIn(2800 + REFUSED_FRAMES - 1));
	EXPECT(!isWalledIn(2800 + REFUSED_FRAMES));
}

void GettingStuckAtTheWorkDoesNotKeepTheTimesOnTheWay()
{
	using reason8::STUCK_MEMORY_FRAMES;
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths open;
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1000);
	builders.GotStuck(BUILDER, STUCK_AT, {1000.f, 1100.f}, true, 7000);
	const int forgotten = 1000 + STUCK_MEMORY_FRAMES;
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, forgotten);  // the first time again
	const reason8::WorkArea area = builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), forgotten, AllWays, open);
	EXPECT(area.refused.size() == 2 && !area.IsWalledIn());
}

void AUnitThatLeftIsNotStuckWhenItComesBack()
{
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths walled{.walled = true};
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1000);
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1600);
	EXPECT(builders.KnownArea(BUILDER, 1600) == nullptr);
	EXPECT(builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), 1600, AllWays, walled).IsWalledIn());
	const reason8::WorkArea* known = builders.KnownArea(BUILDER, 1600);
	EXPECT(known != nullptr && known->IsWalledIn());

	builders.Forget(BUILDER);
	const reason8::WorkArea* after = builders.KnownArea(BUILDER, 1600);  // in the same frame too
	EXPECT(after != nullptr && !after->IsLimited() && !after->IsWalledIn());
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1601);
	EXPECT(!builders.AreaOf({.unitId = BUILDER, .at = STUCK_AT, .flies = true}, 1601, AllWays, walled).IsWalledIn());
	EXPECT(builders.KnownArea(BUILDER, 1602) == nullptr);  // worked out anew each frame
}

void ThePathsOfAFrameAreSharedByAllBuilders()
{
	using reason8::PATHS_PER_FRAME;
	constexpr int BUILDERS = 5;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	Paths walled{.walled = true};
	const auto at = [](int unitId) { return reason8::MapPoint{1000.f + 1000.f * static_cast<float>(unitId), 1000.f}; };
	for (int unitId = 0; unitId < BUILDERS; ++unitId) {
		builders.GotStuck(unitId, at(unitId), {at(unitId).x, 1300.f}, false, 100);
	}
	std::set<int> known;  // given work, and not asked about again
	int frame = 100;
	for (; known.size() < BUILDERS && frame < 200; ++frame) {
		const int before = walled.count;
		for (int unitId = 0; unitId < BUILDERS; ++unitId) {
			if (known.contains(unitId)) {
				continue;
			}
			const reason8::WorkArea& area = builders.AreaOf(BuilderAt(unitId, at(unitId)), frame, AllWays, walled);
			EXPECT(area.isKnown == area.IsWalledIn());  // paths that ran out show no wall
			if (area.isKnown) {
				known.insert(unitId);
			}
		}
		EXPECT(walled.count - before <= PATHS_PER_FRAME);
	}
	// each search goes on where a frame cut it short: no path is looked for twice
	EXPECT(walled.count == BUILDERS * reason8::WAYS_OUT_TRIED);
	EXPECT(frame - 100 == BUILDERS * reason8::WAYS_OUT_TRIED / PATHS_PER_FRAME);
}

void ASearchCutShortGoesOnOnlyWhereAndWhileItHolds()
{
	constexpr int BUILDER = 7;
	const auto isKnownAfter = [](const reason8::MapPoint& at, int frames) {
		reason8::StuckBuilders builders(REFUSED_RADIUS);
		Paths walled{.walled = true};
		builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1000);
		EXPECT(!builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), 1000, AllWays, walled).isKnown);
		return builders.AreaOf(BuilderAt(BUILDER, at), 1000 + frames, AllWays, walled).isKnown;
	};
	EXPECT(isKnownAfter(STUCK_AT, 30));
	EXPECT(isKnownAfter({STUCK_AT.x + reason8::STUCK_DISTANCE - 1.f, STUCK_AT.z}, reason8::WAY_OUT_SEARCH_FRAMES));
	EXPECT(!isKnownAfter({STUCK_AT.x + reason8::STUCK_DISTANCE, STUCK_AT.z}, 30));  // it moved
	EXPECT(!isKnownAfter(STUCK_AT, reason8::WAY_OUT_SEARCH_FRAMES + 1));  // too old
}

void AWayOutInALaterFrameEndsTheSearch()
{
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1000);
	Paths walled{.walled = true};
	Paths open;
	EXPECT(!builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), 1000, AllWays, walled).isKnown);
	const reason8::WorkArea area = builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), 1030, AllWays, open);
	EXPECT(area.isKnown && !area.IsWalledIn() && open.count == 1);
	EXPECT(area.Allows({5000.f, 5000.f}, 0.f) && !area.Allows(WORK, 24.f));
}

/* What is near the builder changes from frame to frame, and with it the order
 * the ways are given in. Each must still be asked for once. */
void ASearchKeepsTheWaysItBeganWith()
{
	constexpr int BUILDER = 7;
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	builders.GotStuck(BUILDER, STUCK_AT, WORK, false, 1000);
	int timesGiven = 0;
	const auto turnedFurtherEachTime = [&](const reason8::MapPoint& from) {
		reason8::WaysOut ways = AllWays(from);
		std::ranges::rotate(ways, ways.begin() + timesGiven);
		++timesGiven;
		return ways;
	};
	std::set<std::pair<float, float>> goals;
	Paths walled{.walled = true};
	const auto pathAlong = [&](const reason8::MapPoint& from, const reason8::WayOut& way) {
		goals.emplace(way.goal.x, way.goal.z);
		return walled(from, way);
	};
	const auto areaIn = [&](int frame) {
		return builders.AreaOf(BuilderAt(BUILDER, STUCK_AT), frame, turnedFurtherEachTime, pathAlong);
	};
	EXPECT(!areaIn(1000).isKnown);
	EXPECT(areaIn(1030).IsWalledIn());
	EXPECT(timesGiven == 1);
	EXPECT(walled.count == reason8::WAYS_OUT_TRIED && goals.size() == reason8::WAYS_OUT_TRIED);
}

void AWayOutMayEndOnceItIsFarEnough()
{
	using reason8::OUT_DISTANCE;
	constexpr reason8::MapPoint FROM{5000.f, 5000.f};
	const auto onMap = [](const reason8::MapPoint& point) { return point; };
	const auto everywhere = [](const reason8::WayOut&) { return true; };
	for (const reason8::WayOut& way : reason8::WaysOutFrom(FROM, onMap, everywhere)) {
		const float distance = std::hypot(way.goal.x - FROM.x, way.goal.z - FROM.z);
		EXPECT(way.radius > 0.f);  // it may end before the goal itself
		EXPECT(distance - way.radius > OUT_DISTANCE && distance - way.radius < OUT_DISTANCE + 16.f);
	}
}

void WaysThatCannotLeadOutAreTriedLast()
{
	constexpr reason8::MapPoint AT_THE_WEST_EDGE{100.f, 5000.f};
	const auto onMap = [](const reason8::MapPoint& point) { return reason8::MapPoint{std::max(point.x, 0.f), point.z}; };
	const auto notNorth = [](const reason8::WayOut& way) { return way.goal.z > 4900.f; };
	const reason8::WaysOut ways = reason8::WaysOutFrom(AT_THE_WEST_EDGE, onMap, notNorth);
	const auto leadsOut = [&](const reason8::WayOut& way) { return way.radius > 0.f && notNorth(way); };
	EXPECT(std::ranges::is_partitioned(ways, leadsOut));
	EXPECT(std::ranges::count_if(ways, leadsOut) == 4);  // east, south-east, south and along the edge
	EXPECT(ways.front().goal.x > AT_THE_WEST_EDGE.x + 700.f);  // east stays the first
	const auto west = [&](const reason8::WayOut& way) { return way.goal.x == 0.f && std::abs(way.goal.z - 5000.f) < 1.f; };
	EXPECT(std::ranges::count_if(ways, west) == 1);  // still tried: it may be where a walled in builder gets to
	EXPECT(std::ranges::find_if(ways, west)->radius == 0.f);  // 100 away: it must not pass for a way out
}

void AStuckBuilderGetsWorkItCanGetTo()
{
	const reason8::WorkArea anywhere;
	EXPECT(!anywhere.IsLimited() && !anywhere.IsWalledIn() && anywhere.isKnown);
	EXPECT(anywhere.Allows({5000.f, 5000.f}, 0.f));

	const reason8::WorkArea pocket{.refused = {{1120.f, 1000.f}}, .refusedRadius = REFUSED_RADIUS,
		.standing = {{1000.f, 1000.f}, {1000.f, 1200.f}}, .buildDistance = 128.f};
	EXPECT(pocket.IsWalledIn());
	EXPECT(pocket.Allows({860.f, 1000.f}, 24.f));  // 140 away: in reach with the radius of the structure
	EXPECT(!pocket.Allows({860.f, 1000.f}, 0.f));
	EXPECT(pocket.Allows({1000.f, 1320.f}, 0.f));  // from the far end of the pocket
	EXPECT(!pocket.Allows({1000.f, 1400.f}, 24.f));  // behind the wall
	EXPECT(!pocket.Allows({1120.f, 1000.f}, 24.f));  // in reach, but it got stuck on it
}

/* The ground of a radar, 4 by 4 engine squares: 32 map units a side, its middle
 * on the build grid of 16. */
reason8::Footprint RadarAt(float x, float z) { return reason8::FootprintAt(x, z, 4, 4, 0); }
constexpr float RADAR_RADIUS = 20.f;

/* That of a radar ordered at (x, z), where the engine snaps it to for a
 * structure of its size (CGameHelper::Pos2BuildPos). */
reason8::Footprint SnappedRadarAt(float x, float z)
{
	const auto snapped = [](float place) { return 16.f * std::floor((place + 8.f) / 16.f); };
	return RadarAt(snapped(x), snapped(z));
}

/* Whether the area lets a radar start that is ordered at (x, z), on the grid. */
bool AllowsRadar(const reason8::WorkArea& area, float x, float z)
{
	return area.AllowsStart({x, z}, RadarAt(x, z), RADAR_RADIUS);
}

/* A builder of 32 map units a side: at (1012, 1010) it takes up the ground from
 * 992 to 1024 both ways. */
constexpr int BOXED_BUILDER = 7;
constexpr reason8::StuckBuilders::Builder BOXED{.unitId = BOXED_BUILDER, .at = {1012.f, 1010.f}, .buildDistance = 128.f,
	.ground = {.xSquares = 4, .zSquares = 4, .mapXSquares = 1024, .mapZSquares = 1024}};

/* What is known of the builder once every way out was tried and each path went
 * through the places of `path`. */
reason8::WorkArea AreaWithPath(const reason8::StuckBuilders::Builder& builder, const std::vector<reason8::MapPoint>& path)
{
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	const auto pathAlong = [&](const reason8::MapPoint&, const reason8::WayOut&) { return path; };
	builders.GotStuck(builder.unitId, builder.at, {1400.f, 1000.f}, false, 0);
	EXPECT(!builders.AreaOf(builder, 1000, AllWays, pathAlong).isKnown);
	const reason8::WorkArea area = builders.AreaOf(builder, 1001, AllWays, pathAlong);
	EXPECT(area.isKnown && area.IsWalledIn());
	return area;
}

void AWalledInBuilderIsNotToldToBuildOnTheOnlyGroundItHas()
{
	const reason8::WorkArea area = AreaWithPath(BOXED, {});
	EXPECT(area.standing.size() == 1);
	EXPECT(area.Allows({1008.f, 1008.f}, RADAR_RADIUS));  // within its reach, but it stands on it
	EXPECT(!AllowsRadar(area, 1008.f, 1008.f));
	EXPECT(!AllowsRadar(area, 1024.f, 1008.f));  // half of it
	EXPECT(AllowsRadar(area, 1040.f, 1008.f));   // side by side
	EXPECT(AllowsRadar(area, 976.f, 1008.f));
	EXPECT(AllowsRadar(area, 1024.f, 1040.f));
	EXPECT(!AllowsRadar(area, 1200.f, 1008.f));  // out of reach

	const OwnOrder order;
	EXPECT(!reason8::AllowsSite(order, area, {1008.f, 1008.f}, RadarAt(1008.f, 1008.f), RADAR_RADIUS));
	EXPECT(reason8::AllowsSite(order, area, {1040.f, 1008.f}, RadarAt(1040.f, 1008.f), RADAR_RADIUS));
}

void AStructureTurnedOnItsSideTakesOtherGround()
{
	const reason8::WorkArea area = AreaWithPath(BOXED, {});
	const auto allows = [&](float x, float z, int facing) {  // a structure of 96 by 32 map units
		return area.AllowsStart({x, z}, reason8::FootprintAt(x, z, 12, 4, facing), 50.f);
	};
	for (const int lengthwise : {0, 2}) {
		EXPECT(!allows(1056.f, 1008.f, lengthwise));
		EXPECT(allows(1008.f, 1056.f, lengthwise));
	}
	for (const int sideways : {1, 3}) {
		EXPECT(allows(1056.f, 1008.f, sideways));
		EXPECT(!allows(1008.f, 1056.f, sideways));
	}
}

void ABuilderThatCanStepAsideMayBuildWhereItStands()
{
	// the end is out of reach of the site, but the path to it is not
	const reason8::WorkArea corridor = AreaWithPath(BOXED, {{1312.f, 1010.f}});
	EXPECT(corridor.standing.back().x == 1312.f);
	EXPECT(AllowsRadar(corridor, 1008.f, 1008.f));
	// around a corner: at first it only goes along the site
	EXPECT(AllowsRadar(AreaWithPath(BOXED, {{1020.f, 1010.f}, {1020.f, 1300.f}}), 1008.f, 1008.f));

	EXPECT(!AllowsRadar(AreaWithPath(BOXED, {{1030.f, 1010.f}}), 1008.f, 1008.f));  // still on it at the end
	// off a site this large it is too far away to build it
	const reason8::Footprint large = reason8::FootprintAt(1008.f, 1008.f, 36, 36, 0);
	EXPECT(corridor.Allows({1008.f, 1008.f}, RADAR_RADIUS));
	EXPECT(!corridor.AllowsStart({1008.f, 1008.f}, large, RADAR_RADIUS));

	const reason8::WorkArea anywhere;
	EXPECT(AllowsRadar(anywhere, 1008.f, 1008.f));
	const reason8::WorkArea open{.refused = {{1400.f, 1000.f}}, .refusedRadius = REFUSED_RADIUS, .buildDistance = 128.f};
	EXPECT(AllowsRadar(open, 1008.f, 1008.f));  // it got stuck, but there is a way out
	EXPECT(!AllowsRadar(open, 1408.f, 1008.f));
}

void AWalledInBuilderBuildsFromAnyPlaceOnItsWay()
{
	constexpr reason8::MapPoint BESIDE_THE_WAY{1168.f, 1152.f};  // 142 from the middle of the way, over 200 from its ends
	const reason8::WorkArea corridor = AreaWithPath(BOXED, {{1312.f, 1010.f}});
	EXPECT(!corridor.Reaches(BESIDE_THE_WAY, RADAR_RADIUS));
	EXPECT(AllowsRadar(corridor, BESIDE_THE_WAY.x, BESIDE_THE_WAY.z));
	EXPECT(!AllowsRadar(corridor, 1168.f, 1168.f));  // 158 from the way

	const auto isSearched = [&](const reason8::MapPoint& cell) {
		OwnOrder order;
		order.ranked.resize(1);
		order.ranked[0].x = cell.x;
		order.ranked[0].z = cell.z;
		constexpr int LIMIT = 1;
		return reason8::SearchRankedCells(order, corridor, RADAR_RADIUS, LIMIT, [](const reason8::RankedPlace&) {
			return true;
		}).found.has_value();
	};
	EXPECT(isSearched(BESIDE_THE_WAY));
	EXPECT(!isSearched({1168.f, 1216.f}));  // no site in it is in reach

	reason8::WorkArea stuckOnIt = corridor;
	stuckOnIt.refused.push_back(BESIDE_THE_WAY);
	EXPECT(!AllowsRadar(stuckOnIt, BESIDE_THE_WAY.x, BESIDE_THE_WAY.z));
}

/* A builder that got stuck twice is taken for walled in for a while without a
 * look at the engine's paths: nothing says that it cannot step aside. */
void ABuilderNoPathWasLookedForMayBuildWhereItStands()
{
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	int paths = 0;
	const auto noPath = [&](const reason8::MapPoint&, const reason8::WayOut&) {
		++paths;
		return std::vector<reason8::MapPoint>();
	};
	const auto areaIn = [&](int frame) { return builders.AreaOf(BOXED, frame, AllWays, noPath); };
	builders.GotStuck(BOXED_BUILDER, BOXED.at, {1400.f, 1000.f}, false, 1000);
	builders.GotStuck(BOXED_BUILDER, BOXED.at, {1400.f, 1000.f}, false, 1600);
	const reason8::WorkArea assumed = areaIn(1600);
	EXPECT(assumed.IsWalledIn() && paths == 0);
	EXPECT(AllowsRadar(assumed, 1008.f, 1008.f));
	EXPECT(!AllowsRadar(assumed, 1200.f, 1008.f));  // out of reach

	const int over = 1600 + reason8::REFUSED_FRAMES;
	EXPECT(!areaIn(over).isKnown);
	const reason8::WorkArea searched = areaIn(over + 1);
	EXPECT(searched.IsWalledIn() && paths == reason8::WAYS_OUT_TRIED);
	EXPECT(!AllowsRadar(searched, 1008.f, 1008.f));
}

void ThePathOfABuilderWithAWayOutKeepsItFromNoSite()
{
	reason8::StuckBuilders builders(REFUSED_RADIUS);
	builders.GotStuck(BOXED_BUILDER, BOXED.at, {1400.f, 1000.f}, false, 1000);
	int paths = 0;
	const auto secondLeadsOut = [&](const reason8::MapPoint& from, const reason8::WayOut& way) {
		return std::vector<reason8::MapPoint>{++paths == 1 ? from : way.goal};
	};
	const reason8::WorkArea area = builders.AreaOf(BOXED, 1000, AllWays, secondLeadsOut);
	EXPECT(area.isKnown && !area.IsWalledIn() && area.steps.empty());
	EXPECT(AllowsRadar(area, 1008.f, 1008.f));
}

/* As CSolidObject::GetMapPosStatic: the engine moves the ground of a unit at the
 * edge onto the map. */
void AUnitAtTheEdgeTakesGroundOnTheMap()
{
	constexpr reason8::UnitGround ground{.xSquares = 6, .zSquares = 6, .mapXSquares = 1024, .mapZSquares = 512};
	const auto isAround = [&](const reason8::MapPoint& at, float x, float z) {
		const reason8::Footprint taken = ground.At(at);
		return taken.x == x && taken.z == z && taken.halfX == 24.f && taken.halfZ == 24.f;
	};
	EXPECT(isAround({1004.f, 1000.f}, 1000.f, 1000.f));
	EXPECT(isAround({8.f, 1000.f}, 24.f, 1000.f));
	EXPECT(isAround({1000.f, 8.f}, 1000.f, 24.f));
	EXPECT(isAround({8190.f, 4090.f}, 8168.f, 4072.f));

	const reason8::WorkArea area = AreaWithPath(
		{.unitId = BOXED_BUILDER, .at = {8.f, 1000.f}, .buildDistance = 128.f, .ground = ground}, {});
	EXPECT(!AllowsRadar(area, 48.f, 1008.f));  // clear of it only if its ground reached off the map
	EXPECT(AllowsRadar(area, 64.f, 1008.f));
}

/* The places refused are those of orders. The engine snaps the site to its grid,
 * up to 8 map units from there, and only the ground is judged by that. */
void APlaceIsRefusedByWhereItIsOrderedNotByWhereItSnapsTo()
{
	constexpr float Z = 1008.f;
	const auto isAllowed = [&](float refusedX, float orderedX) {
		const reason8::Footprint site = SnappedRadarAt(orderedX, Z);
		const reason8::WorkArea stuck{.refused = {{refusedX, Z}}, .refusedRadius = REFUSED_RADIUS, .buildDistance = 128.f};
		OwnOrder order;
		order.refused = {{refusedX, Z}};
		const bool allowed = stuck.AllowsStart({orderedX, Z}, site, RADAR_RADIUS);
		EXPECT(reason8::AllowsSite(order, reason8::WorkArea{}, {orderedX, Z}, site, RADAR_RADIUS) == allowed);
		return allowed;
	};
	EXPECT(SnappedRadarAt(1445.f, Z).x == 1440.f && SnappedRadarAt(1451.f, Z).x == 1456.f);
	EXPECT(isAllowed(1396.f, 1445.f));   // ordered 49 away, snapped to 44
	EXPECT(!isAllowed(1404.f, 1451.f));  // ordered 47 away, snapped to 52
}

void OnlyTheSiteItselfIsRefusedNotTheCellAroundIt()
{
	const reason8::WorkArea open{.refused = {WORK}, .refusedRadius = REFUSED_RADIUS, .buildDistance = 128.f};
	const reason8::MapPoint cell{WORK.x + 40.f, WORK.z};
	EXPECT(open.Reaches(cell, 24.f));  // searched, since it has sites far enough away
	EXPECT(!open.Allows(cell, 24.f));
	EXPECT(open.Allows({cell.x + 20.f, cell.z}, 24.f));
}

void ACellNearARefusedPlaceIsSearchedForASiteFarEnoughAway()
{
	constexpr float RADIUS = 24.f;
	constexpr int LIMIT = 64;
	OwnOrder order;
	order.refused = {{WORK.x, WORK.z}};
	order.ranked.resize(2);
	order.ranked[0].x = WORK.x + 40.f;
	order.ranked[0].z = WORK.z;
	order.ranked[1].x = 3000.f;
	order.ranked[1].z = 1000.f;
	const reason8::WorkArea anywhere;
	// the site finder offers the cell's centre, then a place 20 further from the refused one
	std::vector<float> searched;
	std::optional<float> siteX;
	const auto findSite = [&](const reason8::RankedPlace& cell) {
		searched.push_back(cell.x);
		for (const float x : {cell.x, cell.x + 20.f}) {
			if (reason8::AllowsSite(order, anywhere, {x, cell.z}, SnappedRadarAt(x, cell.z), RADIUS)) {
				siteX = x;
				return true;
			}
		}
		return false;
	};
	const auto found = reason8::SearchRankedCells(order, anywhere, RADIUS, LIMIT, findSite);
	EXPECT(found.found == 0u && found.failed == 0);
	EXPECT(siteX == WORK.x + 60.f);

	order.refused.push_back({WORK.x + 60.f, WORK.z});  // no site is left in that cell
	searched.clear();
	const auto next = reason8::SearchRankedCells(order, anywhere, RADIUS, LIMIT, findSite);
	EXPECT(next.found == 1u && next.failed == 1 && searched.size() == 2);
	const auto none = reason8::SearchRankedCells(order, anywhere, RADIUS, 1, findSite);
	EXPECT(!none.found.has_value() && none.failed == 1);

	const reason8::WorkArea pocket{.refused = {WORK}, .refusedRadius = REFUSED_RADIUS, .standing = {{3000.f, 1000.f}},
		.buildDistance = 128.f};
	const auto reached = reason8::SearchRankedCells(order, pocket, RADIUS, 1, findSite);
	EXPECT(reached.found == 1u && reached.failed == 0);  // the other is out of reach
}

void AWalledInBuilderDoesNotHelpBuildBehindTheWall()
{
	constexpr float ANYWHERE = std::numeric_limits<float>::infinity();
	const reason8::MapPoint distant{3000.f, 1000.f};
	const reason8::MapPoint behindTheWall{1300.f, 1000.f};
	const reason8::WorkArea anywhere;
	const reason8::WorkArea pocket{.refused = {WORK}, .refusedRadius = REFUSED_RADIUS, .standing = {STUCK_AT},
		.buildDistance = 128.f};
	EXPECT(reason8::HelpsBuild(anywhere, STUCK_AT, distant, 48.f, ANYWHERE));  // a factory
	EXPECT(!reason8::HelpsBuild(anywhere, STUCK_AT, distant, 48.f, 600.f));
	EXPECT(reason8::HelpsBuild(anywhere, STUCK_AT, behindTheWall, 48.f, 600.f));
	EXPECT(!reason8::HelpsBuild(pocket, STUCK_AT, distant, 48.f, ANYWHERE));
	EXPECT(!reason8::HelpsBuild(pocket, STUCK_AT, behindTheWall, 48.f, 600.f));
	EXPECT(reason8::HelpsBuild(pocket, STUCK_AT, {1100.f, 1000.f}, 48.f, 600.f));

	const reason8::WorkArea stuckOnIt{.refused = {distant}, .refusedRadius = REFUSED_RADIUS, .buildDistance = 128.f};
	EXPECT(!reason8::HelpsBuild(stuckOnIt, STUCK_AT, distant, 48.f, ANYWHERE));
}

/* The order of reason8.headless.tables.WORK_TASKS. */
const reason8::WorkTaskIds WORK_TASK_IDS{
	.none = 0, .build = 1, .repair = 2, .reclaim = 3, .resurrect = 4, .capture = 5, .restore = 6};

void FactoriesHaveNoWorkTask()
{
	for (const char* const kind : {reason8::COMMANDER, reason8::CONSTRUCTION, reason8::TOWER, reason8::OTHER_BUILDER}) {
		EXPECT(reason8::HasWorkTask(100.f, kind));
	}
	EXPECT(!reason8::HasWorkTask(100.f, reason8::FACTORY));
	EXPECT(!reason8::HasWorkTask(0.f, reason8::OTHER_BUILDER));
}

void EachCommandIsForItsWork()
{
	using reason8::Work;
	EXPECT(reason8::WorkOf(-12) == Work::BUILD);
	EXPECT(reason8::WorkOf(reason8::CMD_REPAIR_ID) == Work::REPAIR);
	EXPECT(reason8::WorkOf(reason8::CMD_RECLAIM_ID) == Work::RECLAIM);
	EXPECT(reason8::WorkOf(reason8::CMD_RESURRECT_ID) == Work::RESURRECT);
	EXPECT(reason8::WorkOf(reason8::CMD_CAPTURE_ID) == Work::CAPTURE);
	EXPECT(reason8::WorkOf(reason8::CMD_RESTORE_ID) == Work::RESTORE);
	const int fight = reason8::EngineCommandId(reason8::Command::FIGHT, 0);
	EXPECT(reason8::WorkOf(fight) == Work::NONE);
	EXPECT(reason8::WorkOf(0) == Work::NONE);
}

constexpr int UNIT_TYPES = 700;
constexpr reason8::GameIds GAME_IDS{.units = UNIT_LIMIT, .unitDefinitions = UNIT_TYPES};

/* What `command` works on, as its kind and id. */
std::pair<reason8::WorkTarget::Kind, int> Named(const reason8::FrontCommand& command)
{
	const reason8::WorkTarget target = reason8::TargetOf(command, GAME_IDS);
	return {target.kind, target.id};
}

void ACommandNamesItsTargetInEachOfItsForms()
{
	using Kind = reason8::WorkTarget::Kind;
	const std::pair nothing{Kind::NONE, -1};

	const reason8::WorkTarget site = reason8::TargetOf({-12, 4, {640.f, 90.f, 320.f, 1.f}}, GAME_IDS);
	EXPECT(site.kind == Kind::SITE && site.id == 12 && site.x == 640.f && site.z == 320.f);
	EXPECT(Named({-12, 0, {}}) == nothing);  // a factory's

	for (const int id : {reason8::CMD_REPAIR_ID, reason8::CMD_RECLAIM_ID, reason8::CMD_CAPTURE_ID}) {
		EXPECT(Named({id, 1, {77.f}}) == std::pair(Kind::UNIT, 77));  // ordered, or put in front by a guard
		EXPECT(Named({id, 5, {77.f, 10.f, 0.f, 20.f, 300.f}}) == std::pair(Kind::UNIT, 77));  // by a fight or an area
		EXPECT(Named({id, 4, {77.f, 0.f, 20.f, 300.f}}) == nothing);  // the area, still searched
		EXPECT(Named({id, 1, {-1.f}}) == nothing);
		EXPECT(Named({id, 0, {}}) == nothing);
	}
	EXPECT(Named({reason8::CMD_RECLAIM_ID, 1, {UNIT_LIMIT - 1.f}}) == std::pair(Kind::UNIT, UNIT_LIMIT - 1));
	for (const int id : {reason8::CMD_RECLAIM_ID, reason8::CMD_RESURRECT_ID}) {
		EXPECT(Named({id, 1, {UNIT_LIMIT + 0.f}}) == std::pair(Kind::FEATURE, 0));
		EXPECT(Named({id, 5, {UNIT_LIMIT + 9.f, 10.f, 0.f, 20.f, 300.f}}) == std::pair(Kind::FEATURE, 9));
	}

	const reason8::WorkTarget ground =
		reason8::TargetOf({reason8::CMD_RESTORE_ID, 4, {50.f, 0.f, 60.f, 100.f}}, GAME_IDS);
	EXPECT(ground.kind == Kind::GROUND && ground.x == 50.f && ground.z == 60.f && Near(ground.radius / 70.f, 1.f));

	const int guard = reason8::EngineCommandId(reason8::Command::GUARD, 0);
	// help to build or repair has a repair in front of the guard; help to reclaim,
	// to resurrect or to shape the ground has not, and is missed
	EXPECT(Named({guard, 1, {77.f}}) == nothing);
	const int fight = reason8::EngineCommandId(reason8::Command::FIGHT, 0);
	EXPECT(Named({fight, 3, {77.f, 0.f, 20.f}}) == nothing);
}

void ABuildOfNoTypeOfTheGameNamesNothing()
{
	using Kind = reason8::WorkTarget::Kind;
	const std::pair nothing{Kind::NONE, -1};
	const auto build = [](int id) { return Named({id, 4, {640.f, 90.f, 320.f, 1.f}}); };
	EXPECT(build(-1) == std::pair(Kind::SITE, 1));
	EXPECT(build(-UNIT_TYPES) == std::pair(Kind::SITE, UNIT_TYPES));
	EXPECT(build(-UNIT_TYPES - 1) == nothing);
	EXPECT(build(std::numeric_limits<int>::min()) == nothing);
	const reason8::FrontCommand command{-1, 4, {640.f, 90.f, 320.f, 1.f}};
	EXPECT(reason8::TargetOf(command, {.units = UNIT_LIMIT, .unitDefinitions = 0}).kind == Kind::NONE);
}

void AJobNamesOnlyWhatItCanWorkOn()
{
	using Kind = reason8::WorkTarget::Kind;
	const std::pair nothing{Kind::NONE, -1};
	for (const int id : {reason8::CMD_REPAIR_ID, reason8::CMD_CAPTURE_ID}) {
		EXPECT(Named({id, 1, {UNIT_LIMIT - 1.f}}) == std::pair(Kind::UNIT, UNIT_LIMIT - 1));
		EXPECT(Named({id, 1, {UNIT_LIMIT + 0.f}}) == nothing);  // a feature
		EXPECT(Named({id, 5, {UNIT_LIMIT + 9.f, 10.f, 0.f, 20.f, 300.f}}) == nothing);
	}
	EXPECT(Named({reason8::CMD_RESURRECT_ID, 1, {77.f}}) == nothing);  // a unit
	EXPECT(Named({reason8::CMD_RESURRECT_ID, 1, {UNIT_LIMIT - 1.f}}) == nothing);
}

void AParameterThatIsNoIdNamesNothing()
{
	constexpr float TWO_TO_THE_31 = 2147483648.f;
	EXPECT(reason8::IdOf(0.f) == 0);
	EXPECT(reason8::IdOf(std::nextafter(TWO_TO_THE_31, 0.f)) == 2147483520);
	const std::pair nothing{reason8::WorkTarget::Kind::NONE, -1};
	constexpr float INFINITE = std::numeric_limits<float>::infinity();
	for (const float parameter :
		{-1.f, TWO_TO_THE_31, std::numeric_limits<float>::max(), INFINITE, -INFINITE, std::numeric_limits<float>::quiet_NaN()}) {
		EXPECT(!reason8::IdOf(parameter).has_value());
		EXPECT(Named({reason8::CMD_RECLAIM_ID, 1, {parameter}}) == nothing);
	}
}

void ABuilderWorksOnceItsTargetIsInRange()
{
	using reason8::Work;
	const reason8::BuildReach builder{.x = 100.f, .z = 200.f, .range = 130.f};
	const int build = -12;
	EXPECT(reason8::WorkUnderWay(build, reason8::WorkPlace{260.f, 200.f, 30.f}, builder) == Work::BUILD);
	EXPECT(reason8::WorkUnderWay(build, reason8::WorkPlace{261.f, 200.f, 30.f}, builder) == Work::NONE);
	EXPECT(reason8::WorkUnderWay(build, std::nullopt, builder) == Work::NONE);
	EXPECT(reason8::WorkUnderWay(reason8::CMD_RECLAIM_ID, reason8::WorkPlace{100.f, 300.f, 0.f}, builder) == Work::RECLAIM);

	// on the way it shows no work: none for one that worked before, and no task for one that never did
	reason8::WorkedBuilders workedBuilders;
	const reason8::WorkPlace distant{900.f, 200.f, 30.f};
	const reason8::WorkPlace close{150.f, 200.f, 30.f};
	EXPECT(workedBuilders.TaskOf(7, reason8::WorkUnderWay(build, distant, builder), WORK_TASK_IDS) == -1);
	EXPECT(workedBuilders.TaskOf(7, reason8::WorkUnderWay(build, close, builder), WORK_TASK_IDS) == 1);
	EXPECT(workedBuilders.TaskOf(7, reason8::WorkUnderWay(build, distant, builder), WORK_TASK_IDS) == 0);
}

void HelpingToBuildIsBuilding()
{
	using reason8::Work;
	const reason8::BuildReach turret{.x = 100.f, .z = 200.f, .range = 400.f};
	reason8::WorkPlace target{.x = 300.f, .z = 200.f, .radius = 30.f, .isBeingBuilt = true};
	EXPECT(reason8::WorkUnderWay(reason8::CMD_REPAIR_ID, target, turret) == Work::BUILD);
	EXPECT(reason8::WorkUnderWay(reason8::CMD_RECLAIM_ID, target, turret) == Work::RECLAIM);
	EXPECT(reason8::WorkUnderWay(reason8::CMD_CAPTURE_ID, target, turret) == Work::CAPTURE);
	target.isBeingBuilt = false;
	EXPECT(reason8::WorkUnderWay(reason8::CMD_REPAIR_ID, target, turret) == Work::REPAIR);
	target = {.x = 900.f, .z = 200.f, .radius = 30.f, .isBeingBuilt = true};
	EXPECT(reason8::WorkUnderWay(reason8::CMD_REPAIR_ID, target, turret) == Work::NONE);
}

void ABuilderHasNoTaskUntilItWorks()
{
	using reason8::Work;
	reason8::WorkedBuilders workedBuilders;
	EXPECT(workedBuilders.TaskOf(7, Work::NONE, WORK_TASK_IDS) == -1);
	EXPECT(workedBuilders.TaskOf(7, Work::RECLAIM, WORK_TASK_IDS) == 3);
	EXPECT(workedBuilders.TaskOf(7, Work::NONE, WORK_TASK_IDS) == 0);
	EXPECT(workedBuilders.TaskOf(8, Work::NONE, WORK_TASK_IDS) == -1);
	workedBuilders.Forget(7);  // the engine gave its id to a new unit
	EXPECT(workedBuilders.TaskOf(7, Work::NONE, WORK_TASK_IDS) == -1);
}

}  // namespace

int main()
{
	MaskRemovesAndRescales();
	NoAnswersAndNothingPossible();
	BelowThresholdNamesTheBest();
	SamplesOnlyAboveTheThreshold();
	TheMaskComesBeforeTheThreshold();
	JobsAreKnown();
	HistoryCountsStepsAndOrders();
	HistoryChainsRuns();
	UnitDefIdsRunFromOneToTheCount();
	TypesAndFactions();
	RoundedAsTheExportWrites();
	EndedAtOnceIsShortAndEmpty();
	AnOrderIsCarriedOutOnceItsTaskLasts();
	TheHistoryHasAnOrderThatWasNotCarriedOut();
	AnOrderNotCarriedOutIsHeldBack();
	AGoneBuildersHeldBackAnswersDoNotPassToTheNextUnitOfItsId();
	HeldBackAnswersAreNotChosen();
	AnOrderNotGivenIsHeldBackUntilTheNextDecision();
	AnAnswerNeverTriedIsNotHeldBack();
	AChoiceIsDrawnAgainWithoutWhatCannotBeGiven();
	BudgetRefusalStopsDecisionWithoutHoldingBack();
	DyingUnitsAreExcludedFromCountsBuildPowerAndEntities();
	ABuilderIsSentToNoDyingUnitAndNotToItself();
	EnemyExtractorsAreRememberedOnMetalSpots();
	AUnitTheTeamGotIsAFriendInTheSameFrame();
	AnExtractorAnAllyLostIsTheEnemysInTheSameFrame();
	AUnitTheTeamGotIsNotDyingWhateverHadItsId();
	NearestMatchesStableSortIncludingTiesAndLargeInputs();
	ReclaimAndReclaimUnitScoreSeparateTargetSlots();
	V5ScalarsAndHistoryNormalizationMatchPython();
	NeutralMapContactsFollowOwnershipUntilDestruction();
	NeutralUnitsOfTheEnemyAreKeptByTheirAllyTeam();
	GlobalAwarenessScalarsMatchPython();
	OnlyACommanderWithADGunFires();
	QueuedCommandsAreMatchedByTargetAndSite();
	AShotWaitsForTheOrdersOwnCommands();
	AShotGivesTheRestOfTheBatchAgainOnce();
	AShotOverWithinAFrameIsSeenByItsEnd();
	ARefusedShotLeavesTheOrderAlone();
	AShotHeldUntilItExpiresIsWithdrawn();
	AWaitLastsUntilItsShotIsOver();
	AnEnemyOutOfReachInterruptsAnOrderTwiceAtMost();
	AShotThatWentOffKeepsTheReach();
	NoHeldOrderReachesABuilderAfterItEnded();
	TheStopOfAnEndedOrderIsNotWithdrawnWithIt();
	AHeldStopOutlastsOrdersThatGaveNoCommand();
	AHeldShotOfAWaitIsWithdrawnWithIt();
	RetreatReplacesWorkAndHeldFireWithoutAStop();
	JobsWhoseTargetNeedsNothingAreLeftOut();
	AnOrderGivenAgainIsNotIdle();
	ACommanderGivenItsOrderAgainIsBusy();
	AnOrderThatEndedAtOnceUsesNoAttention();
	StandingAtASiteIsNoWorkUntilItsStructureStands();
	ABuilderWorksOnAnyUnfinishedOrDamagedStructureOverItsSite();
	ABuilderDoesNotWorkOnAStructureOutOfItsRangeThoughItsSiteIsInRange();
	OnlyTheOrderABuilderIsOnTellsWhetherItWorks();
	RepairingAResurrectedUnitIsNotTheNextOrder();
	ABuilderAtASiteItCannotStartIsStuck();
	ABuilderIsRememberedAsStuckUntilItGetsAway();
	EachPlaceABuilderGotStuckOnIsForgottenOnItsOwn();
	GettingStuckOnOnePlaceAgainAddsNoOther();
	ABuilderThatNeverArrivesIsTakenForWalledInLongerEachTime();
	GettingStuckAtTheWorkDoesNotKeepTheTimesOnTheWay();
	AUnitThatLeftIsNotStuckWhenItComesBack();
	ThePathsOfAFrameAreSharedByAllBuilders();
	ASearchCutShortGoesOnOnlyWhereAndWhileItHolds();
	AWayOutInALaterFrameEndsTheSearch();
	FactoriesHaveNoWorkTask();
	EachCommandIsForItsWork();
	ACommandNamesItsTargetInEachOfItsForms();
	ABuildOfNoTypeOfTheGameNamesNothing();
	AJobNamesOnlyWhatItCanWorkOn();
	AParameterThatIsNoIdNamesNothing();
	ABuilderWorksOnceItsTargetIsInRange();
	HelpingToBuildIsBuilding();
	ABuilderHasNoTaskUntilItWorks();
	ASearchKeepsTheWaysItBeganWith();
	AWayOutMayEndOnceItIsFarEnough();
	WaysThatCannotLeadOutAreTriedLast();
	AStuckBuilderGetsWorkItCanGetTo();
	AWalledInBuilderIsNotToldToBuildOnTheOnlyGroundItHas();
	AStructureTurnedOnItsSideTakesOtherGround();
	ABuilderThatCanStepAsideMayBuildWhereItStands();
	AWalledInBuilderBuildsFromAnyPlaceOnItsWay();
	ABuilderNoPathWasLookedForMayBuildWhereItStands();
	ThePathOfABuilderWithAWayOutKeepsItFromNoSite();
	AUnitAtTheEdgeTakesGroundOnTheMap();
	APlaceIsRefusedByWhereItIsOrderedNotByWhereItSnapsTo();
	OnlyTheSiteItselfIsRefusedNotTheCellAroundIt();
	ACellNearARefusedPlaceIsSearchedForASiteFarEnoughAway();
	AWalledInBuilderDoesNotHelpBuildBehindTheWall();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_next_order: all passed\n");
	return EXIT_SUCCESS;
}
