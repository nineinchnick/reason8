/* Tests of PlacesAndTargets.h, OwnOrders.h, FactoryCounts.h and FactoryHelp.h without the engine. ai/native/build.sh
 * compiles and runs it before it builds the library:
 *
 *   g++ -std=c++20 -I ai/native ai/native/test_own_orders.cpp -o test_own_orders && ./test_own_orders
 *
 * GPL-2.0-or-later. */

#include "Budget.h"
#include "FactoryCounts.h"
#include "FactoryHelp.h"
#include "FactoryLooks.h"
#include "OwnOrders.h"
#include "PlacesAndTargets.h"
#include "SiteSearch.h"
#include "Timing.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using reason8::Candidate;
using reason8::Claims;
using reason8::NearestCandidate;
using reason8::OwnOrder;
using reason8::Pick;
using reason8::PlaceRequest;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_own_orders.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

void OnlyTargetedResurrectionAddsTheUnitLimit()
{
	using reason8::Command;
	using reason8::FeatureCommandTarget;
	for (int limit : {4000, 32000}) {
		std::vector<int> sent;
		reason8::Throttle<int> throttle(reason8::ActionCounter({{30, 1, 0}}), [&sent](int& target) {
			sent.push_back(target);
			return 0;
		});
		throttle.Submit(0, 1, 125, false, false, FeatureCommandTarget(Command::RESURRECT, 0, limit));
		throttle.Submit(10, 2, 125, false, false, FeatureCommandTarget(Command::RESURRECT, 31999, limit));
		EXPECT((sent == std::vector<int>{limit}));
		EXPECT(throttle.Held() == 1);
		throttle.Update(30);
		EXPECT((sent == std::vector<int>{limit, limit + 31999}));
		EXPECT(FeatureCommandTarget(Command::RECLAIM, 31999, limit) == 31999);
		EXPECT(FeatureCommandTarget(Command::RESURRECT, -1, limit) == -1);
		EXPECT(FeatureCommandTarget(Command::RECLAIM, -1, limit) == -1);
		EXPECT(FeatureCommandTarget(Command::RESURRECT, std::numeric_limits<int>::max(), limit) == -1);
	}
	EXPECT(FeatureCommandTarget(Command::RESURRECT, 1, 0) == -1);
}

Candidate CandidateAt(int id, float x, float z)
{
	Candidate candidate;
	candidate.id = id;
	candidate.x = x;
	candidate.z = z;
	return candidate;
}

PlaceRequest At(float x, float z)
{
	PlaceRequest request;
	request.answer = "armmex";
	request.x = x;
	request.z = z;
	return request;
}

void TheNearestCandidateIsChosen()
{
	NearestCandidate nearest;
	const std::vector<Candidate> targets = {CandidateAt(1, 500.f, 0.f), CandidateAt(2, 100.f, 100.f), CandidateAt(3, -300.f, 0.f)};
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::TARGET, targets) == 1);
	EXPECT(nearest.Choose(At(-250.f, 0.f), Pick::SITE, targets) == 2);
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::TARGET, {}) == -1);
	// a tie goes to the first
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::TARGET, {CandidateAt(1, 10.f, 0.f), CandidateAt(2, -10.f, 0.f)}) == 0);
}

void AUsualSpotComesBeforeANearerOne()
{
	NearestCandidate nearest;
	std::vector<Candidate> spots = {CandidateAt(10, 50.f, 0.f), CandidateAt(11, 900.f, 0.f), CandidateAt(12, 600.f, 0.f)};
	spots[1].usualRank = 3;
	spots[2].usualRank = 2;
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::SPOT, spots) == 2);  // the lowest rank, not the nearest
	spots[1].usualRank = 0;
	spots[2].usualRank = 0;
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::SPOT, spots) == 0);  // none usual: the nearest
	// ranks count only for spots: a site or target goes to the nearest
	spots[1].usualRank = 1;
	EXPECT(nearest.Choose(At(0.f, 0.f), Pick::SITE, spots) == 0);
}

void AnExtractorIsOrderedExactlyOnTheOwnLesserOne()
{
	using reason8::SpotUse;
	using reason8::StandingExtractor;
	using reason8::UseOfSpot;
	auto extractor = [](float x, float extracts, bool own, bool finished) {
		StandingExtractor standing;
		standing.x = x;
		standing.z = 2 * x;
		standing.extracts = extracts;
		standing.own = own;
		standing.finished = finished;
		return standing;
	};
	// the place a structure was built on, from the middle the engine tells of it
	EXPECT(reason8::OnBuildGrid(11152.f) == 11152.f && reason8::OnBuildGrid(11151.7f) == 11152.f);
	EXPECT(reason8::OnBuildGrid(1672.4f) == 1672.f && reason8::OnBuildGrid(-3.9f) == 0.f);
	const float first = 0.001f, second = 0.004f;
	const StandingExtractor other = extractor(0.f, first, true, true);
	const StandingExtractor* found = &other;
	// a free spot: the order keeps the spot's own place
	EXPECT(UseOfSpot(second, {}, found) == SpotUse::FREE && found == nullptr);
	// the team's own finished first-tier extractor is what a second-tier one goes on
	const std::vector<StandingExtractor> own = {extractor(1352.f, first, true, true)};
	EXPECT(UseOfSpot(second, own, found) == SpotUse::UPGRADE && found != nullptr && found->x == 1352.f && found->z == 2704.f);
	// the spot is taken for another first-tier one, and when its extractor is as good as the new one
	EXPECT(UseOfSpot(first, own, found) == SpotUse::TAKEN && found == nullptr);
	EXPECT(UseOfSpot(second, {extractor(1352.f, second, true, true)}, found) == SpotUse::TAKEN);
	// and while its own extractor is still being built
	EXPECT(UseOfSpot(second, {extractor(1352.f, first, true, false)}, found) == SpotUse::TAKEN && found == nullptr);
	// an ally's finished first-tier extractor is upgraded as the team's own is, for the ally
	const std::vector<StandingExtractor> allys = {extractor(1352.f, first, false, true)};
	EXPECT(UseOfSpot(second, allys, found) == SpotUse::UPGRADE && found != nullptr && found->x == 1352.f && !found->own);
	// an ally's that is no worse or unfinished takes the spot, as the team's own does
	EXPECT(UseOfSpot(first, allys, found) == SpotUse::TAKEN && found == nullptr);
	EXPECT(UseOfSpot(second, {extractor(1352.f, second, false, true)}, found) == SpotUse::TAKEN);
	EXPECT(UseOfSpot(second, {extractor(1352.f, first, false, false)}, found) == SpotUse::TAKEN && found == nullptr);
	// two extractors on a spot (an upgrade under way, the new one on the old): not another
	const std::vector<StandingExtractor> under_way = {extractor(1352.f, first, true, true), extractor(1352.f, second, true, false)};
	EXPECT(UseOfSpot(second, under_way, found) == SpotUse::TAKEN && found == nullptr);
	EXPECT(UseOfSpot(0.008f, {extractor(10.f, first, false, true), extractor(30.f, first, true, true)}, found) == SpotUse::TAKEN);
	// an order placed on an ally's extractor made the ally's one: the game hands it over at
	// its start, and the old one stands under it until it is finished
	using reason8::BuiltForAnAlly;
	const std::vector<StandingExtractor> handed = {extractor(1352.f, first, false, true), extractor(1352.f, second, false, false)};
	found = BuiltForAnAlly(1352.f, 2704.f, second, handed);
	EXPECT(found != nullptr && !found->finished && found->extracts == second);
	// the finished new one alone, the old one gone
	const std::vector<StandingExtractor> finished_alone = {extractor(1352.f, second, false, true)};
	found = BuiltForAnAlly(1352.f, 2704.f, second, finished_alone);
	EXPECT(found != nullptr && found->finished);
	// not while only the old one stands there, not at another place, and not the team's own
	EXPECT(BuiltForAnAlly(1352.f, 2704.f, second, allys) == nullptr);
	EXPECT(BuiltForAnAlly(1360.f, 2704.f, second, handed) == nullptr);
	EXPECT(BuiltForAnAlly(1352.f, 2704.f, second, {extractor(1352.f, second, true, true)}) == nullptr);
}

void ABuilderThatNeitherMovesNorWorksIsStuck()
{
	OwnOrder order;
	order.lastX = 0.f;
	order.lastZ = 0.f;
	order.progressFrame = 100;
	EXPECT(!reason8::Stuck(order, 100 + reason8::STUCK_FRAMES - 1, 10.f, 0.f, false));
	EXPECT(reason8::Stuck(order, 100 + reason8::STUCK_FRAMES, 10.f, 0.f, false));
	// moving is progress
	EXPECT(!reason8::Stuck(order, 1000, 100.f, 0.f, false));
	EXPECT(order.progressFrame == 1000 && order.lastX == 100.f);
	EXPECT(!reason8::Stuck(order, 1000 + reason8::STUCK_FRAMES - 1, 110.f, 0.f, false));
	// so is working where it stands
	EXPECT(!reason8::Stuck(order, 1000 + reason8::STUCK_FRAMES, 100.f, 0.f, true));
	EXPECT(order.progressFrame == 1000 + reason8::STUCK_FRAMES);
}

void AnIdleUnitEndsNoOrderWhoseCommandHasNotArrived()
{
	using reason8::FollowCommands;
	using reason8::IsLost;
	const int build = reason8::EngineCommandId(reason8::Command::BUILD, 170);
	EXPECT(build == -170);
	OwnOrder order;
	order.command = reason8::Command::BUILD;
	reason8::CommandsGiven(order, build);
	// the governor holds the command: however long, the unit is not idle
	FollowCommands(order, {}, 101, true, {});
	EXPECT(!order.arrived && order.letGoFrame < 0);
	EXPECT(!IsLost(order, 101 + 10 * reason8::LOST_FRAMES));
	// let go at 160 and on its way: a command from before (the move out of the
	// factory) is not the order's
	FollowCommands(order, {}, 160, false, {10});
	EXPECT(!order.arrived && order.letGoFrame == 160);
	EXPECT(!IsLost(order, 160 + reason8::LOST_FRAMES - 1));
	// with the unit, behind a command the engine put before it
	FollowCommands(order, {}, 190, false, {90, build});
	EXPECT(order.arrived);
	EXPECT(IsLost(order, 191));  // and gone again: the unit is idle
	// placed again: on its way anew
	reason8::CommandsGiven(order, build);
	EXPECT(!order.arrived && order.letGoFrame < 0 && !IsLost(order, 200));
	// a command the game denies never shows: idle LOST_FRAMES after it was let go
	FollowCommands(order, {}, 201, false, {});
	EXPECT(!IsLost(order, 201 + reason8::LOST_FRAMES - 1));
	EXPECT(IsLost(order, 201 + reason8::LOST_FRAMES));
}

void ACommandFromBeforeIsNotTheOrders()
{
	const int guard = reason8::EngineCommandId(reason8::Command::GUARD, 0);
	OwnOrder order;
	order.command = reason8::Command::GUARD;
	reason8::CommandsGiven(order, guard);
	// the guard before timed out and its stop is on its way: the unit still has it
	reason8::CommandsOnTheirWay(order, {}, {guard});
	reason8::FollowCommands(order, {}, 101, false, {guard});
	EXPECT(!order.arrived);
	// the engine finishes the old guard when the stop lands: not this order's
	reason8::CommandFinished(order, {}, guard);
	EXPECT(!order.arrived);
	reason8::FollowCommands(order, {}, 120, false, {});
	EXPECT(!order.arrived && order.olderCommands == 0);
	// its own
	reason8::FollowCommands(order, {}, 130, false, {guard});
	EXPECT(order.arrived);
}

/* A factory on repeat puts what it built back into its queue, so an order for a
 * type it builds already never sees the older ones go. */
void MoreOfATypeOnRepeatArrives()
{
	const int build = reason8::EngineCommandId(reason8::Command::BUILD, 170);
	const auto givenTo = [build](const std::vector<int>& queue, bool onRepeat) {
		OwnOrder order;
		order.command = reason8::Command::BUILD;
		reason8::CommandsGiven(order, build);
		reason8::CommandsOnTheirWay(order, {}, queue, onRepeat);
		return order;
	};
	OwnOrder added = givenTo({build, -5, build}, true);
	reason8::FollowCommands(added, {}, 101, false, {build, -5, build});
	reason8::FollowCommands(added, {}, 110, false, {-5, build, build});  // one built and put back
	reason8::CommandFinished(added, {}, reason8::ANY_BUILD);  // an older one, as far as anyone knows
	EXPECT(!added.arrived);
	reason8::FollowCommands(added, {}, 130, false, {-5, build, build, build});
	EXPECT(added.arrived);
	// in place of the older ones there are no more than before
	OwnOrder replacing = givenTo({build, build}, true);
	reason8::FollowCommands(replacing, {}, 101, true, {build, build});
	reason8::FollowCommands(replacing, {}, 200, false, {build, build});
	reason8::FollowCommands(replacing, {}, 200 + reason8::LOST_FRAMES - 1, false, {build});
	EXPECT(!replacing.arrived);
	reason8::FollowCommands(replacing, {}, 200 + reason8::LOST_FRAMES, false, {build});
	EXPECT(replacing.arrived);
	// without repeat the older ones get done, and the order waits for that
	OwnOrder waiting = givenTo({build}, false);
	reason8::FollowCommands(waiting, {}, 101, false, {build, build});
	reason8::FollowCommands(waiting, {}, 101 + 2 * reason8::LOST_FRAMES, false, {build});
	EXPECT(!waiting.arrived);
}

void AFinishedCommandWasWithTheUnit()
{
	OwnOrder order;
	order.command = reason8::Command::REPAIR;
	reason8::CommandsGiven(order, reason8::EngineCommandId(reason8::Command::REPAIR, 0));
	reason8::CommandsOnTheirWay(order, {}, {});
	reason8::CommandFinished(order, {}, 25);  // a guard: not it
	EXPECT(!order.arrived);
	reason8::CommandFinished(order, {}, reason8::ANY_BUILD);
	EXPECT(!order.arrived);
	// a repair with nothing to repair comes and goes within a frame
	reason8::CommandFinished(order, {}, 40);
	EXPECT(order.arrived && reason8::IsLost(order, 0));
	// the event tells a build without its type: any build is the order's
	OwnOrder build;
	build.command = reason8::Command::BUILD;
	reason8::CommandsGiven(build, reason8::EngineCommandId(reason8::Command::BUILD, 1));
	reason8::CommandFinished(build, {}, 40);
	EXPECT(!build.arrived);
	reason8::CommandFinished(build, {}, reason8::ANY_BUILD);
	EXPECT(build.arrived);
}

void ACommandOfTheBatchIsTheOrdersToo()
{
	OwnOrder first;
	first.command = reason8::Command::BUILD;
	reason8::CommandsGiven(first, reason8::EngineCommandId(reason8::Command::BUILD, 170));
	OwnOrder queued;
	queued.command = reason8::Command::RECLAIM;
	reason8::CommandsGiven(queued, reason8::EngineCommandId(reason8::Command::RECLAIM, 0));
	EXPECT(reason8::IsCommandOf(first, {queued}, -170));
	EXPECT(reason8::IsCommandOf(first, {queued}, 90));
	EXPECT(!reason8::IsCommandOf(first, {queued}, 40));
	EXPECT(!reason8::IsCommandOf(first, {queued}, 0));  // an order without a command has none
	// the game denied the first, the unit works on the second: on its order
	reason8::FollowCommands(first, {queued}, 130, false, {90});
	EXPECT(first.arrived);
	EXPECT(reason8::EngineCommandId(reason8::Command::WAIT, 0) == 0);
	EXPECT(reason8::EngineCommandId(reason8::Command::HELP_BUILD, 0) == reason8::EngineCommandId(reason8::Command::REPAIR, 0));
}

void ConstructionNeedsEverySiteToFinish()
{
	using reason8::Construction;
	using reason8::ConstructionQueue;
	using reason8::End;
	using reason8::ReactionUnits;
	using reason8::SiteCommand;

	OwnOrder first;
	first.command = reason8::Command::BUILD;
	first.pick = Pick::SITE;
	first.commandId = -249;
	first.x = 4336;
	first.z = 7344;
	first.siteX = 4344;
	first.siteZ = 7352;
	std::vector<OwnOrder> batch{first, first};
	batch[0].x = 4416;
	batch[0].siteX = 4424;
	batch[1].z = 6992;
	batch[1].siteZ = 7000;
	const SiteCommand one{-249, 4336, 7344};
	const SiteCommand two{-249, 4416, 7344};
	const SiteCommand three{-249, 4336, 6992};
	const SiteCommand move{reason8::MOVE_COMMAND_ID, 4500, 7500};
	ConstructionQueue queue;
	EXPECT(!queue.Observe(first, batch, {one, two, three}, false));
	EXPECT(queue.remaining == 3);
	EXPECT(reason8::StartedSite(first, batch, {-250, 4336, 7344}) == nullptr);
	EXPECT(reason8::StartedSite(first, batch, {-249, 4336, 7500}) == nullptr);
	EXPECT(reason8::StartedSite(first, batch, {-249, 4424, 7352}) == &batch[0]);
	EXPECT(reason8::StartedSite(first, batch, {-249, 4424, 7350}) == &batch[0]);  // model centre offset
	EXPECT(reason8::StartedSite(first, batch, {-249, 4424, 7336}) == nullptr);  // adjacent build site
	EXPECT(reason8::StartedSite(first, batch, {-249, 4344, 7352}) == &first);
	// The active command identifies the exact site even for an offset model.
	EXPECT(reason8::StartedSite(first, batch, {-249, 4344, 7336}, &one) == &first);
	EXPECT(reason8::StartedSite(first, batch, {-249, 4419, 7352}, &two) == &batch[0]);
	EXPECT(reason8::StartedSite(first, batch, {-250, 4344, 7336}, &one) == nullptr);
	OwnOrder lost = first;
	lost.startedUnit = 71;
	std::vector<OwnOrder> reused{lost};
	reason8::StartedConstruction{42, 1}.Finish(lost, reused, 71);
	EXPECT(!lost.finished && reused[0].finished);
	first.startedUnit = 18930;
	reason8::StartedConstruction{42, 0}.Finish(first, batch, 18930);
	EXPECT(reason8::StartedSite(first, batch, one) == nullptr);
	EXPECT(!queue.Observe(first, batch, {two, three}, false));
	EXPECT(queue.remaining == 2);
	batch[0].startedUnit = 71;
	reason8::StartedConstruction{42, 1}.Finish(first, batch, 71);
	EXPECT(!queue.Observe(first, batch, {move, three}, false));  // a temporary move
	EXPECT(queue.remaining == 1 && !queue.interrupted);

	Construction progress;
	progress.Count(first);
	progress.Count(batch[0]);
	progress.Count(batch[1]);
	EXPECT(progress.Outcome(false) == End::UNFINISHED);
	ConstructionQueue redirect = queue;
	redirect.playerMove = true;
	const char* player = redirect.Observe(first, batch, {move}, false);
	EXPECT(player && std::string(player) == "player");
	ConstructionQueue expired = queue;
	EXPECT(std::string(expired.ReplacedByMove()) == "unknown");
	EXPECT(progress.Outcome(expired.interrupted) == End::INTERRUPTED);
	const char* unknown = queue.Observe(first, batch, {move}, false);
	EXPECT(unknown && std::string(unknown) == "unknown");
	EXPECT(progress.Outcome(queue.interrupted) == End::INTERRUPTED);
	EXPECT(ReactionUnits(first, batch, End::INTERRUPTED, progress.finished) == 2);
	EXPECT(ReactionUnits(first, batch, End::STUCK, progress.finished) == 2);
	EXPECT(ReactionUnits(first, batch, End::RETREATED, progress.finished) == 0);
	EXPECT(ReactionUnits(first, batch, End::DESTROYED, progress.finished) == 0);
	EXPECT(ReactionUnits(first, batch, End::GIVEN, progress.finished) == 0);

	// Same commands without the move. A start alone is still unfinished.
	batch[1].startedUnit = 76;
	Construction partial;
	partial.Count(first);
	partial.Count(batch[0]);
	partial.Count(batch[1]);
	EXPECT(partial.started == 3 && partial.finished == 2);
	EXPECT(partial.Outcome(false) == End::UNFINISHED);
	EXPECT(ReactionUnits(first, batch, End::UNFINISHED, partial.finished) == 2);
	reason8::StartedConstruction{42, 2}.Finish(first, batch, 76);
	Construction complete;
	complete.Count(first);
	complete.Count(batch[0]);
	complete.Count(batch[1]);
	EXPECT(complete.Outcome(false) == End::DONE);
	EXPECT(ReactionUnits(first, batch, End::DONE, complete.finished) == 3);
}

void DeferredConstructionAndRedirects()
{
	using reason8::End;
	OwnOrder build;
	build.command = reason8::Command::BUILD;
	build.pick = Pick::SPOT;
	build.commandId = -12;
	build.x = 128;
	build.z = 256;
	OwnOrder job;
	job.command = reason8::Command::REPAIR;
	job.commandId = 40;
	job.targetId = 42;
	const float target[] = {42};
	const float feature[] = {32042};
	const float position[] = {128, 0, 256};
	EXPECT(reason8::RecoveryMatches(job, 40, target, 1, 32000));
	EXPECT(!reason8::RecoveryMatches(job, 40, feature, 1, 32000));
	OwnOrder guard = job;
	guard.command = reason8::Command::GUARD;
	guard.commandId = 25;
	EXPECT(!reason8::RecoveryMatches(guard, 25, target, 1, 32000));
	OwnOrder reclaim = job;
	reclaim.command = reason8::Command::RECLAIM;
	reclaim.commandId = 90;
	EXPECT(reason8::RecoveryMatches(reclaim, 90, feature, 1, 32000));
	EXPECT(!reason8::RecoveryMatches(reclaim, 90, target, 1, 32000));
	EXPECT(reason8::RecoveryMatches(build, -12, position, 3, 32000));
	EXPECT(!reason8::RecoveryMatches(build, -12, position, 2, 32000));
	OwnOrder started = build;
	started.startedUnit = 77;
	EXPECT(!reason8::RecoveryMatches(started, -12, position, 3, 32000));
	reason8::ConstructionQueue queue;
	const reason8::SiteCommand move{reason8::MOVE_COMMAND_ID, 64, 128};
	const reason8::SiteCommand site{-12, 128, 256};
	EXPECT(!queue.Observe(job, {build}, {{-12, 128, 288}}, false));  // same type elsewhere
	EXPECT(!queue.Observe(job, {build}, {move}, false));
	EXPECT(!queue.interrupted);
	queue.deferredUntil = 100 + reason8::LOST_FRAMES;
	EXPECT(queue.Pending(100, true));
	EXPECT(queue.Pending(101, false));  // released, still in transit
	EXPECT(!queue.Pending(100 + reason8::LOST_FRAMES, false));
	EXPECT(!queue.Observe(job, {build}, {site}, false));
	EXPECT(!queue.Pending(110, false));  // the Shift order arrived
	reason8::ConstructionQueue appended = queue;
	const reason8::SiteCommand waypoint{reason8::MOVE_COMMAND_ID, 64, 128, true};
	EXPECT(!appended.Observe(job, {build}, {site, waypoint}, false));
	// A replacement can expire before another queue snapshot. Until the
	// build finishes, its queued waypoint does not protect it from a redirect.
	auto expired = appended;
	EXPECT(expired.remaining == 1);
	EXPECT(expired.ReplacedByMove() && expired.interrupted);
	// At build completion, refresh the queue before the waypoint can finish.
	EXPECT(!appended.Observe(job, {build}, {waypoint}, false));
	EXPECT(!appended.interrupted && appended.remaining == 0);
	const char* source = queue.Observe(job, {build}, {move}, false);
	EXPECT(source && std::string(source) == "unknown");
	reason8::Construction nothing;
	nothing.Count(job);
	nothing.Count(build);
	EXPECT(nothing.Outcome(false) == End::NOTHING_STARTED);
	EXPECT(nothing.Outcome(queue.interrupted) == End::INTERRUPTED);  // no placement retry
	EXPECT(reason8::ReactionUnits(job, {build}, End::INTERRUPTED, nothing.finished) == 0);
	reason8::Construction ally;
	ally.Count(build, End::DONE);
	EXPECT(ally.Outcome(false) == End::DONE);
}

void ALongDragTracksTheEntireRemainingQueue()
{
	OwnOrder first;
	first.command = reason8::Command::BUILD;
	first.pick = Pick::SITE;
	first.commandId = -12;
	first.x = 128;
	first.z = 256;
	std::vector<OwnOrder> batch;
	std::vector<reason8::SiteCommand> remaining;
	for (int index = 1; index < 16; ++index) {
		OwnOrder site = first;
		site.x += 64 * index;
		batch.push_back(site);
		remaining.push_back({site.commandId, site.x, site.z});
	}
	reason8::ConstructionQueue queue;
	EXPECT(!queue.Observe(first, batch, remaining, false));
	EXPECT(queue.remaining == 15);
	const reason8::SiteCommand move{reason8::MOVE_COMMAND_ID, 64, 128};
	EXPECT(queue.Observe(first, batch, {move}, false) != nullptr);
	EXPECT(queue.interrupted && queue.remaining == 15);
}

void ASpotOrFeatureGoesToOneOrder()
{
	Claims claims;
	claims.Take(Pick::SPOT, 7, 1);
	EXPECT(claims.TakenByOther(Pick::SPOT, 7, 2));
	EXPECT(!claims.TakenByOther(Pick::SPOT, 7, 1));  // its own order's
	EXPECT(!claims.TakenByOther(Pick::TARGET, 7, 2));  // a feature 7 is not the spot 7
	claims.Take(Pick::TARGET, 7, 3);
	EXPECT(claims.TakenByOther(Pick::TARGET, 7, 2));
	claims.Free(1);
	EXPECT(!claims.TakenByOther(Pick::SPOT, 7, 2));
	EXPECT(claims.TakenByOther(Pick::TARGET, 7, 2));
}

void PlannedSitesDoNotOverlap()
{
	Claims claims;
	claims.TakeSite(100.f, 100.f, 40.f, 1);
	EXPECT(claims.SiteTakenByOther(150.f, 100.f, 40.f, 2));
	EXPECT(!claims.SiteTakenByOther(181.f, 100.f, 40.f, 2));
	EXPECT(!claims.SiteTakenByOther(150.f, 100.f, 40.f, 1));
	claims.Free(1);
	EXPECT(!claims.SiteTakenByOther(150.f, 100.f, 40.f, 2));
}

void ARefusedPlaceIsLeftOutForAWhile()
{
	Claims claims;
	claims.Refused(Pick::SPOT, 4, 1000);
	EXPECT(claims.IsRefused(Pick::SPOT, 4, 1000));
	EXPECT(claims.IsRefused(Pick::SPOT, 4, 1000 + reason8::REFUSED_FRAMES - 1));
	EXPECT(!claims.IsRefused(Pick::SPOT, 4, 1000 + reason8::REFUSED_FRAMES));
	EXPECT(!claims.IsRefused(Pick::TARGET, 4, 1000));
}

void AGuardIsTheLastOrderOfItsBatch()
{
	OwnOrder build;
	build.command = reason8::Command::BUILD;
	OwnOrder guard;
	guard.command = reason8::Command::GUARD;
	EXPECT(!reason8::EndsBatch(build) && reason8::BatchTakes(build));
	EXPECT(reason8::EndsBatch(guard));  // nothing is queued after a guard
	EXPECT(!reason8::BatchTakes(guard));  // nor is a guard queued after another order
	OwnOrder fight;
	fight.command = reason8::Command::FIGHT;
	EXPECT(reason8::EndsBatch(fight) && !reason8::BatchTakes(fight));  // a turret's fight never ends
	EXPECT(std::string(reason8::CommandName(reason8::Command::FIGHT)) == "fight");
	// towards the middle of the map, 50 on each axis: further than 64 from the turret
	EXPECT(reason8::TurretFightPlace(100.f, 7000.f, 8192.f, 8192.f) == std::make_pair(150.f, 6950.f));
	EXPECT(reason8::TurretFightPlace(8000.f, 100.f, 8192.f, 8192.f) == std::make_pair(7950.f, 150.f));
	EXPECT(std::hypot(reason8::TURRET_FIGHT_OFFSET, reason8::TURRET_FIGHT_OFFSET) > 64.f);
}

void TheFirstStructureOfABatchSetsThePriority()
{
	OwnOrder structure;
	structure.command = reason8::Command::BUILD;
	structure.pick = Pick::SITE;
	OwnOrder reclaim;
	reclaim.command = reason8::Command::RECLAIM;
	EXPECT(reason8::PriorityOrder(structure, {structure}) == 0);
	EXPECT(reason8::PriorityOrder(reclaim, {reclaim, structure, structure}) == 2);
	EXPECT(reason8::PriorityOrder(reclaim, {reclaim}) == -1);
}

void OnlyQueuedOrdersThatWereSentEnterTheHistory()
{
	reason8::QueuedAnswers queued;
	queued.Set(3, 100, {"armwin", "armwin", "armmakr"});
	queued.Forget(3, "armwin");  // its target went before it was sent
	EXPECT(queued.Take(3, 99).empty());  // another batch's first
	EXPECT(queued.Take(3, 100) == std::vector<std::string>({"armwin", "armmakr"}));
	EXPECT(queued.Take(3, 100).empty());  // once
	queued.Set(3, 200, {"armwin"});
	queued.Drop(3);  // nothing queued when the first started nothing
	EXPECT(queued.Take(3, 200).empty());
}

void APlannedSiteIsMarkedOnceAndFreedWithItsOrder()
{
	reason8::PlannedSites<int> sites;
	EXPECT(sites.Take(5, {42, 100.f, 200.f, 1}));
	EXPECT(!sites.Take(5, {42, 100.f, 200.f, 1}));  // the same site, a later order of the batch
	EXPECT(sites.Take(5, {42, 148.f, 200.f, 1}));
	EXPECT(sites.Take(6, {42, 100.f, 200.f, 1}));  // another builder's: its own mark
	EXPECT(sites.Free(5).size() == 2);  // both unmarked when the order ends
	EXPECT(sites.Free(5).empty());
	EXPECT(sites.Free(6).size() == 1);
}

void StartingConstructionHandsOffOnlyThatFootprint()
{
	reason8::PlannedSites<int> sites;
	EXPECT(sites.Take(5, {42, 100.f, 200.f, 1}));
	EXPECT(sites.Take(5, {42, 148.f, 200.f, 3}));
	EXPECT(!sites.Start(6, 42, 148.f, 200.f));
	EXPECT(!sites.Start(5, 43, 148.f, 200.f));
	EXPECT(!sites.Start(5, 42, 148.f, 208.f));

	// The second site starts first. Its facing matters when removing the plan.
	const auto started = sites.Start(5, 42, 148.f, 200.f);
	EXPECT(started && started->facing == 3 && started->x == 148.f);
	EXPECT(!sites.Start(5, 42, 148.f, 200.f));
	const auto cancelled = sites.Free(5);
	EXPECT(cancelled.size() == 1 && cancelled.front().x == 100.f);
	EXPECT(sites.Free(5).empty());

	EXPECT(sites.Take(5, {42, 100.f, 200.f, 1}));
	EXPECT(sites.Start(5, 42, 100.f, 200.f).has_value());
	EXPECT(sites.Free(5).empty());  // the real structure keeps its marker
}

void PlacingAgainByTheNearestEndsWithIt()
{
	bool placingAgain = false;
	{
		const reason8::ScopedFlag byNearest(placingAgain);
		EXPECT(placingAgain);
	}
	EXPECT(!placingAgain);
}

void ABatchUsesUpAsManyAsItStarted()
{
	OwnOrder factory;
	factory.command = reason8::Command::BUILD;
	factory.pick = Pick::TARGET;
	factory.units = 5;
	EXPECT(reason8::UnitsStarted(factory, {factory}) == 10);
	OwnOrder structure;
	structure.command = reason8::Command::BUILD;
	structure.pick = Pick::SITE;
	OwnOrder reclaim;
	reclaim.command = reason8::Command::RECLAIM;
	// a builder's drag of five structures started five, as a player's does
	EXPECT(reason8::UnitsStarted(structure, {structure, structure, structure, structure}) == 5);
	EXPECT(reason8::UnitsStarted(reclaim, {}) == 1);
}

void AFactoryOrderMakesAsManyAsAPlayersOrder()
{
	std::istringstream table("# a comment\nphases 300 600\narmpw 2.0 6.04\narmck 1.0 1.37\n");
	reason8::FactoryCounts counts;
	EXPECT(counts.Load(table) == 2);
	EXPECT(counts.Mean("armpw", 10.0) == 2.0);
	EXPECT(counts.Mean("armpw", 300.0) == 6.04);
	EXPECT(counts.Mean("armpw", 5000.0) == 6.04);  // after the last phase, the last one
	EXPECT(counts.Mean("armflea", 10.0) == 1.0);  // not in the table: one unit
	EXPECT(reason8::DrawUnits(6.04, 0.03) == 7);
	EXPECT(reason8::DrawUnits(6.04, 0.05) == 6);
	EXPECT(reason8::DrawUnits(0.5, 0.0) == 1);  // at least one
	double total = 0.0;
	for (int draw = 0; draw < 1000; ++draw) {
		total += reason8::DrawUnits(1.37, (draw + 0.5) / 1000.0);
	}
	EXPECT(std::abs(total / 1000.0 - 1.37) < 1e-9);
}

struct FakePosition {
	float x, z;
	float SqDistance2D(const FakePosition& other) const { return (x - other.x) * (x - other.x) + (z - other.z) * (z - other.z); }
};
struct FakeSector {
	FakePosition position;
};

void TheNearestSectorWhereItCanStandIsFound()
{
	FakeSector water1{{1000.f, 0.f}}, water2{{300.f, 400.f}};
	std::map<int, FakeSector*> water = {{7, &water1}, {9, &water2}};
	float distance = 0.f;
	EXPECT(reason8::NearestSector(water, 3, FakePosition{0.f, 0.f}, distance) == &water2);
	EXPECT(std::abs(distance - 500.f) < 1e-3f);
	// standing in one already: the searches around the place have run
	EXPECT(reason8::NearestSector(water, 9, FakePosition{300.f, 400.f}, distance) == nullptr);
	// a map without water: no sector, never a dereference of none
	const std::map<int, FakeSector*> none;
	EXPECT(reason8::NearestSector(none, 3, FakePosition{0.f, 0.f}, distance) == nullptr);
}

void SiteSearchIsBudgetedInPlacesExamined()
{
	EXPECT(reason8::PositionsWithin(1600.f) == 40000);
	EXPECT(reason8::PositionsWithin(400.f) == 2500);
	EXPECT(reason8::PositionsWithin(16.f) == 4);

	reason8::SiteSearchBudget budget(50000, 60000);
	budget.NewDecision(10);
	EXPECT(budget.Take(10, 2500));  // a small search that finds a site costs little
	EXPECT(budget.Take(10, 40000));
	EXPECT(!budget.Take(10, 10000));  // the decision's places are used up
	budget.NewDecision(10);  // another builder's decision, or an order placed again
	EXPECT(budget.Take(10, 10000));
	EXPECT(!budget.Take(10, 10000));  // the frame's are
	budget.NewDecision(11);
	EXPECT(budget.Take(11, 40000));  // a new frame
	EXPECT(budget.Refused() == 2 && budget.Charged() == 92500);

	constexpr int flyingMobility = -1;
	constexpr int landMobility = 1;
	constexpr int amphibiousMobility = 2;
	constexpr int navalMobility = 3;
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	unplaceable.Remember(42, landMobility, 100.f, 100.f, 1000, 400.f);
	EXPECT(unplaceable.SearchedWithout(42, landMobility, 140.f, 120.f, 1299) == 400.f);  // same mobility, soon after
	EXPECT(unplaceable.SearchedWithout(42, amphibiousMobility, 100.f, 100.f, 1100) == 0.f);  // different mobility: not blocked
	EXPECT(unplaceable.SearchedWithout(42, navalMobility, 100.f, 100.f, 1100) == 0.f);  // naval mobility: not blocked
	EXPECT(unplaceable.SearchedWithout(42, flyingMobility, 100.f, 100.f, 1100) == 0.f);  // flying mobility (-1): not blocked
	EXPECT(unplaceable.SearchedWithout(42, landMobility, 400.f, 20.f, 1100) == 0.f);  // the same square, but 300 away
	EXPECT(unplaceable.SearchedWithout(7, landMobility, 100.f, 100.f, 1100) == 0.f);  // another type
	EXPECT(unplaceable.SearchedWithout(42, landMobility, 100.f, 100.f, 1300) == 0.f);  // forgotten
	// a wider search that found nothing raises it; a narrower one does not lower it
	unplaceable.Remember(42, landMobility, 100.f, 100.f, 1100, 1600.f);
	unplaceable.Remember(42, landMobility, 100.f, 100.f, 1150, 400.f);
	EXPECT(unplaceable.SearchedWithout(42, landMobility, 100.f, 100.f, 1200) == 1600.f);
	// another mobility class remembers and expires independently at the same cell
	unplaceable.Remember(42, amphibiousMobility, 100.f, 100.f, 1200, 800.f);
	unplaceable.Remember(42, flyingMobility, 100.f, 100.f, 1250, 400.f);
	EXPECT(unplaceable.SearchedWithout(42, amphibiousMobility, 100.f, 100.f, 1499) == 800.f);
	EXPECT(unplaceable.SearchedWithout(42, flyingMobility, 100.f, 100.f, 1549) == 400.f);
	EXPECT(unplaceable.SearchedWithout(42, landMobility, 100.f, 100.f, 1450) == 0.f);  // land expired at 1150 + 300
	unplaceable.Prune(1450);  // partial prune: land goes, amphibious + flying remain
	EXPECT(unplaceable.Size() == 2);
	EXPECT(unplaceable.SearchedWithout(42, amphibiousMobility, 100.f, 100.f, 1499) == 800.f);
	EXPECT(unplaceable.SearchedWithout(42, amphibiousMobility, 100.f, 100.f, 1500) == 0.f);  // amphibious expired at 1200 + 300
	unplaceable.Prune(5000);  // remaining expired entries go
	EXPECT(unplaceable.Size() == 0);
}

constexpr reason8::SiteMap TEST_MAP{.width = 8192, .height = 8192};

void RankedCellsGetFullResolutionEvenAfterAWideMiss()
{
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	unplaceable.Remember(1, 1, 0.f, 0.f, 10, 3200.f);
	reason8::SiteSearchBudget budget(4, 80000);
	budget.NewDecision(11);
	const auto fits = [](reason8::SiteProbe probe) {
		return probe.dx == 0.f && probe.dz == 0.f && probe.radius == 16.f && probe.HighResolution();
	};
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP, 0.f, 0.f, 16.f, 0.f, false, 11, fits)
		== reason8::SearchEnd::FOUND);
	EXPECT(budget.Charged() == 4);
}

void OnlyInBoundsProbesSpendTheBudget()
{
	using reason8::SearchEnd;
	constexpr reason8::SiteMap corner{.width = 400, .height = 100};
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	reason8::SiteSearchBudget budget(4, 80000);
	budget.NewDecision(10);
	int calls = 0;
	const auto miss = [&](reason8::SiteProbe probe) {
		++calls;
		EXPECT(probe.dx == 400.f && probe.dz == 100.f);
		return false;
	};
	const float invalid = std::numeric_limits<float>::quiet_NaN();
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, corner, invalid, 0.f, 400.f, 0.f, true, 10, miss)
		== SearchEnd::NONE);
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, corner, 0.f, invalid, 16.f, 0.f, false, 10, miss)
		== SearchEnd::NONE);
	EXPECT(calls == 0 && budget.Charged() == 0 && unplaceable.Size() == 0);
	// The only in-bounds point outside the inner disk is the opposite corner.
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, corner, 0.f, 0.f, 1600.f, 400.f, true, 10, miss)
		== SearchEnd::NONE);
	EXPECT(calls == 1 && budget.Charged() == 4 && budget.Refused() == 0);
}

void SectorSearchChecksTheShoreBeforeWidening()
{
	using reason8::SiteProbe;
	EXPECT((SiteProbe{.dx = 0.f, .dz = 0.f, .radius = 127.f}.HighResolution()));
	EXPECT((!SiteProbe{.dx = 0.f, .dz = 0.f, .radius = 128.f}.HighResolution()));
	EXPECT(reason8::SiteSearchRadius(12, 12, 1200.f) == 3200.f);
	EXPECT(reason8::SiteSearchRadius(12, 12, 1201.f) == 400.f);
	const float reach = reason8::SiteSearchRadius(10, 10, 200.f);
	EXPECT(reach == 1600.f);
	reason8::SiteSearchBudget budget(6000, 80000);
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	budget.NewDecision(10);
	int calls = 0;
	const auto shore = [&](SiteProbe probe) {
		if (++calls == 1) {
			EXPECT(probe.dx == 0.f && probe.dz == 0.f);
			EXPECT(probe.radius == 400.f && !probe.HighResolution());
			return false;
		}
		EXPECT(probe.radius == 16.f && probe.HighResolution());
		return probe.dx == 1300.f && probe.dz == 0.f;
	};
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP, 4096.f, 4096.f, reach, 0.f, true, 10, shore)
		== reason8::SearchEnd::FOUND);
	EXPECT(budget.Charged() == 2500 + (calls - 1) * 4);
}

void SiteSearchStopsAtTheRequestedRadiusAndBreaksTiesByRowThenColumn()
{
	using reason8::SearchEnd;
	using reason8::SiteProbe;
	reason8::SiteSearchBudget budget(60000, 80000);
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	budget.NewDecision(10);
	std::vector<std::pair<float, float>> boundary;
	const auto miss = [&](SiteProbe probe) {
		const float squared = probe.dx * probe.dx + probe.dz * probe.dz;
		EXPECT(squared <= 1200.f * 1200.f);
		if (squared == 1200.f * 1200.f) {
			boundary.emplace_back(probe.dx, probe.dz);
		}
		return false;
	};
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP, 4096.f, 4096.f, 1200.f, 0.f, false, 10, miss)
		== SearchEnd::NONE);
	const std::vector<std::pair<float, float>> expected{{0, -1200}, {-1200, 0}, {1200, 0}, {0, 1200}};
	EXPECT(boundary == expected);
	const auto charged = budget.Charged();
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP, 4096.f, 4096.f, 1200.f, 1200.f, true, 10, miss)
		== SearchEnd::NONE);
	EXPECT(budget.Charged() == charged && unplaceable.Size() == 0);

	const auto distant = [](SiteProbe probe) { return probe.dz == 4000.f; };
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP, 4096.f, 4096.f, 4000.f, 0.f, true, 10, distant)
		== SearchEnd::FOUND);
	EXPECT(unplaceable.Size() == 0);
}

void SiteSearchRespectsEarlierSearchesAndMobility()
{
	using reason8::SearchEnd;
	using reason8::SiteProbe;
	constexpr int land = 1;
	constexpr int amphibious = 2;
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	reason8::SiteSearchBudget budget(2504, 80000);
	int calls = 0;
	const auto miss = [&](SiteProbe) {
		++calls;
		return false;
	};

	// A refused search is not remembered, even after the dense search and one outer probe.
	budget.NewDecision(10);
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, land, TEST_MAP, 0.f, 0.f, 1600.f, 0.f, true, 10, miss)
		== SearchEnd::REFUSED);
	EXPECT(calls == 2 && budget.Charged() == 2504);
	EXPECT(unplaceable.SearchedWithout(1, land, 0.f, 0.f, 11) == 0.f);

	// A search of one order's own (not shared) is not remembered.
	budget.NewDecision(11);
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, land, TEST_MAP, 0.f, 0.f, 400.f, 0.f, false, 11, miss)
		== SearchEnd::NONE);
	EXPECT(unplaceable.SearchedWithout(1, land, 0.f, 0.f, 11) == 0.f);

	unplaceable.Remember(1, land, 0.f, 0.f, 11, 800.f);
	budget.NewDecision(12);
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, land, TEST_MAP, 10.f, 0.f, 400.f, 0.f, true, 12, miss)
		== SearchEnd::REMEMBERED);
	EXPECT(calls == 3);
	// Another mobility class at the same place is not blocked by the land failure.
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, amphibious, TEST_MAP, 0.f, 0.f, 400.f, 0.f, true, 12, miss)
		== SearchEnd::NONE);
	// One probe still fits exactly. Skip the remembered area and stop at the first hit.
	const auto hit = [](SiteProbe probe) {
		EXPECT(probe.dx * probe.dx + probe.dz * probe.dz > 800.f * 800.f);
		return true;
	};
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, land, TEST_MAP, 0.f, 0.f, 1600.f, 400.f, true, 12, hit)
		== SearchEnd::FOUND);
	EXPECT(unplaceable.SearchedWithout(1, land, 0.f, 0.f, 12) == 800.f);
}

void LargeFootprintsReachOpenGroundWithTheSameProbeLimit()
{
	using reason8::SiteProbe;
	EXPECT(reason8::SiteSearchRadius(12, 10) == 1600.f);
	EXPECT(reason8::SiteSearchRadius(10, 12) == 1600.f);
	for (int size : {8, 12, 24}) {
		const float reach = reason8::SiteSearchRadius(size, size);
		const bool large = size >= 12;
		EXPECT(reach == (large ? 3200.f : 1600.f));
		reason8::SiteSearchBudget budget(6000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		std::set<std::pair<int, int>> seen;
		float previous = 400.f * 400.f;
		const int stride = large ? 200 : 100;
		const auto openGround = [&](SiteProbe probe) {
			EXPECT(probe.radius == 16.f && probe.HighResolution());
			EXPECT(std::fmod(probe.dx, stride) == 0 && std::fmod(probe.dz, stride) == 0);
			EXPECT(seen.emplace(static_cast<int>(probe.dx), static_cast<int>(probe.dz)).second);
			const float squared = probe.dx * probe.dx + probe.dz * probe.dz;
			EXPECT(squared > 400.f * 400.f && squared >= previous && squared <= reach * reach);
			previous = squared;
			return probe.dx == 3200.f && probe.dz == 0.f;
		};
		// Unshared widening (refused places or batch sites) still skips the 400 search.
		const auto end = reason8::RunSiteSearch(budget, unplaceable, 1, 1, TEST_MAP,
			4096.f, 4096.f, reach, 400.f, false, 10, openGround);
		EXPECT(end == (large ? reason8::SearchEnd::FOUND : reason8::SearchEnd::NONE));
		EXPECT(seen.contains({0, -600}) && seen.contains({-600, 0}));
		EXPECT(budget.Charged() == 4 * static_cast<int>(seen.size()));
		EXPECT(budget.Charged() <= 6000 - 2500 - 64 * 4);
	}
}

void FailedSearchesLeaveRoomForEveryRedraw()
{
	using reason8::SearchEnd;
	using reason8::SiteProbe;
	reason8::SiteSearchBudget budget(60000, 80000);
	reason8::Unplaceable unplaceable(512.f, 300, 64.f);
	budget.NewDecision(10);
	for (int draw = 1; draw <= 10; ++draw) {
		const auto before = budget.Charged();
		const auto find = [draw](SiteProbe probe) {
			return draw == 10 && probe.dz == 3200.f;
		};
		for (int cell = 0; cell < 64; ++cell) {
			EXPECT(reason8::RunSiteSearch(budget, unplaceable, draw, 1, TEST_MAP, 4096.f, 4096.f, 16.f, 0.f, false, 10, find)
				== SearchEnd::NONE);
		}
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, draw, 1, TEST_MAP, 4096.f, 4096.f, 400.f, 0.f, true, 10, find)
			== SearchEnd::NONE);
		EXPECT(budget.Charged() - before == 64 * 4 + 2500);
		const float reach = draw == 1 ? 1600.f : 3200.f;
		const auto end = reason8::RunSiteSearch(budget, unplaceable, draw, 1, TEST_MAP,
			4096.f, 4096.f, reach, 400.f, true, 10, find);
		EXPECT(end == (draw == 10 ? SearchEnd::FOUND : SearchEnd::NONE));
		EXPECT(unplaceable.SearchedWithout(draw, 1, 4096.f, 4096.f, 10) == (draw == 10 ? 400.f : reach));
		EXPECT(budget.Charged() - before <= 6000);
	}
	EXPECT(budget.Refused() == 0);
	EXPECT(!budget.Take(10, 6000));  // the decision allowance was never reset
	budget.NewDecision(11);
	const auto charged = budget.Charged();
	const auto miss = [](SiteProbe) { return false; };
	EXPECT(reason8::RunSiteSearch(budget, unplaceable, 2, 1, TEST_MAP, 4096.f, 4096.f, 3200.f, 0.f, true, 11, miss)
		== SearchEnd::REMEMBERED);
	EXPECT(budget.Charged() == charged);
}

void ReportsIncludeTheLastDecisionFrameOnce()
{
	reason8::DecisionFrameTimes times;
	EXPECT(times.Snapshot().Count() == 0);
	times.Add(0, 4.0);
	EXPECT(times.Snapshot().Count() == 1 && times.Snapshot().Largest() == 4.0);
	times.Add(0, 2.0);
	times.Add(45, 28.0);
	const auto partial = times.Snapshot();
	EXPECT(partial.Count() == 2 && partial.Largest() == 28.0);
	times.Add(45, 27.0);
	const auto final = times.Snapshot();
	EXPECT(final.Count() == 2 && final.Largest() == 55.0);
	EXPECT(final.Quantile(0.5) >= 6.0 && final.Quantile(0.5) <= 6.3);
	EXPECT(final.Quantile(0.99) == 55.0);
	EXPECT(times.Snapshot().Count() == 2 && partial.Largest() == 28.0);
}

void TimesAreKeptInFixedMemory()
{
	reason8::TimeHistogram times;
	EXPECT(times.Quantile(0.5) == 0.0);
	for (int index = 1; index <= 100; ++index) {
		times.Add(index);  // 1 to 100 ms
	}
	EXPECT(std::abs(times.Quantile(0.5) - 50.0) <= 0.05 * 50.0);
	EXPECT(std::abs(times.Quantile(0.99) - 99.0) <= 0.05 * 99.0);
	EXPECT(times.Largest() == 100.0 && times.Quantile(1.0) == 100.0);
	times.Add(1e9);  // longer than the last bucket: kept as the largest
	EXPECT(times.Largest() == 1e9 && times.Count() == 101);
}

void ADamagedTableMakesNoHugeOrder()
{
	std::istringstream table("phases 300\narmpw 1e9\narmck nan\narmflea -5\n");
	reason8::FactoryCounts counts;
	counts.Load(table);
	EXPECT(counts.Mean("armpw", 10.0) == reason8::MAX_FACTORY_UNITS);
	EXPECT(counts.Mean("armflea", 10.0) == 1.0);
	EXPECT(reason8::DrawUnits(1e300, 0.5) == 100);
	EXPECT(reason8::DrawUnits(std::nan(""), 0.5) == 1);
	EXPECT(reason8::FactoryClicks(reason8::DrawUnits(1e300, 0.5)).size() == 5);
}

void UnitsAreQueuedAsAPlayerClicksThem()
{
	EXPECT(reason8::FactoryClicks(1) == std::vector<short>({0}));
	EXPECT(reason8::FactoryClicks(5) == std::vector<short>({reason8::FACTORY_BY_FIVE}));
	EXPECT(reason8::FactoryClicks(27)
		== std::vector<short>({reason8::FACTORY_BY_TWENTY, reason8::FACTORY_BY_FIVE, 0, 0}));
}

void AFewClicksEmptyAFactorysQueue()
{
	using reason8::ClicksToTakeOut;
	EXPECT(reason8::FACTORY_TAKE_HUNDRED == 112);  // the engine's options: right mouse 16, shift 32, ctrl 64
	EXPECT(ClicksToTakeOut(0) == 0);
	EXPECT(ClicksToTakeOut(1) == 1);
	EXPECT(ClicksToTakeOut(100) == 1);
	EXPECT(ClicksToTakeOut(101) == 2);
}

const auto NOTHING_HELD = [](int) { return false; };

void ARunningFactoryIsLookedAtWhenThePolicyLearnedTo()
{
	reason8::FactoryLooks looks;
	looks.Visited(7, 100);
	std::vector<int> frames;
	for (int frame = 101; frame <= 3000; ++frame) {
		looks.Follow(frame, NOTHING_HELD);
		if (!looks.Due(frame).empty()) {
			frames.push_back(frame);
		}
	}
	EXPECT((frames == std::vector<int>{550, 1450, 2350}));  // 15 s after the visit, then every 30 s
}

void AVisitStartsTheLooksAgain()
{
	reason8::FactoryLooks looks;
	looks.Visited(7, 100);
	EXPECT((looks.Due(550) == std::vector<int>{7}));
	looks.Visited(7, 550);  // the look changed the queue
	EXPECT(looks.Due(999).empty());
	EXPECT((looks.Due(1000) == std::vector<int>{7}));
	looks.Forget(7);
	EXPECT(looks.Due(100000).empty());
}

void FactoriesDueTogetherComeByTheirIds()
{
	reason8::FactoryLooks looks;
	for (int factory : {31, 7, 20000, 12}) {
		looks.Visited(factory, 0);
	}
	EXPECT((looks.Due(450) == std::vector<int>{7, 12, 31, 20000}));
	EXPECT(looks.Due(450).empty());
}

void AVisitCountsFromTheFrameItsCommandsReachTheFactory()
{
	reason8::FactoryLooks looks;
	looks.Visited(7, 100);
	looks.Visited(8, 100);
	for (int frame = 101; frame <= 700; ++frame) {
		looks.Follow(frame, [&](int factory) { return factory == 7 && frame < 300; });
	}
	EXPECT((looks.Due(749) == std::vector<int>{8}));
	EXPECT((looks.Due(750) == std::vector<int>{7}));
	// commands held after they reached it are another order's
	looks.Follow(751, [](int) { return true; });
	EXPECT((looks.Due(1650) == std::vector<int>{7, 8}));
}

void AFactoryIsHelpedOnlyWhenItIsTheBottleneck()
{
	using reason8::Buildee;
	using reason8::FactoryNeedsHelp;
	using reason8::Stock;
	// a bot lab building a construction bot: 110 metal, 1600 energy, build time 3450;
	// a commander's build power 300 spends 9.6 metal and 139 energy a second on it
	const Buildee bot = {true, 110.f, 1600.f, 3450.f};
	EXPECT(std::fabs(reason8::HelperDraw(110.f, 3450.f, 300.f) - 9.565f) < 0.01f);
	const Stock plenty = {800.f, 1000.f, 20.f, 10.f};
	const Stock energy = {3000.f, 4000.f, 300.f, 200.f};
	EXPECT(FactoryNeedsHelp(bot, plenty, energy, 300.f, false));
	// the factory builds nothing
	EXPECT(!FactoryNeedsHelp({}, plenty, energy, 300.f, false));
	// the team stalls on metal: nearly gone, and it pulls more than it earns
	const Stock stalled = {50.f, 1000.f, 5.f, 12.f};
	EXPECT(reason8::Stalls(stalled));
	EXPECT(!FactoryNeedsHelp(bot, stalled, energy, 300.f, false));
	// on energy
	EXPECT(!FactoryNeedsHelp(bot, plenty, {100.f, 1000.f, 20.f, 60.f}, 300.f, false));
	// nearly gone but earning more than it pulls is no stall
	EXPECT(!reason8::Stalls({50.f, 1000.f, 15.f, 12.f}));
	// no stall yet, but the helper's draw would empty the store within 10 s:
	// 60 + (15 - 12 - 9.6) * 10 < 0
	const Stock thin = {300.f, 1000.f, 15.f, 12.f};
	EXPECT(!reason8::Stalls(thin));
	EXPECT(FactoryNeedsHelp(bot, thin, energy, 300.f, false));
	const Stock thinner = {60.f, 200.f, 15.f, 12.f};
	EXPECT(!reason8::Stalls(thinner));
	EXPECT(!FactoryNeedsHelp(bot, thinner, energy, 300.f, false));
	// a helper already guarding goes on while the factory builds and the team does not stall
	EXPECT(FactoryNeedsHelp(bot, thinner, energy, 300.f, true));
	EXPECT(FactoryNeedsHelp(bot, {10.f, 1000.f, 15.f, 14.f}, energy, 300.f, true));
	EXPECT(!FactoryNeedsHelp(bot, stalled, energy, 300.f, true));
	EXPECT(!FactoryNeedsHelp({}, plenty, energy, 300.f, true));
	// no build time: no draw
	EXPECT(reason8::HelperDraw(100.f, 0.f, 300.f) == 0.f);
}

void AnIdleRezbotWaitsLongerEachTime()
{
	EXPECT(reason8::RezbotWaitFrames(1) == reason8::NOTHING_WAIT_FRAMES);
	EXPECT(reason8::RezbotWaitFrames(2) == 2 * reason8::NOTHING_WAIT_FRAMES);
	EXPECT(reason8::RezbotWaitFrames(4) == 8 * reason8::NOTHING_WAIT_FRAMES);
	EXPECT(reason8::RezbotWaitFrames(5) == reason8::REZBOT_WAIT_CAP_FRAMES);
	EXPECT(reason8::RezbotWaitFrames(1000) == reason8::REZBOT_WAIT_CAP_FRAMES);
	const std::set<std::pair<int, int>> before = {{0, 12}, {1, 40}};
	EXPECT(!reason8::EnteredReach(before, before));
	EXPECT(!reason8::EnteredReach(before, std::set<std::pair<int, int>>{{0, 12}}));  // one left: nothing new
	EXPECT(reason8::EnteredReach(before, std::set<std::pair<int, int>>{{0, 12}, {1, 41}}));
}

void ABuilderGivenAwayIsGoneButNotDestroyed()
{
	EXPECT(std::string(reason8::EndName(reason8::End::GIVEN)) == "given");
	EXPECT(reason8::Gone(reason8::End::GIVEN));
	EXPECT(reason8::Gone(reason8::End::DESTROYED));
	EXPECT(!reason8::Gone(reason8::End::NOTHING_STARTED));
	EXPECT(std::string(reason8::EndName(reason8::End::RETREATED)) == "retreated");
	EXPECT(!reason8::Gone(reason8::End::RETREATED));
}

void ADamagedMobileBuilderRetreatsBelowThreshold()
{
	using reason8::ShouldRetreatOnDamage;
	// mobile builder with BARb's 0.8 threshold
	EXPECT(!ShouldRetreatOnDamage(true, 0.9f, 0.8f, false));
	EXPECT(ShouldRetreatOnDamage(true, 0.8f, 0.8f, false));
	EXPECT(ShouldRetreatOnDamage(true, 0.5f, 0.8f, false));
	// unset threshold (< 0) falls back to DEFAULT_RETREAT_HEALTH; 0.f disables HP retreat
	EXPECT(!ShouldRetreatOnDamage(true, 0.85f, -1.f, false));
	EXPECT(ShouldRetreatOnDamage(true, 0.75f, -1.f, false));
	EXPECT(!ShouldRetreatOnDamage(true, 0.1f, 0.f, false));
	// disarmed mobile builder retreats regardless of health
	EXPECT(ShouldRetreatOnDamage(true, 1.0f, 0.8f, true));
	// immobile units (construction turrets, factories) never retreat
	EXPECT(!ShouldRetreatOnDamage(false, 0.2f, 0.8f, false));
	EXPECT(!ShouldRetreatOnDamage(false, 0.2f, 0.8f, true));
}

void ACommanderRetreatsAtFloorEvenWhenBarbConfigIsLower()
{
	using reason8::COMMANDER_RETREAT_HEALTH;
	using reason8::EffectiveRetreatThreshold;
	using reason8::ShouldRetreatOnDamage;
	// BARb's hard behaviour.json sets armcom/corcom retreat to 0.6; commanders
	// still enforce COMMANDER_RETREAT_HEALTH (0.8), while non-commanders respect 0.6
	EXPECT(EffectiveRetreatThreshold(true, 0.6f) == COMMANDER_RETREAT_HEALTH);
	EXPECT(EffectiveRetreatThreshold(true, 0.9f) == 0.9f);
	EXPECT(EffectiveRetreatThreshold(true, 0.f) == COMMANDER_RETREAT_HEALTH);
	EXPECT(EffectiveRetreatThreshold(true, -1.f) == COMMANDER_RETREAT_HEALTH);
	EXPECT(EffectiveRetreatThreshold(false, 0.6f) == 0.6f);
	EXPECT(EffectiveRetreatThreshold(false, -1.f) == reason8::DEFAULT_RETREAT_HEALTH);
	EXPECT(EffectiveRetreatThreshold(false, 0.f) == 0.f);
	// commander with 0.6 config retreats at 0.79 and 0.80, stays above 0.80
	EXPECT(ShouldRetreatOnDamage(true, 0.79f, 0.6f, false, true));
	EXPECT(ShouldRetreatOnDamage(true, 0.80f, 0.6f, false, true));
	EXPECT(!ShouldRetreatOnDamage(true, 0.81f, 0.6f, false, true));
	// non-commander with 0.6 config stays at 0.79 and retreats at 0.60
	EXPECT(!ShouldRetreatOnDamage(true, 0.79f, 0.6f, false, false));
	EXPECT(ShouldRetreatOnDamage(true, 0.60f, 0.6f, false, false));
	// immobile units never retreat regardless of commander flag
	EXPECT(!ShouldRetreatOnDamage(false, 0.5f, 0.6f, false, true));
}

void ProactiveRetreatMatchesBarbRecoveryGuards()
{
	using reason8::ShouldProactivelyRetreat;
	// commander below 0.80 floor retreats even outside enemy influence when away from haven
	EXPECT(ShouldProactivelyRetreat(true, 0.79f, 0.6f, false, true, false, false));
	// exact 0.80 boundary does not retreat proactively (matches CRetreatTask's >= recovery check)
	EXPECT(!ShouldProactivelyRetreat(true, 0.80f, 0.6f, false, true, false, false));
	EXPECT(!ShouldProactivelyRetreat(true, 0.80f, 0.6f, false, true, true, false));
	// disarmed commander at >= 0.80 HP only retreats under enemy influence (otherwise CRetreatTask recovers)
	EXPECT(!ShouldProactivelyRetreat(true, 0.90f, 0.6f, true, true, false, false));
	EXPECT(ShouldProactivelyRetreat(true, 0.90f, 0.6f, true, true, true, false));
	// early-game builder/commander at haven with <= 2 workers never ping-pongs (CRetreatTask::OnUnitIdle recovers)
	EXPECT(!ShouldProactivelyRetreat(true, 0.65f, 0.6f, false, true, false, true));
	EXPECT(!ShouldProactivelyRetreat(true, 0.65f, 0.6f, false, true, true, true));
	EXPECT(!ShouldProactivelyRetreat(true, 0.65f, 0.6f, true, true, true, true));
	// non-commander mobile builder outside enemy influence does not ping-pong with CRetreatTask,
	// even if disarmed, but retreats when inside enemy influence
	EXPECT(!ShouldProactivelyRetreat(true, 0.50f, 0.85f, false, false, false, false));
	EXPECT(!ShouldProactivelyRetreat(true, 1.0f, 0.85f, true, false, false, false));
	EXPECT(ShouldProactivelyRetreat(true, 0.50f, 0.85f, false, false, true, false));
	EXPECT(ShouldProactivelyRetreat(true, 1.0f, 0.85f, true, false, true, false));
	// immobile construction turret never retreats
	EXPECT(!ShouldProactivelyRetreat(false, 0.4f, 0.85f, false, false, true, false));
}

void ABuilderWorkingOnALargeTargetIsNotStuck()
{
	using reason8::AnyOrderInWorkReach;
	using reason8::WithinWorkReach;
	using reason8::WorkReach;
	constexpr float buildDistance = 112.f;
	constexpr float margin = 64.f;
	// large structure (e.g. T2 lab or T3 gantry with radius 115) at origin:
	// standing at 220 is within buildDistance + targetRadius + margin (291), not stuck
	const float largeRadius = 115.f;
	EXPECT(WorkReach(buildDistance, largeRadius, margin) == 291.f);
	EXPECT(WithinWorkReach(220.f, 0.f, 0.f, 0.f, buildDistance, largeRadius, margin));
	EXPECT(!WithinWorkReach(500.f, 0.f, 0.f, 0.f, buildDistance, largeRadius, margin));
	// small structure (radius 24) at origin: 220 exceeds 112 + 24 + 64 = 200
	const float smallRadius = 24.f;
	EXPECT(!WithinWorkReach(220.f, 0.f, 0.f, 0.f, buildDistance, smallRadius, margin));
	EXPECT(WithinWorkReach(190.f, 0.f, 0.f, 0.f, buildDistance, smallRadius, margin));
	// stuck check stays false while standing at 220 working on the large structure,
	// and trips after STUCK_FRAMES when stranded at 500
	OwnOrder largeOrder;
	largeOrder.x = 0.f;
	largeOrder.z = 0.f;
	largeOrder.targetRadius = largeRadius;
	largeOrder.lastX = 220.f;
	largeOrder.lastZ = 0.f;
	largeOrder.progressFrame = 100;
	const bool workingAtEdge = WithinWorkReach(
		220.f, 0.f, largeOrder.x, largeOrder.z, buildDistance, largeOrder.targetRadius, margin);
	EXPECT(workingAtEdge);
	EXPECT(!reason8::Stuck(largeOrder, 100 + reason8::STUCK_FRAMES, 220.f, 0.f, workingAtEdge));
	largeOrder.lastX = 500.f;
	largeOrder.progressFrame = 100;
	const bool workingFarAway = WithinWorkReach(
		500.f, 0.f, largeOrder.x, largeOrder.z, buildDistance, largeOrder.targetRadius, margin);
	EXPECT(!workingFarAway);
	EXPECT(reason8::Stuck(largeOrder, 100 + reason8::STUCK_FRAMES, 500.f, 0.f, workingFarAway));
	// negative or zero radii and margins are clamped safely to zero
	EXPECT(WorkReach(buildDistance, 0.f, margin) == buildDistance + margin);
	EXPECT(WorkReach(buildDistance, -50.f, margin) == buildDistance + margin);
	EXPECT(WorkReach(-10.f, -50.f, -5.f) == 0.f);
	EXPECT(WithinWorkReach(176.f, 0.f, 0.f, 0.f, buildDistance, -50.f, margin));
	EXPECT(!WithinWorkReach(177.f, 0.f, 0.f, 0.f, buildDistance, -50.f, margin));
	// batch orders with mixed target radii: working on any order in the batch counts
	OwnOrder smallOrder;
	smallOrder.x = 0.f;
	smallOrder.z = 0.f;
	smallOrder.targetRadius = smallRadius;
	OwnOrder largeQueued;
	largeQueued.x = 0.f;
	largeQueued.z = 500.f;
	largeQueued.targetRadius = largeRadius;
	EXPECT(AnyOrderInWorkReach(smallOrder, {largeQueued}, 0.f, 260.f, buildDistance, margin));
	EXPECT(!AnyOrderInWorkReach(smallOrder, {largeQueued}, 0.f, 205.f, buildDistance, margin));
	EXPECT(AnyOrderInWorkReach(smallOrder, {largeQueued}, 0.f, 195.f, buildDistance, margin));
	EXPECT(!AnyOrderInWorkReach(smallOrder, {largeQueued}, 1000.f, 1000.f, buildDistance, margin));
}

void ReclaimUnitAndStayIdleOrdersAreTrackedCleanly()
{
	EXPECT(std::string(reason8::CommandName(reason8::Command::RECLAIM_UNIT)) == "reclaim unit");
	EXPECT(reason8::EngineCommandId(reason8::Command::RECLAIM_UNIT, 0) == 90);
	EXPECT(reason8::EngineCommandId(reason8::Command::RECLAIM, 0) == 90);
	EXPECT(reason8::STAY_IDLE_WAIT_FRAMES == 900);

	OwnOrder reclaimUnit;
	reclaimUnit.command = reason8::Command::RECLAIM_UNIT;
	reclaimUnit.x = 200.f;
	reclaimUnit.z = 200.f;
	reclaimUnit.targetRadius = 48.f;
	EXPECT(reason8::EndsBatch(reclaimUnit) && !reason8::BatchTakes(reclaimUnit));
	EXPECT(reason8::WithinWorkReach(350.f, 200.f, reclaimUnit.x, reclaimUnit.z, 128.f, reclaimUnit.targetRadius, 32.f));
	EXPECT(!reason8::WithinWorkReach(450.f, 200.f, reclaimUnit.x, reclaimUnit.z, 128.f, reclaimUnit.targetRadius, 32.f));

	OwnOrder stayIdle;
	stayIdle.command = reason8::Command::WAIT;
	stayIdle.answer = reason8::STAY_IDLE_ANSWER;
	stayIdle.givenFrame = 1000;
	stayIdle.untilFrame = stayIdle.givenFrame + reason8::STAY_IDLE_WAIT_FRAMES;
	EXPECT(reason8::EndsBatch(stayIdle) && !reason8::BatchTakes(stayIdle));
	EXPECT(reason8::EngineCommandId(stayIdle.command, 0) == 0);
}

}  // namespace

int main()
{
	OnlyTargetedResurrectionAddsTheUnitLimit();
	TheNearestCandidateIsChosen();
	AUsualSpotComesBeforeANearerOne();
	AnExtractorIsOrderedExactlyOnTheOwnLesserOne();
	ABuilderThatNeitherMovesNorWorksIsStuck();
	AnIdleUnitEndsNoOrderWhoseCommandHasNotArrived();
	ACommandFromBeforeIsNotTheOrders();
	MoreOfATypeOnRepeatArrives();
	AFinishedCommandWasWithTheUnit();
	ACommandOfTheBatchIsTheOrdersToo();
	ConstructionNeedsEverySiteToFinish();
	DeferredConstructionAndRedirects();
	ALongDragTracksTheEntireRemainingQueue();
	ASpotOrFeatureGoesToOneOrder();
	PlannedSitesDoNotOverlap();
	ARefusedPlaceIsLeftOutForAWhile();
	AGuardIsTheLastOrderOfItsBatch();
	TheFirstStructureOfABatchSetsThePriority();
	OnlyQueuedOrdersThatWereSentEnterTheHistory();
	APlannedSiteIsMarkedOnceAndFreedWithItsOrder();
	StartingConstructionHandsOffOnlyThatFootprint();
	PlacingAgainByTheNearestEndsWithIt();
	ABatchUsesUpAsManyAsItStarted();
	AFactoryOrderMakesAsManyAsAPlayersOrder();
	TheNearestSectorWhereItCanStandIsFound();
	SiteSearchIsBudgetedInPlacesExamined();
	RankedCellsGetFullResolutionEvenAfterAWideMiss();
	OnlyInBoundsProbesSpendTheBudget();
	SectorSearchChecksTheShoreBeforeWidening();
	SiteSearchStopsAtTheRequestedRadiusAndBreaksTiesByRowThenColumn();
	SiteSearchRespectsEarlierSearchesAndMobility();
	LargeFootprintsReachOpenGroundWithTheSameProbeLimit();
	FailedSearchesLeaveRoomForEveryRedraw();
	ReportsIncludeTheLastDecisionFrameOnce();
	TimesAreKeptInFixedMemory();
	ADamagedTableMakesNoHugeOrder();
	UnitsAreQueuedAsAPlayerClicksThem();
	AFewClicksEmptyAFactorysQueue();
	ARunningFactoryIsLookedAtWhenThePolicyLearnedTo();
	AVisitStartsTheLooksAgain();
	FactoriesDueTogetherComeByTheirIds();
	AVisitCountsFromTheFrameItsCommandsReachTheFactory();
	AFactoryIsHelpedOnlyWhenItIsTheBottleneck();
	AnIdleRezbotWaitsLongerEachTime();
	ABuilderGivenAwayIsGoneButNotDestroyed();
	ADamagedMobileBuilderRetreatsBelowThreshold();
	ACommanderRetreatsAtFloorEvenWhenBarbConfigIsLower();
	ProactiveRetreatMatchesBarbRecoveryGuards();
	ABuilderWorkingOnALargeTargetIsNotStuck();
	ReclaimUnitAndStayIdleOrdersAreTrackedCleanly();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_own_orders: all passed\n");
	return EXIT_SUCCESS;
}
