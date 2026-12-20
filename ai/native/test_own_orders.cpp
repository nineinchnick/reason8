/* Tests of PlacesAndTargets.h, OwnOrders.h, FactoryCounts.h, FactoryHelp.h and StructureMiddles.h without the engine. ai/native/build.sh
 * compiles and runs it before it builds the library:
 *
 *   g++ -std=c++20 -I ai/native ai/native/test_own_orders.cpp -o test_own_orders && ./test_own_orders
 *
 * GPL-2.0-or-later. */

#include "Budget.h"
#include "FactoryCounts.h"
#include "FactoryHelp.h"
#include "IdleStretches.h"
#include "OwnOrders.h"
#include "PlacesAndTargets.h"
#include "SiteSearch.h"
#include "StructureMiddles.h"
#include "Timing.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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
	EXPECT(!order.arrived && !order.olderCommand);
	// its own
	reason8::FollowCommands(order, {}, 130, false, {guard});
	EXPECT(order.arrived);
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

void AStructureStandsOnItsBaseInEveryFacing()
{
	std::istringstream table("# a comment\ncorlab 3.239 -2.001\n");
	reason8::StructureMiddles middles;
	EXPECT(middles.Load(table) == 1);
	const reason8::BodyOffset lab = middles.Of("corlab");
	// the game's own middles and bases of four labs, one in each facing
	const struct {
		int facing;
		reason8::MapPlace middle, base;
	} labs[] = {
		{0, {1676.76f, 3118.f}, {1680.f, 3120.f}},
		{1, {1838.f, 3123.24f}, {1840.f, 3120.f}},
		{2, {2003.2369f, 3122.0049f}, {2000.f, 3120.f}},
		{3, {2162.f, 3116.76f}, {2160.f, 3120.f}},
	};
	for (const auto& placed : labs) {
		const reason8::MapPlace base = reason8::BaseOf(placed.middle, lab, placed.facing);
		EXPECT(std::abs(base.x - placed.base.x) < 0.01f);
		EXPECT(std::abs(base.z - placed.base.z) < 0.01f);
	}
	// a type the table does not list stands on its middle
	const reason8::MapPlace turret = reason8::BaseOf({100.f, 200.f}, middles.Of("corllt"), 1);
	EXPECT(turret.x == 100.f && turret.z == 200.f);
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
	EXPECT(reason8::SearchRings(1600.f, 400.f) == std::vector<float>({400.f, 800.f, 1600.f}));
	EXPECT(reason8::SearchRings(1200.f, 400.f) == std::vector<float>({400.f, 800.f, 1200.f}));
	EXPECT(reason8::SearchRings(16.f, 400.f) == std::vector<float>({16.f}));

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

void ASiteSearchRunsInBudgetedRings()
{
	using reason8::SearchEnd;
	std::vector<float> rings;
	const auto finds = [&](float atRing) {
		return [&rings, atRing](float ring) {
			rings.push_back(ring);
			return ring >= atRing;
		};
	};
	// a search that uses up the budget exactly is allowed, and remembered when it finds nothing
	{
		constexpr int landMobility = 1;
		constexpr int amphibiousMobility = 2;
		reason8::SiteSearchBudget budget(52500, 52500);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, landMobility, 0.f, 0.f, 1600.f, 400.f, 400.f, true, 10,
			finds(1e9f)) == SearchEnd::NONE);
		EXPECT(rings == std::vector<float>({400.f, 800.f, 1600.f}));
		EXPECT(unplaceable.SearchedWithout(1, landMobility, 0.f, 0.f, 11) == 1600.f);
		// from about the same place soon after for the same mobility class: no ring runs
		rings.clear();
		budget.NewDecision(11);
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, landMobility, 10.f, 0.f, 1600.f, 400.f, 400.f, true, 11,
			finds(1e9f)) == SearchEnd::REMEMBERED);
		EXPECT(rings.empty());
		// another mobility class at the exact same place is not blocked by the land failure
		rings.clear();
		budget.NewDecision(12);
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, amphibiousMobility, 0.f, 0.f, 1600.f, 400.f, 400.f, true,
			12, finds(400.f)) == SearchEnd::FOUND);
		EXPECT(rings == std::vector<float>({400.f}));
	}
	// a refused search is not remembered
	{
		reason8::SiteSearchBudget budget(10000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 400.f, 400.f, true, 10, finds(1e9f))
			== SearchEnd::REFUSED);
		EXPECT(rings == std::vector<float>({400.f}));  // the 800 ring did not fit
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 11) == 0.f);
	}
	// rings within the remembered distance are skipped; a site found is not remembered
	{
		reason8::SiteSearchBudget budget(60000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		unplaceable.Remember(1, 1, 0.f, 0.f, 10, 800.f);
		budget.NewDecision(10);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 400.f, 400.f, true, 10, finds(1600.f))
			== SearchEnd::FOUND);
		EXPECT(rings == std::vector<float>({1600.f}));
	}
	// a search of one order's own (not shared) is not remembered
	{
		reason8::SiteSearchBudget budget(60000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 400.f, 400.f, 400.f, false, 10, finds(1e9f))
			== SearchEnd::NONE);
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 11) == 0.f);
	}
}

void AWidenedPolicySiteSearchSkipsTheInnerRing()
{
	using reason8::SearchEnd;
	std::vector<float> rings;
	const auto finds = [&](float atRing) {
		return [&rings, atRing](float ring) {
			rings.push_back(ring);
			return ring >= atRing;
		};
	};
	// 64 policy cells + 400 ring + widened {800, 1600} rings stay within the 60,000 decision budget,
	// remember 1600 on failure, and subsequent 400 + 1600 searches hit REMEMBERED with zero cost
	{
		reason8::SiteSearchBudget budget(60000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		for (int cell = 0; cell < 64; ++cell) {
			EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 16.f, 400.f, 400.f, false, 10, finds(1e9f))
				== SearchEnd::NONE);
		}
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 400.f, 400.f, 400.f, true, 10, finds(1e9f))
			== SearchEnd::NONE);
		EXPECT(rings == std::vector<float>({400.f}));
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 10) == 400.f);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 800.f, 400.f, true, 10, finds(1e9f))
			== SearchEnd::NONE);
		EXPECT(rings == std::vector<float>({800.f, 1600.f}));
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 10) == 1600.f);
		const std::int64_t charged = budget.Charged();
		EXPECT(charged == 64 * 4 + 2500 + 10000 + 40000);
		EXPECT(charged <= 60000 && budget.Refused() == 0);
		// next decision at the same place: both 400 and widened 1600 hit REMEMBERED with zero calls or budget
		budget.NewDecision(11);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 400.f, 400.f, 400.f, true, 11, finds(1e9f))
			== SearchEnd::REMEMBERED);
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 800.f, 400.f, true, 11, finds(1e9f))
			== SearchEnd::REMEMBERED);
		EXPECT(rings.empty());
		EXPECT(budget.Charged() == charged);
	}
	// unshared widening (refused places or batch sites) still skips the 400 ring via firstRing = 800
	{
		reason8::SiteSearchBudget budget(60000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 400.f, 400.f, 400.f, false, 10, finds(1e9f))
			== SearchEnd::NONE);
		EXPECT(rings == std::vector<float>({400.f}));
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 10) == 0.f);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 800.f, 400.f, false, 10, finds(1600.f))
			== SearchEnd::FOUND);
		EXPECT(rings == std::vector<float>({800.f, 1600.f}));
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 10) == 0.f);
	}
	// shared widening finding a site at 800 stops without running 1600 and keeps the 400 entry
	{
		reason8::SiteSearchBudget budget(60000, 80000);
		reason8::Unplaceable unplaceable(512.f, 300, 64.f);
		budget.NewDecision(10);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 400.f, 400.f, 400.f, true, 10, finds(1e9f))
			== SearchEnd::NONE);
		rings.clear();
		EXPECT(reason8::RunSiteSearch(budget, unplaceable, 1, 1, 0.f, 0.f, 1600.f, 800.f, 400.f, true, 10, finds(800.f))
			== SearchEnd::FOUND);
		EXPECT(rings == std::vector<float>({800.f}));
		EXPECT(unplaceable.SearchedWithout(1, 1, 0.f, 0.f, 10) == 400.f);
		EXPECT(budget.Charged() == 2500 + 10000);
	}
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

	OwnOrder reclaimUnit;
	reclaimUnit.command = reason8::Command::RECLAIM_UNIT;
	reclaimUnit.x = 200.f;
	reclaimUnit.z = 200.f;
	reclaimUnit.targetRadius = 48.f;
	// a player queues orders after reclaiming a structure, and the samples hold them
	EXPECT(!reason8::EndsBatch(reclaimUnit) && reason8::BatchTakes(reclaimUnit));
	EXPECT(reason8::WithinWorkReach(350.f, 200.f, reclaimUnit.x, reclaimUnit.z, 128.f, reclaimUnit.targetRadius, 32.f));
	EXPECT(!reason8::WithinWorkReach(450.f, 200.f, reclaimUnit.x, reclaimUnit.z, 128.f, reclaimUnit.targetRadius, 32.f));

	OwnOrder stayIdle;
	stayIdle.command = reason8::Command::WAIT;
	stayIdle.answer = reason8::STAY_IDLE_ANSWER;
	stayIdle.givenFrame = 1000;
	stayIdle.untilFrame = stayIdle.givenFrame + 300;
	EXPECT(reason8::EndsBatch(stayIdle) && !reason8::BatchTakes(stayIdle));
	EXPECT(reason8::EngineCommandId(stayIdle.command, 0) == 0);
	EXPECT(reason8::IsWaitForLook(stayIdle));
	OwnOrder nothing = stayIdle;
	nothing.answer = "";  // the model chose nothing: a wait, not a builder left idle
	EXPECT(!reason8::IsWaitForLook(nothing));
	// the library's own waits for a look end in the frame it is due too
	for (const char* answer : {reason8::FIRST_LOOK_ANSWER, reason8::ORDER_LATER_ANSWER}) {
		OwnOrder wait = stayIdle;
		wait.answer = answer;
		EXPECT(reason8::IsWaitForLook(wait) && reason8::EndsBatch(wait));
	}
}

void AreaJobsTakeTheRadiusTheirHeadDraws()
{
	using reason8::Command;
	EXPECT(reason8::AreaCommand("reclaim") == Command::RECLAIM);
	EXPECT(reason8::AreaCommand("repair") == Command::REPAIR);
	EXPECT(reason8::AreaCommand("resurrect") == Command::RESURRECT);
	EXPECT(!reason8::AreaCommand("assist") && !reason8::AreaCommand("reclaim_unit") && !reason8::AreaCommand("armmex"));
	const std::vector<float> radii = {50.f, 125.f, 175.f};
	// one bin with nearly all of the probability: drawn whatever the number
	const std::vector<float> sure = {-30.f, 10.f, -30.f};
	EXPECT(reason8::DrawRadius(sure, radii, 0.001f) == 125.f);
	EXPECT(reason8::DrawRadius(sure, radii, 0.999f) == 125.f);
	// equal logits: each bin a third of the numbers, in the order of the bins
	const std::vector<float> even = {0.f, 0.f, 0.f};
	EXPECT(reason8::DrawRadius(even, radii, 0.1f) == 50.f);
	EXPECT(reason8::DrawRadius(even, radii, 0.5f) == 125.f);
	EXPECT(reason8::DrawRadius(even, radii, 0.9f) == 175.f);
	EXPECT(reason8::DrawRadius(even, {50.f, 125.f}, 0.5f) == 0.f);  // a head that is not the file's
	EXPECT(reason8::DrawRadius({}, {}, 0.5f) == 0.f);
	// the engine's area repair helps build what is under construction, as it repairs what is damaged
	using reason8::AreaRepairTakes;
	using reason8::MoveState;
	const MoveState maneuver = MoveState::MANEUVER;
	EXPECT(AreaRepairTakes(true, true, maneuver, {.damaged = true, .team = true}));
	EXPECT(!AreaRepairTakes(true, true, maneuver, {.damaged = false, .team = true}));
	EXPECT(!AreaRepairTakes(false, true, maneuver, {.damaged = true, .team = true}));
	EXPECT(AreaRepairTakes(true, true, maneuver, {.damaged = true}));  // an ally's damaged unit
	EXPECT(AreaRepairTakes(false, true, maneuver, {.damaged = true, .beingBuilt = true, .team = true}));
	EXPECT(!AreaRepairTakes(true, false, maneuver, {.damaged = true, .beingBuilt = true, .team = true}));
	// an ally's construction only when roaming; a factory's new unit not when holding position
	EXPECT(!AreaRepairTakes(true, true, maneuver, {.damaged = true, .beingBuilt = true}));
	EXPECT(AreaRepairTakes(true, true, MoveState::ROAM, {.damaged = true, .beingBuilt = true}));
	const reason8::AreaRepairTarget newTank{.damaged = true, .beingBuilt = true, .team = true, .hasMoveDef = true};
	EXPECT(!AreaRepairTakes(true, true, MoveState::HOLD_POSITION, newTank));
	EXPECT(AreaRepairTakes(true, true, maneuver, newTank));
	EXPECT(AreaRepairTakes(true, true, MoveState::HOLD_POSITION,
		{.damaged = true, .beingBuilt = true, .team = true, .hasMoveDef = false}));
	OwnOrder area;
	area.command = Command::RECLAIM;
	area.areaRadius = 400.f;
	// orders may follow an area, as players queue them after one
	EXPECT(!reason8::EndsBatch(area) && reason8::BatchTakes(area));
	EXPECT(reason8::EngineCommandId(Command::REPAIR, 0) == 40);
}

/* A builder's idle stretches as the samples have them, through an idle event,
 * the commands its queue gets and the next decision's look at it. */
void IdleStretchesFollowTheWholeQueue()
{
	reason8::IdleStretches stretches;
	const int builder = 5;
	stretches.QueueSeen(builder, 10, 2, true);  // finished with the factory's orders: busy
	EXPECT(!stretches.Since(builder));
	stretches.QueueSeen(builder, 99, 0, true);  // its queue emptied a frame before its idle event
	stretches.Began(builder, 100);
	EXPECT(stretches.Since(builder) == 99);
	stretches.Began(builder, 160);  // a second idle event goes on the same stretch
	EXPECT(stretches.Since(builder) == 99);
	stretches.QueueSeen(builder, 200, 0, true);  // an order rejected before it reached the queue
	EXPECT(stretches.Since(builder) == 99);
	stretches.QueueSeen(builder, 250, 3, true);  // a command in its queue, whoever gave it
	EXPECT(!stretches.Since(builder));
	stretches.QueueSeen(builder, 300, 1, true);  // one done: still busy
	EXPECT(!stretches.Since(builder));
	stretches.QueueSeen(builder, 400, 0, true);  // the whole queue emptied without an idle event
	EXPECT(stretches.Since(builder) == 400);
	// the decision at 461 reads the state frame 460: idle for (460 - 400) / 30 = 2 s
	EXPECT((461 - 1 - *stretches.Since(builder)) / 30.0 == 2.0);
	// an idle event and a fill in one frame: the samples put the queue's line
	// after the idle line, so it ends the frame busy, whichever came first
	const int fresh = 6;
	stretches.QueueSeen(fresh, 490, 0, true);
	stretches.Began(fresh, 501);
	stretches.QueueSeen(fresh, 501, 1, true);
	EXPECT(!stretches.Since(fresh));
	stretches.QueueSeen(fresh, 502, 0, true);  // emptied the next frame: idle from then
	EXPECT(stretches.Since(fresh) == 502);
	const int other = 9;
	stretches.QueueSeen(other, 590, 0, true);
	stretches.QueueSeen(other, 601, 1, true);
	stretches.Began(other, 601);
	EXPECT(!stretches.Since(other));
	stretches.QueueSeen(other, 602, 0, true);
	EXPECT(stretches.Since(other) == 602);
	// a queue that already held commands in the frame of the idle event is no line of that frame
	const int holding = 10;
	stretches.QueueSeen(holding, 690, 2, true);
	stretches.Began(holding, 701);
	stretches.QueueSeen(holding, 701, 2, true);
	EXPECT(stretches.Since(holding) == 701);
	// a factory's queue never begins a stretch on its own
	const int factory = 8;
	stretches.QueueSeen(factory, 600, 2, false);
	stretches.QueueSeen(factory, 601, 0, false);
	EXPECT(!stretches.Since(factory));
	stretches.Gone(builder);
	stretches.Gone(other);
	stretches.Gone(holding);
	EXPECT(!stretches.Since(builder) && stretches.Units() == std::vector<int>{fresh});
}

// the engine's ids of the commands in a unit's queue (CMD_MOVE and so on)
constexpr int MOVE_ID = 10;
constexpr int REPAIR_ID = 40;
constexpr int RECLAIM_ID = 90;
constexpr int RESURRECT_ID = 125;

/* A new unit goes idle while the factory's orders still stand in its queue,
 * which empties a frame later, as the export writes them; then the factory's
 * blocked exit queues a move of the engine's own with no event the export
 * reads the queue on: the unit stays idle from its idle event, as the samples
 * have it, until the player gives it a command. */
void AUnitIdleBeforeItsQueueEmptiesIsIdleFromItsIdleEvent()
{
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int ship = 7;
	stretches.LeftFactory(ship, 10245);
	queues.Arrived(ship, 10245);
	stretches.QueueSeen(ship, 10246, queues.Seen(ship, {.frame = 10246, .count = 2}), true);  // the factory's orders
	stretches.QueueSeen(ship, 10250, queues.Seen(ship, {.frame = 10250, .count = 2}), true);
	EXPECT(!stretches.Since(ship));
	stretches.Began(ship, 10250);  // its idle event, five frames after it was finished
	queues.Looked(ship);
	stretches.QueueSeen(ship, 10251, queues.Seen(ship, {.frame = 10251}), true);
	queues.Read();
	EXPECT(stretches.Since(ship) == 10250);
	const short options[] = {reason8::INTERNAL_ORDER_OPTION};
	const int engines = reason8::EngineCommands(1, [&](int index) { return options[index]; });
	EXPECT(engines == 1);
	const reason8::QueueLook moved{.frame = 10260, .count = 1, .engines = engines};
	stretches.QueueSeen(ship, 10260, queues.Seen(ship, moved), true);  // the move out of the way
	EXPECT(stretches.Since(ship) == 10250);
	EXPECT(queues.Of(ship, moved) == 0);
	// the decision at 10272 reads the state frame 10271: idle for 0.7 s
	EXPECT((10272 - 1 - *stretches.Since(ship)) / 30.0 == 0.7);
	const reason8::SentCommand repair[] = {{10290, REPAIR_ID}};
	const reason8::QueueLook commanded{
		.frame = 10292, .count = 2, .engines = engines, .front = MOVE_ID, .back = REPAIR_ID, .sent = repair};
	stretches.QueueSeen(ship, 10292, queues.Seen(ship, commanded), true);  // and the player's command
	EXPECT(!stretches.Since(ship));
}

/* A move no player gave fills an idle builder's empty queue: the engine's own,
 * or one of synced Lua such as BAR's "Builder buggeroff", which the export
 * writes when it reads the queue on an event, a command done among them. The
 * samples leave out the fill and the lines after it: the builder stays idle
 * until the player gives it a command or the queue empties. */
void AMoveNoPlayerGaveLeavesTheBuilderIdle()
{
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int rezbot = 31542;
	stretches.QueueSeen(rezbot, 13000, queues.Seen(rezbot, {.frame = 13000}), true);
	stretches.Began(rezbot, 13000);
	queues.Looked(rezbot);  // a move given from Lua, which the export reads
	stretches.QueueSeen(rezbot, 13815, queues.Seen(rezbot, {.frame = 13815, .count = 1}), true);
	queues.Read();
	EXPECT(stretches.Since(rezbot) == 13000);
	queues.Looked(rezbot);  // the move done and a second one queued: still none of the player's
	stretches.QueueSeen(rezbot, 13830, queues.Seen(rezbot, {.frame = 13830, .count = 1}), true);
	queues.Read();
	EXPECT(stretches.Since(rezbot) == 13000);
	// a command the player sent long before does not cause it either
	const reason8::SentCommand longBefore[] = {{13831 - reason8::SENT_COMMAND_FRAMES - 1, MOVE_ID}};
	const reason8::QueueLook old{.frame = 13831, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .sent = longBefore};
	EXPECT(queues.Of(rezbot, old) == 0);
	// the player's command, while the move stands: the queue counts from then
	const reason8::SentCommand resurrect[] = {{13898, RESURRECT_ID}};
	const reason8::QueueLook commanded{.frame = 13900, .count = 2, .front = MOVE_ID, .back = RESURRECT_ID, .sent = resurrect};
	stretches.QueueSeen(rezbot, 13900, queues.Seen(rezbot, commanded), true);
	EXPECT(!stretches.Since(rezbot));
	// and on, while it holds commands, though no new one comes
	EXPECT(queues.Seen(rezbot, {.frame = 14000, .count = 1, .front = RESURRECT_ID, .back = RESURRECT_ID, .sent = resurrect})
		== 1);
	// emptied, it begins a stretch, and the next fill is judged afresh
	queues.Looked(rezbot);  // its last command done
	stretches.QueueSeen(rezbot, 14100, queues.Seen(rezbot, {.frame = 14100, .sent = resurrect}), true);
	queues.Read();
	EXPECT(stretches.Since(rezbot) == 14100);
	queues.Looked(rezbot);
	stretches.QueueSeen(
		rezbot, 14200, queues.Seen(rezbot, {.frame = 14200, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .sent = resurrect}),
		true);
	queues.Read();
	EXPECT(stretches.Since(rezbot) == 14100);
	// a factory's queue counts whoever filled it, as the samples' factories do
	EXPECT(queues.Of(rezbot, {.frame = 14201, .count = 1, .everyFill = true}) == 1);
	// a unit given to the team comes with its orders
	queues.Gone(rezbot);
	queues.Arrived(rezbot, 14300);
	EXPECT(queues.Of(rezbot, {.frame = 14301, .count = 1, .engines = 1}) == 1);
	// in the frame of its arrival or the next, and no later: a move from Lua
	// first seen two frames after an empty arrival is none of the player's
	EXPECT(queues.Of(rezbot, {.frame = 14300 + reason8::ARRIVAL_FRAMES + 1, .count = 1, .engines = 1}) == 0);
}

/* The engine carries out the library's command frames after it was sent, as
 * the commander's wind turbine at 1806 reached its queue at 1810: the fill
 * counts, and only that one. A move from Lua soon after the queue empties
 * leaves the builder idle, and the next command counts only once it is in
 * the queue. */
void ACommandFillsOneQueueWhateverItsLag()
{
	constexpr int WIND = -249;  // a build's command id is minus the unit type's
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int commander = 18284;
	stretches.QueueSeen(commander, 1726, queues.Seen(commander, {.frame = 1726}), true);
	stretches.Began(commander, 1726);
	const reason8::SentCommand wind[] = {{1806, WIND}};
	for (int frame = 1807; frame < 1810; ++frame) {
		stretches.QueueSeen(commander, frame, queues.Seen(commander, {.frame = frame, .sent = wind}), true);
	}
	EXPECT(stretches.Since(commander) == 1726);
	const reason8::QueueLook building{.frame = 1810, .count = 1, .front = WIND, .back = WIND, .frontTag = 1, .backTag = 1, .sent = wind};
	stretches.QueueSeen(commander, 1810, queues.Seen(commander, building), true);
	EXPECT(!stretches.Since(commander));
	queues.Looked(commander);  // built at once
	stretches.QueueSeen(commander, 1820, queues.Seen(commander, {.frame = 1820, .sent = wind}), true);
	queues.Read();
	EXPECT(stretches.Since(commander) == 1820);
	queues.Looked(commander);
	const reason8::QueueLook moved{.frame = 1825, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 2, .backTag = 2, .sent = wind};
	stretches.QueueSeen(commander, 1825, queues.Seen(commander, moved), true);
	queues.Read();
	EXPECT(stretches.Since(commander) == 1820);
	// the player's next command, until it reaches the queue, leaves the move as it was
	const reason8::SentCommand windAgain[] = {{1806, WIND}, {1828, WIND}};
	const reason8::QueueLook before{.frame = 1830, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 2, .backTag = 2, .sent = windAgain};
	stretches.QueueSeen(commander, 1830, queues.Seen(commander, before), true);
	EXPECT(stretches.Since(commander) == 1820);
	// and then the queue holds it in place of the move
	const reason8::QueueLook built{.frame = 1840, .count = 1, .front = WIND, .back = WIND, .frontTag = 3, .backTag = 3, .sent = windAgain};
	stretches.QueueSeen(commander, 1840, queues.Seen(commander, built), true);
	EXPECT(!stretches.Since(commander));
	// a command reaches the queue at most SENT_COMMAND_FRAMES after it was sent
	queues.Gone(commander);
	const int late = 1840 + reason8::SENT_COMMAND_FRAMES + 1;
	const reason8::SentCommand move[] = {{1840, MOVE_ID}};
	EXPECT(queues.Of(commander, {.frame = late, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .sent = move}) == 0);
	// the rezbot's area reclaim reached its queue 30 frames after it was sent,
	// after a move of the engine's that it is not
	const int rezbot = 16675;
	stretches.Began(rezbot, 3121);
	stretches.QueueSeen(rezbot, 3121, queues.Seen(rezbot, {.frame = 3121}), true);
	const reason8::SentCommand reclaim[] = {{3119, RECLAIM_ID}};
	const reason8::QueueLook exit{.frame = 3130, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .sent = reclaim};
	stretches.QueueSeen(rezbot, 3130, queues.Seen(rezbot, exit), true);
	EXPECT(stretches.Since(rezbot) == 3121);
	const reason8::QueueLook reclaiming{.frame = 3149, .count = 2, .front = RECLAIM_ID, .back = RECLAIM_ID, .sent = reclaim};
	stretches.QueueSeen(rezbot, 3149, queues.Seen(rezbot, reclaiming), true);
	EXPECT(!stretches.Since(rezbot));
}

/* The engine took two commands of a batch and dropped the last: the earlier
 * one, in the queue, counts. A command added to a queue that already counts
 * is used up there, so a move from Lua after the queue empties is not taken
 * for it. */
void EachCommandTheQueueHoldsCountsOnce()
{
	constexpr int WIND = -249;
	constexpr int SOLAR = -250;
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int builder = 40;
	stretches.QueueSeen(builder, 100, queues.Seen(builder, {.frame = 100}), true);
	stretches.Began(builder, 100);
	const reason8::SentCommand batch[] = {{120, WIND}, {120, SOLAR}};  // the solar never reached the queue
	const reason8::QueueLook wind{.frame = 125, .count = 1, .front = WIND, .back = WIND, .frontTag = 1, .backTag = 1, .sent = batch};
	stretches.QueueSeen(builder, 125, queues.Seen(builder, wind), true);
	EXPECT(!stretches.Since(builder));
	// a move added behind the wind turbine, while the queue counts
	const reason8::SentCommand thenMove[] = {{120, WIND}, {120, SOLAR}, {130, MOVE_ID}};
	const reason8::QueueLook moveAdded{
		.frame = 133, .count = 2, .front = WIND, .back = MOVE_ID, .frontTag = 1, .backTag = 2, .sent = thenMove};
	EXPECT(queues.Seen(builder, moveAdded) == 2);
	queues.Looked(builder);
	stretches.QueueSeen(builder, 140, queues.Seen(builder, {.frame = 140, .sent = thenMove}), true);
	queues.Read();
	EXPECT(stretches.Since(builder) == 140);
	// Lua's move a frame later: the player's move was used up behind the turbine
	queues.Looked(builder);
	const reason8::QueueLook nudged{.frame = 141, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 3, .backTag = 3, .sent = thenMove};
	stretches.QueueSeen(builder, 141, queues.Seen(builder, nudged), true);
	queues.Read();
	EXPECT(stretches.Since(builder) == 140);
}

/* Lua's move replaced by the player's: the same count and command id at both
 * ends, another command by its tag, as the export tells them by their
 * parameters. */
void APlayersMoveInPlaceOfLuasCounts()
{
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int builder = 41;
	stretches.QueueSeen(builder, 200, queues.Seen(builder, {.frame = 200}), true);
	stretches.Began(builder, 200);
	queues.Looked(builder);
	const reason8::QueueLook nudged{.frame = 210, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 7, .backTag = 7};
	stretches.QueueSeen(builder, 210, queues.Seen(builder, nudged), true);
	queues.Read();
	EXPECT(stretches.Since(builder) == 200);
	const reason8::SentCommand move[] = {{212, MOVE_ID}};
	const reason8::QueueLook sameLooking{.frame = 214, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 7, .backTag = 7, .sent = move};
	stretches.QueueSeen(builder, 214, queues.Seen(builder, sameLooking), true);
	EXPECT(stretches.Since(builder) == 200);  // not there yet
	const reason8::QueueLook replaced{.frame = 215, .count = 1, .front = MOVE_ID, .back = MOVE_ID, .frontTag = 8, .backTag = 8, .sent = move};
	stretches.QueueSeen(builder, 215, queues.Seen(builder, replaced), true);
	EXPECT(!stretches.Since(builder));
}

/* The engine's own repair of what a resurrection raised follows it in the
 * queue: the run of lines the player's command began counts on, busy until it
 * is done. */
void TheEnginesCommandAfterThePlayersCounts()
{
	reason8::IdleStretches stretches;
	reason8::ExportedQueues queues;
	const int rezbot = 10;
	const reason8::SentCommand resurrect[] = {{14813, RESURRECT_ID}};
	stretches.QueueSeen(rezbot, 14814,
		queues.Seen(rezbot, {.frame = 14814, .count = 1, .front = RESURRECT_ID, .back = RESURRECT_ID, .sent = resurrect}), true);
	queues.Looked(rezbot);
	stretches.QueueSeen(rezbot, 15207, queues.Seen(rezbot, {.frame = 15207, .count = 1, .engines = 1, .sent = resurrect}), true);
	queues.Read();
	EXPECT(!stretches.Since(rezbot));
	queues.Looked(rezbot);
	stretches.QueueSeen(rezbot, 15476, queues.Seen(rezbot, {.frame = 15476, .sent = resurrect}), true);
	EXPECT(stretches.Since(rezbot) == 15476);
	queues.Gone(rezbot);
	// a unit seen for the first time: its whole queue, when the player filled it
	const reason8::SentCommand repair[] = {{15499, REPAIR_ID}};
	EXPECT(queues.Of(rezbot, {.frame = 15500, .count = 1, .engines = 1, .front = REPAIR_ID, .back = REPAIR_ID, .sent = repair})
		== 1);
}

/* The export writes a new unit's queue with the factory's orders in the frame
 * it is finished, and the samples let that queue outweigh an idle event in the
 * same frame: idle a frame later, whichever of the two events comes first.
 * Here the library sees the orders only at its next look. A unit the factory
 * gave none, as an air constructor without a rally point, is idle from its
 * idle event. */
void AUnitIdleTheFrameAFactoryFinishedItIsIdleFromTheNext()
{
	reason8::IdleStretches stretches;
	const int first = 3;
	stretches.LeftFactory(first, 13631);
	stretches.Began(first, 13631);
	EXPECT(stretches.Since(first) == 13632);
	const int second = 4;
	stretches.Began(second, 13631);
	stretches.LeftFactory(second, 13631);
	EXPECT(stretches.Since(second) == 13632);
	stretches.QueueSeen(first, 13632, 2, true);  // the factory's orders
	EXPECT(stretches.Since(first) == 13632);
	stretches.QueueSeen(first, 13633, 0, true);
	EXPECT(stretches.Since(first) == 13632);
	stretches.QueueSeen(second, 13632, 0, true);  // none: the queue was never written
	EXPECT(stretches.Since(second) == 13631);
	stretches.QueueSeen(second, 13633, 0, true);
	EXPECT(stretches.Since(second) == 13631);
	// an idle event in a later frame begins it then
	const int later = 5;
	stretches.LeftFactory(later, 13631);
	stretches.Began(later, 13640);
	EXPECT(stretches.Since(later) == 13640);
	stretches.Gone(later);
	stretches.Began(later, 14000);  // the factory's frame is forgotten with the unit
	EXPECT(stretches.Since(later) == 14000);
}

void FactoryOrdersCanBeGoneBeforeTheNextUpdate()
{
	reason8::IdleStretches stretches;
	const int ship = 9776;
	stretches.LeftFactory(ship, 18411);
	stretches.FactoryOrdersSeen(ship, 18411);
	stretches.QueueSeen(ship, 18411, 0, true);
	stretches.Began(ship, 18411);
	stretches.QueueSeen(ship, 18412, 0, true);
	EXPECT(stretches.Since(ship) == 18412);

	const int builder = 2486;
	stretches.LeftFactory(builder, 16221);
	stretches.QueueSeen(builder, 16222, 0, true);
	stretches.FactoryOrdersSeen(builder, 16222);
	stretches.Began(builder, 16222);
	stretches.QueueSeen(builder, 16223, 0, true);
	stretches.Began(builder, 16312);
	EXPECT(stretches.Since(builder) == 16223);

	const int idleFirst = 7;
	stretches.LeftFactory(idleFirst, 100);
	stretches.Began(idleFirst, 101);
	stretches.FactoryOrdersSeen(idleFirst, 101);
	stretches.QueueSeen(idleFirst, 102, 0, true);
	EXPECT(stretches.Since(idleFirst) == 102);
}

void OnlyFactoryOrdersInTheIdleFrameDelayTheStretch()
{
	reason8::IdleStretches stretches;
	const int builder = 23191;
	stretches.LeftFactory(builder, 13953);
	stretches.FactoryOrdersSeen(builder, 13953);
	stretches.QueueSeen(builder, 13954, 2, true);
	stretches.QueueSeen(builder, 13954, 0, true);
	stretches.Began(builder, 13954);
	stretches.QueueSeen(builder, 13955, 0, true);
	EXPECT(stretches.Since(builder) == 13954);

	const int stale = 8;
	stretches.LeftFactory(stale, 100);
	stretches.FactoryOrdersSeen(stale, 102);
	stretches.Began(stale, 102);
	stretches.QueueSeen(stale, 103, 0, true);
	EXPECT(stretches.Since(stale) == 102);

	const int reused = 9;
	stretches.LeftFactory(reused, 100);
	stretches.FactoryOrdersSeen(reused, 100);
	stretches.Gone(reused);
	stretches.Began(reused, 100);
	EXPECT(stretches.Since(reused) == 100);
}

/* A builder another team gives the team is idle for its new player from its
 * arrival when its queue is empty, and from when its queue empties otherwise;
 * what the team knew of it before it left counts for nothing. One given
 * before it is finished is idle only after its finish. */
void ABuilderHandedOverIdleIsIdleFromItsArrival()
{
	reason8::IdleStretches stretches;
	const int stopped = 1330;
	stretches.Received(stopped, 16138, 0, reason8::Built::finished);
	EXPECT(stretches.Since(stopped) == 16138);
	stretches.Began(stopped, 16190);  // its new player's stop: the same stretch
	EXPECT(stretches.Since(stopped) == 16138);
	// the decision at 16160 reads the state frame 16159: idle for 0.7 s
	EXPECT((16160 - 1 - *stretches.Since(stopped)) / 30.0 == 0.7);
	const int busy = 14009;
	stretches.Began(busy, 100);  // idle while it was the team's before
	stretches.Received(busy, 12868, 1, reason8::Built::finished);
	EXPECT(!stretches.Since(busy));
	stretches.QueueSeen(busy, 12869, 1, true);
	stretches.QueueSeen(busy, 12900, 0, true);  // its orders done
	EXPECT(stretches.Since(busy) == 12900);
	// one handed over unfinished, a builder or a factory, is not idle until
	// after it is finished, though its queue is empty
	const int nanoframe = 20000;
	stretches.Began(nanoframe, 100);  // what the team knew of it before counts for nothing
	stretches.Received(nanoframe, 15000, 0, reason8::Built::under_construction);
	EXPECT(!stretches.Since(nanoframe));
	stretches.QueueSeen(nanoframe, 15001, 0, true);
	EXPECT(!stretches.Since(nanoframe));
	stretches.Began(nanoframe, 15400);  // its idle event once finished
	EXPECT(stretches.Since(nanoframe) == 15400);
}

void ABuilderCheckBelongsOnlyToTheIdleStretchThatScheduledIt()
{
	reason8::IdleStretches stretches;
	const int builder = 16227;
	stretches.Began(builder, 14945);
	const reason8::LookTimer check = {.idleSince = 14945, .dueFrame = 14975};
	EXPECT(check.DueFor(stretches.Since(builder)) == 14975);
	stretches.QueueSeen(builder, 14976, 1, true);
	EXPECT(!check.DueFor(stretches.Since(builder)));
	stretches.QueueSeen(builder, 15095, 0, true);
	stretches.Began(builder, 15095);
	EXPECT(stretches.Since(builder) == 15095);
	EXPECT(!check.DueFor(stretches.Since(builder)));
}

void BuildersLeftIdleAreLookedAtOldestFirstAFewAtATime()
{
	using reason8::DueLook;
	const std::vector<DueLook> due = {{1330, 7}, {1030, 9}, {1030, 4}, {1630, 1}};
	EXPECT((reason8::FirstLooks(due, 2) == std::vector<int>{4, 9}));
	EXPECT((reason8::FirstLooks(due, 8) == std::vector<int>{4, 9, 7, 1}));
	EXPECT(reason8::FirstLooks({}, 8).empty());
	std::vector<DueLook> many;
	for (int unit = 0; unit < 20; ++unit) {
		many.push_back({1000, 100 - unit});
	}
	EXPECT(reason8::FirstLooks(many, reason8::STAY_LOOKS_PER_FRAME).size() == reason8::STAY_LOOKS_PER_FRAME);
	EXPECT(reason8::FirstLooks(many, reason8::STAY_LOOKS_PER_FRAME).front() == 81);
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
	AStructureStandsOnItsBaseInEveryFacing();
	TheNearestSectorWhereItCanStandIsFound();
	SiteSearchIsBudgetedInPlacesExamined();
	ASiteSearchRunsInBudgetedRings();
	AWidenedPolicySiteSearchSkipsTheInnerRing();
	ReportsIncludeTheLastDecisionFrameOnce();
	TimesAreKeptInFixedMemory();
	ADamagedTableMakesNoHugeOrder();
	UnitsAreQueuedAsAPlayerClicksThem();
	AFactoryIsHelpedOnlyWhenItIsTheBottleneck();
	AnIdleRezbotWaitsLongerEachTime();
	ABuilderGivenAwayIsGoneButNotDestroyed();
	ADamagedMobileBuilderRetreatsBelowThreshold();
	ACommanderRetreatsAtFloorEvenWhenBarbConfigIsLower();
	ProactiveRetreatMatchesBarbRecoveryGuards();
	ABuilderWorkingOnALargeTargetIsNotStuck();
	ReclaimUnitAndStayIdleOrdersAreTrackedCleanly();
	ABuilderCheckBelongsOnlyToTheIdleStretchThatScheduledIt();
	BuildersLeftIdleAreLookedAtOldestFirstAFewAtATime();
	IdleStretchesFollowTheWholeQueue();
	AUnitIdleBeforeItsQueueEmptiesIsIdleFromItsIdleEvent();
	AMoveNoPlayerGaveLeavesTheBuilderIdle();
	TheEnginesCommandAfterThePlayersCounts();
	ACommandFillsOneQueueWhateverItsLag();
	EachCommandTheQueueHoldsCountsOnce();
	APlayersMoveInPlaceOfLuasCounts();
	AUnitIdleTheFrameAFactoryFinishedItIsIdleFromTheNext();
	FactoryOrdersCanBeGoneBeforeTheNextUpdate();
	OnlyFactoryOrdersInTheIdleFrameDelayTheStretch();
	ABuilderHandedOverIdleIsIdleFromItsArrival();
	AreaJobsTakeTheRadiusTheirHeadDraws();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_own_orders: all passed\n");
	return EXIT_SUCCESS;
}
