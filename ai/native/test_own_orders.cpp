/* Tests of PlacesAndTargets.h and OwnOrders.h without the engine. ai/native/build.sh
 * compiles and runs it before it builds the library:
 *
 *   g++ -std=c++20 -I ai/native ai/native/test_own_orders.cpp -o test_own_orders && ./test_own_orders
 *
 * GPL-2.0-or-later. */

#include "OwnOrders.h"
#include "PlacesAndTargets.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using reason8::Candidate;
using reason8::Claims;
using reason8::NearestStandIn;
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
	NearestStandIn standIn;
	const std::vector<Candidate> targets = {CandidateAt(1, 500.f, 0.f), CandidateAt(2, 100.f, 100.f), CandidateAt(3, -300.f, 0.f)};
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::TARGET, targets) == 1);
	EXPECT(standIn.Choose(At(-250.f, 0.f), Pick::SITE, targets) == 2);
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::TARGET, {}) == -1);
	// a tie goes to the first
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::TARGET, {CandidateAt(1, 10.f, 0.f), CandidateAt(2, -10.f, 0.f)}) == 0);
}

void AUsualSpotComesBeforeANearerOne()
{
	NearestStandIn standIn;
	std::vector<Candidate> spots = {CandidateAt(10, 50.f, 0.f), CandidateAt(11, 900.f, 0.f), CandidateAt(12, 600.f, 0.f)};
	spots[1].usualRank = 3;
	spots[2].usualRank = 2;
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::SPOT, spots) == 2);  // the lowest rank, not the nearest
	spots[1].usualRank = 0;
	spots[2].usualRank = 0;
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::SPOT, spots) == 0);  // none usual: the nearest
	// ranks count only for spots: a site or target goes to the nearest
	spots[1].usualRank = 1;
	EXPECT(standIn.Choose(At(0.f, 0.f), Pick::SITE, spots) == 0);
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

}  // namespace

int main()
{
	TheNearestCandidateIsChosen();
	AUsualSpotComesBeforeANearerOne();
	ABuilderThatNeitherMovesNorWorksIsStuck();
	ASpotOrFeatureGoesToOneOrder();
	PlannedSitesDoNotOverlap();
	ARefusedPlaceIsLeftOutForAWhile();
	if (failures != 0) {
		std::fprintf(stderr, "%d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_own_orders: all passed\n");
	return EXIT_SUCCESS;
}
