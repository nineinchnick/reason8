/*
 * Reason8 reaction delays (docs/decisions/0004): an idle factory or builder
 * waits as long as a player of the bot's band takes to notice it and give it
 * orders, and one look gives it as much work as a player's look does. The
 * delays and batches are data in reaction_table.as, which reason8/bot/build.py
 * generates from ai/Reason8/reactions.json.
 *
 * ReactionWait, WaitGiven, TaskGiven, TaskEnded and ForgetReactions are called from
 * manager/builder.as and manager/factory.as.
 */

#include "common.as"
#include "reaction_table.as"
#include "state.as"


namespace Reason8 {

// BARb gives a unit nothing within this many frames of the end of its last task, a wait
// included (CIdleTask::Update), so a wait ends this much before the unit can get an order.
const int BARB_IDLE_FRAMES = 20;

class SReaction {  // one kind of unit in one phase of the game
	string kind;
	int untilFrame;
	array<float> quantiles;  // seconds
}

array<SReaction@> reactionRows;
bool areReactionsRead = false;
array<int> dueUnits;  // units whose batch is used up, and since when: their next idle draws a delay
array<int> idleSince;
array<int> givenUnits;  // the real task each unit was last given, and the unit's kind
array<IUnitTask@> givenTasks;
array<string> givenKinds;
array<int> batchUnits;  // units in a batch, and how many tasks the batch has left
array<int> batchLeft;
array<string> batchKinds;  // mean units started per look, by kind (BATCHES)
array<float> batchMeans;
array<int> waitingUnits;  // units waiting out a delay, and when a player would notice them
array<int> releaseFrames;
array<IUnitTask@> waitingTasks;

void ReadReactions()
{
	areReactionsRead = true;
	for (uint i = 0; i < BATCHES.length(); ++i) {
		array<string> fields = Split(BATCHES[i], " ");
		if (fields.length() == 2) {
			batchKinds.insertLast(fields[0]);
			batchMeans.insertLast(float(parseFloat(fields[1])));
		}
	}
	for (uint i = 0; i < REACTIONS.length(); ++i) {
		array<string> fields = Split(REACTIONS[i], " ");
		if (fields.length() < 3)
			continue;
		SReaction row;
		row.kind = fields[0];
		row.untilFrame = int(parseInt(fields[1])) * SECOND;
		for (uint j = 2; j < fields.length(); ++j)
			row.quantiles.insertLast(float(parseFloat(fields[j])));
		reactionRows.insertLast(row);
	}
}

SReaction@ CurrentReaction(const string& in kind)
{
	SReaction@ row = null;
	for (uint i = 0; i < reactionRows.length(); ++i) {
		if (reactionRows[i].kind != kind)
			continue;
		@row = reactionRows[i];
		if (ai.frame < reactionRows[i].untilFrame)
			break;
	}
	return row;
}

// A reaction delay in frames for a unit of `kind`, drawn for the current phase; 0: none.
int DrawReaction(const string& in kind)
{
	if (!areReactionsRead)
		ReadReactions();
	SReaction@ row = CurrentReaction(kind);
	if (row is null && kind == "commander")
		@row = CurrentReaction("builder");  // an older reactions.json counts commanders as builders
	if (row is null || row.quantiles.length() == 0)
		return 0;
	const float seconds = row.quantiles[AiRandom(0, int(row.quantiles.length()) - 1)];
	return int(seconds * SECOND);
}

string ReactionKind(CCircuitUnit@ unit, bool isFactory)
{
	if (isFactory)
		return "factory";
	if (unit.circuitDef.IsRoleAny(Unit::Role::COMM.mask))
		return "commander";
	return unit.circuitDef.GetName().findFirst("nanotc") >= 0 ? "turret" : "builder";
}

/*
 * Called first for every idle factory or builder. After a real task, the unit gets no
 * order until a drawn delay after it went idle: returns the frames its wait task has to
 * last, or 0 to go on. BARb asks at least BARB_IDLE_FRAMES after the unit went idle and
 * again as long after the wait ended. Both are part of the delay, not added to it.
 */
int ReactionWait(CCircuitUnit@ unit, bool isFactory)
{
	LogStateEvery30Seconds();
	if (!ReactionDelays())
		return 0;  // the AI option reaction_delays is off
	const int waiting = waitingUnits.find(unit.id);
	if (waiting >= 0) {
		if (ai.frame < releaseFrames[waiting])
			return WaitTaskFrames(releaseFrames[waiting]);
		RemoveWaiting(waiting);
		return 0;
	}
	const int due = dueUnits.find(unit.id);
	if (due < 0)
		return 0;
	const int releaseFrame = idleSince[due] + DrawReaction(ReactionKind(unit, isFactory));
	RemoveDue(due);
	if (releaseFrame <= ai.frame)
		return 0;
	waitingUnits.insertLast(unit.id);
	releaseFrames.insertLast(releaseFrame);
	waitingTasks.insertLast(null);
	LogWaitEvent(unit.id, releaseFrame - ai.frame);
	return WaitTaskFrames(releaseFrame);
}

// At least 1: a BARb wait of 0 frames never ends.
int WaitTaskFrames(int releaseFrame)
{
	const int frames = releaseFrame - ai.frame - BARB_IDLE_FRAMES;
	return frames > 1 ? frames : 1;
}

// Records the wait task holding `unitId` so aborting it (e.g. to retreat) clears the wait.
void WaitGiven(int unitId, IUnitTask@ task)
{
	const int waiting = waitingUnits.find(unitId);
	if (waiting >= 0)
		@waitingTasks[waiting] = task;
}

// Clears any pending or active reaction wait for `unitId` (e.g. when retreating).
void CancelReactionWait(int unitId)
{
	const int waiting = waitingUnits.find(unitId);
	if (waiting >= 0)
		RemoveWaiting(waiting);
	const int due = dueUnits.find(unitId);
	if (due >= 0)
		RemoveDue(due);
}

// Called when a unit is lost: the engine gives its id to a later unit, which must not
// inherit its wait or what is left of its batch.
void ForgetReactions(int unitId)
{
	CancelReactionWait(unitId);
	const int given = givenUnits.find(unitId);
	if (given >= 0)
		RemoveGiven(given);
	const int batch = batchUnits.find(unitId);
	if (batch >= 0)
		RemoveBatch(batch);
}

void RemoveWaiting(int index)
{
	waitingUnits.removeAt(index);
	releaseFrames.removeAt(index);
	waitingTasks.removeAt(index);
}

void RemoveDue(int index)
{
	dueUnits.removeAt(index);
	idleSince.removeAt(index);
}

void RemoveGiven(int index)
{
	givenUnits.removeAt(index);
	givenTasks.removeAt(index);
	givenKinds.removeAt(index);
}

void RemoveBatch(int index)
{
	batchUnits.removeAt(index);
	batchLeft.removeAt(index);
}

// Called with the task an idle unit got, to know whose task it is when it finishes.
void TaskGiven(CCircuitUnit@ unit, IUnitTask@ task, bool isFactory)
{
	if (task !is null) {
		const int index = givenUnits.find(unit.id);
		if (index >= 0) {
			@givenTasks[index] = task;
		} else {
			givenUnits.insertLast(unit.id);
			givenTasks.insertLast(task);
			givenKinds.insertLast(ReactionKind(unit, isFactory));
		}
	}
}

/*
 * How many tasks one look gives a unit of `kind`: a player queues several units in a
 * factory and a drag of buildings for a builder. Drawn evenly from 1 to twice the measured
 * mean less one, so its mean is the players'.
 */
int DrawBatch(const string& in kind)
{
	if (!areReactionsRead)
		ReadReactions();
	int index = batchKinds.find(kind);
	if (index < 0 && kind == "commander")
		index = batchKinds.find("builder");  // an older reactions.json, as in DrawReaction
	if (index < 0)
		return 1;
	const int mean = int(batchMeans[index] + 0.5f);
	return mean <= 1 ? 1 : AiRandom(1, 2 * mean - 1);
}

// Called when a task ends. A finished factory task uses one unit of its attention
// batch so queuing a multi-unit policy order does not exhaust the whole batch at once;
// a builder's batch still counts each of its orders, as a player's drag does. When the
// batch is used up, the unit's next idle draws a delay.
void TaskEnded(IUnitTask@ task, bool done)
{
	if (task is null)
		return;
	for (uint i = 0; i < waitingTasks.length(); ++i) {
		if (waitingTasks[i] !is task)
			continue;
		RemoveWaiting(i);
		return;
	}
	for (uint i = 0; i < givenTasks.length(); ++i) {
		if (givenTasks[i] !is task)
			continue;
		const int unitId = givenUnits[i];
		const string kind = givenKinds[i];
		RemoveGiven(i);
		if (!done)
			return;
		int batch = batchUnits.find(unitId);
		if (batch < 0) {
			batchUnits.insertLast(unitId);
			batchLeft.insertLast(DrawBatch(kind));
			batch = int(batchUnits.length()) - 1;
		}
		// The factory mean counts units, but a factory's task takes 1 whatever it queued:
		// the policy orders one factory batch at a time and never queues the next one
		// ahead, as players do. Counting units here would double the factory's waits.
		// Change it together with the policy's factory batches.
		batchLeft[batch] -= kind == "factory" ? 1 : OrderUnits(task);
		if (batchLeft[batch] > 0)
			return;
		RemoveBatch(batch);
		const int due = dueUnits.find(unitId);
		if (due >= 0)
			RemoveDue(due);
		dueUnits.insertLast(unitId);
		idleSince.insertLast(ai.frame);
		return;
	}
}

}  // namespace Reason8
