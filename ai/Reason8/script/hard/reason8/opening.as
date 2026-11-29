/*
 * Reason8 opening: play a given build order, then hand back to BARb.
 *
 * An opening lists, for one side, map and start position:
 *   - the structures the commander builds, in order, by unit name;
 *   - for each factory, the first units it makes, in order, by unit name.
 * The first factory that the opening has units for makes them. The AI plays
 * the opening of its side and map whose start is nearest to its commander;
 * an opening without a map is for any map, when none is for this one.
 * The openings are data in opening_table.as, which reason8/bot/build.py
 * generates from ai/Reason8/openings.json.
 *
 * The hooks are called from manager/builder.as and manager/factory.as. When
 * there is no opening for the side, or the opening is over, they return
 * null/false and BARb's own code decides, as in stock BARb.
 *
 * The opening ends early, and BARb takes the commander and the factory, when
 * it no longer applies (EndOpening): when a commander step is not finished
 * STEP_LIMIT_SECONDS after it was first queued, when the game is past the
 * opening window (OPENING_WINDOW_SECONDS), or at the team's first contact,
 * which our BARb library reports (live_state.as; never with the engine's own
 * library). Update() checks them once a second, from main.as.
 *
 * Every decision is logged with the prefix "Reason8 opening:". With our BARb
 * library the live state (live_state.as) is logged too: at every commander
 * step, and every 30 s of game time while units go idle.
 *
 * With our BARb library and a model in the AI's folder, the opening is not
 * played: the model decides the next order of every idle builder instead
 * (next_order.as).
 */

#include "common.as"
#include "opening_table.as"
#include "reaction.as"
#include "state.as"
#include "next_order.as"


namespace Reason8 {

class SStep {  // one structure for the commander, the BARb task type that builds it,
              // and where the human player placed it (x < 0: not known)
	SStep(const string& in unitName, Task::BuildType taskType, float placeX, float placeZ) {
		unit = unitName;
		type = taskType;
		x = placeX;
		z = placeZ;
	}
	SStep() {}
	string unit;
	Task::BuildType type;
	float x;
	float z;
}

class SFactoryOpening {  // the first units of one factory
	SFactoryOpening(const string& in factoryName, array<string>& in unitNames) {
		factory = factoryName;
		units = unitNames;
	}
	SFactoryOpening() {}
	string factory;
	array<string> units;
}

/*
 * An opening as reason8/bot/build.py writes it: the steps and factories are strings
 * ("unit TYPE x z;..." and "factory:unit,unit;..."), turned into arrays by Decode() for
 * the opening that is played only.
 */
class SOpening {
	SOpening(const string& in sideName, const string& in mapName, const string& in positionName,
			float x, float z, const string& in encodedSteps, const string& in encodedFactories)
	{
		side = sideName;
		map = mapName;
		position = positionName;
		startX = x;
		startZ = z;
		steps = encodedSteps;
		factoryText = encodedFactories;
	}
	SOpening() {}
	string side;
	string map;  // empty: any map
	string position;
	float startX;
	float startZ;
	string steps;
	string factoryText;
	array<SStep> commander;
	array<SFactoryOpening> factories;

	void Decode()
	{
		array<string> encoded = Split(steps, ";");
		for (uint i = 0; i < encoded.length(); ++i) {
			array<string> fields = Split(encoded[i], " ");
			if (fields.length() == 4)
				commander.insertLast(SStep(fields[0], TaskType(fields[1]),
					float(parseInt(fields[2])), float(parseInt(fields[3]))));
		}
		array<string> encodedFactories = Split(factoryText, ";");
		for (uint i = 0; i < encodedFactories.length(); ++i) {
			array<string> parts = Split(encodedFactories[i], ":");
			if (parts.length() == 2)
				factories.insertLast(SFactoryOpening(parts[0], Split(parts[1], ",")));
		}
	}
}

// A step is skipped after this many failed tries (task aborted, or BARb offered something else)
const int MAX_TRIES = 5;
// A commander step not finished this long after it was first queued ends the opening. In
// human openings on Supreme Isthmus 99% of the gaps between two structure orders are
// shorter (docs/reference/in-game.md, "When the opening ends").
const int STEP_LIMIT_SECONDS = 111;
// No opening goes past the first 8 minutes of game time, the opening window of
// docs/decisions/0012.
const int OPENING_WINDOW_SECONDS = 8 * 60;

bool isOpeningChosen = false;
bool isOpeningOver = false;  // ended early (EndOpening): BARb decides for every unit
SOpening@ opening = null;
uint commanderStep = 0;
int stepFrame = -1;  // when the current commander step was first queued
int tries = 0;
int retryFrame = 0;  // a failed step is tried again from this frame on
int stateLoggedStep = -1;  // the commander step the live state was last logged for
IUnitTask@ commanderTask = null;  // the task of the current commander step
CCircuitUnit@ openingFactory = null;  // the factory that makes the opening's units
array<string> factoryUnits;
uint factoryStep = 0;
int factoryTries = 0;
IUnitTask@ factoryTask = null;  // the task of the current factory unit

// An opening is played only when one of its first FIRST_PLACES commander places is within
// this many map units of the commander's own start. The export leaves out openings built
// further from their position's start; this covers a bot that starts away from it, as in
// lobby games with fewer players than positions.
const float MAX_FIRST_PLACES_DISTANCE = 700.f;
const uint FIRST_PLACES = 3;

// Whether one of the first FIRST_PLACES known places of `candidate`'s commander steps is
// within MAX_FIRST_PLACES_DISTANCE of (x, z); true when none is known.
bool StartsNear(const SOpening& in candidate, float x, float z)
{
	array<string> encoded = Split(candidate.steps, ";");
	uint known = 0;
	for (uint i = 0; i < encoded.length() && known < FIRST_PLACES; ++i) {
		array<string> fields = Split(encoded[i], " ");
		if (fields.length() != 4)
			continue;
		const float placeX = float(parseInt(fields[2]));
		const float placeZ = float(parseInt(fields[3]));
		if (placeX < 0.f)
			continue;
		++known;
		const float dx = placeX - x;
		const float dz = placeZ - z;
		if (dx * dx + dz * dz <= MAX_FIRST_PLACES_DISTANCE * MAX_FIRST_PLACES_DISTANCE)
			return true;
	}
	return known == 0;
}

/*
 * The opening to play, chosen once: of the openings for the AI's side and map,
 * those of the position whose start is nearest to `position` (the commander's
 * place at the start), and of them one at random that starts near it
 * (StartsNear); without one, the first for the side and any map.
 */
SOpening@ GetOpening(const AIFloat3& in position_)
{
	if (isOpeningChosen)
		return opening;
	isOpeningChosen = true;

	const string side = ai.GetSideName();
	const string mapName = ai.GetMapName();
	array<SOpening> openings = MakeOpenings();
	// the position: of the openings for the side and map, the one whose start is nearest
	float nearest = -1.f;
	string position;
	for (uint i = 0; i < openings.length(); ++i) {
		if (openings[i].side != side || openings[i].map != mapName)
			continue;
		const float dx = openings[i].startX - position_.x;
		const float dz = openings[i].startZ - position_.z;
		const float distance = dx * dx + dz * dz;  // squared
		if (nearest < 0.f || distance < nearest) {
			nearest = distance;
			position = openings[i].position;
		}
	}
	// the opening: one of the position's openings that start near the commander, at random
	array<uint> variants;
	array<int> near;  // of `variants`, those to choose from
	for (uint i = 0; i < openings.length(); ++i) {
		if (openings[i].side != side || openings[i].map != mapName || openings[i].position != position)
			continue;
		variants.insertLast(i);
		if (StartsNear(openings[i], position_.x, position_.z)) {
			near.insertLast(int(variants.length()) - 1);
		} else {
			Log("position " + position + ", opening " + variants.length()
				+ ": its first places are further than " + int(MAX_FIRST_PLACES_DISTANCE)
				+ " from the start, not played");
		}
	}
	int variant = -1;
	if (near.length() > 0) {
		// teams that start in the same second share the random sequence: add the team
		variant = near[(AiRandom(0, 9999) + ai.teamId) % int(near.length())];
		@opening = openings[variants[variant]];
	}
	for (uint i = 0; opening is null && i < openings.length(); ++i) {
		if (openings[i].side == side && openings[i].map.length() == 0)
			@opening = openings[i];
	}
	if (opening !is null)
		opening.Decode();
	Log("side '" + side + "', map '" + mapName + "', start "
		+ int(position_.x) + " " + int(position_.z) + ": "
		+ (opening is null ? "no opening, BARb plays its own"
			: (opening.map.length() == 0 ? "the opening for any map"
				: "position " + opening.position + " (start " + int(opening.startX) + " "
					+ int(opening.startZ) + "), opening " + (variant + 1) + " of " + variants.length())
				+ ", " + opening.commander.length() + " commander steps, "
				+ opening.factories.length() + " factories"));
	return opening;
}

void NextCommanderStep()
{
	++commanderStep;
	tries = 0;
	stepFrame = -1;
	@commanderTask = null;
	if (opening !is null && commanderStep == opening.commander.length())
		Log("commander steps done at frame " + ai.frame + ", BARb takes over");
}

/*
 * Called for an idle builder. Returns the commander's next opening task, or
 * null when BARb should decide (not the commander, no opening, opening over).
 */
IUnitTask@ MakeCommanderTask(CCircuitUnit@ unit)
{
	if (ModelOrdersMode() || !unit.circuitDef.IsRoleAny(Unit::Role::COMM.mask))
		return null;
	SOpening@ plan = GetOpening(unit.GetPos(ai.frame));
	if (plan is null || isOpeningOver)
		return null;
	if (commanderTask !is null)
		return commanderTask;  // the commander dropped the current step and is idle again
	if (ai.frame < retryFrame) {
		madeWait = true;
		return aiBuilderMgr.Enqueue(TaskB::Wait(retryFrame - ai.frame));
	}

	if (stateLoggedStep != int(commanderStep) && commanderStep < plan.commander.length()) {
		stateLoggedStep = int(commanderStep);
		LogState();  // what the step is decided on
	}
	while (commanderStep < plan.commander.length()) {
		if (stepFrame < 0)
			stepFrame = ai.frame;
		const string unitName = plan.commander[commanderStep].unit;
		const Task::BuildType type = plan.commander[commanderStep].type;
		CCircuitDef@ buildDef = GetOrderedDef(unitName);
		if (buildDef is null || tries >= MAX_TRIES) {
			Log("step " + (commanderStep + 1) + " " + unitName + ": skipped");
			NextCommanderStep();
			continue;
		}

		const SStep@ planned = plan.commander[commanderStep];
		if (type == Task::BuildType::MEX && planned.x >= 0.f) {
			// the free metal spot nearest to where the human built this extractor
			AIFloat3 spotPosition;
			const int spot = NearestSpot(planned.x, planned.z, spotPosition);
			if (spot >= 0) {
				takenSpots.insertLast(spot);
				@commanderTask = aiBuilderMgr.Enqueue(
					TaskB::Spot(type, Task::Priority::NOW, buildDef, spotPosition, spot));
				++tries;
				Log("step " + (commanderStep + 1) + " " + unitName + ": spot " + spot + " at "
					+ int(spotPosition.x) + " " + int(spotPosition.z) + ", frame " + ai.frame);
				return commanderTask;
			}
		}
		if (type == Task::BuildType::MEX) {
			// without a place or the game's spots, BARb picks the task; it is taken
			// only when it is an extractor of the ordered type.
			IUnitTask@ offer = aiBuilderMgr.DefaultMakeTask(unit);
			if (offer is null || offer.GetType() != Task::Type::BUILDER)
				return offer;  // BARb is not ready (path query, or a short wait)
			IBuilderTask@ build = cast<IBuilderTask>(offer);
			if (build !is null && build.GetBuildType() == Task::BuildType::MEX
				&& build.buildDef is buildDef)
			{
				@commanderTask = offer;
				Log("step " + (commanderStep + 1) + " " + unitName + ": BARb's extractor task, frame " + ai.frame);
				return offer;
			}
			++tries;
			Log("step " + (commanderStep + 1) + " " + unitName + ": BARb offered another task, try " + tries);
			madeWait = true;
			return aiBuilderMgr.Enqueue(TaskB::Wait(SECOND));
		}

		// where the human placed it; after a failure (BARb found no site there), or
		// when the place is not known, next to the builder
		const AIFloat3 position = (planned.x >= 0.f && tries == 0)
			? AIFloat3(planned.x, 0.f, planned.z) : unit.GetPos(ai.frame);
		if (type == Task::BuildType::FACTORY) {
			@commanderTask = aiBuilderMgr.Enqueue(
				TaskB::Factory(Task::Priority::NOW, buildDef, position, null));
		} else {
			@commanderTask = aiBuilderMgr.Enqueue(
				TaskB::Common(type, Task::Priority::NOW, buildDef, position));
		}
		++tries;
		Log("step " + (commanderStep + 1) + " " + unitName + ": task queued, frame " + ai.frame);
		return commanderTask;
	}
	return null;
}

/*
 * Called when a builder task ends. A finished step moves the opening on; a
 * failed one is tried again (up to MAX_TRIES).
 */
void CommanderTaskRemoved(IUnitTask@ task, bool done)
{
	if (commanderTask is null || task !is commanderTask)
		return;
	if (done) {
		Log("step " + (commanderStep + 1) + ": finished, frame " + ai.frame);
		NextCommanderStep();
	} else {
		Log("step " + (commanderStep + 1) + ": task failed, frame " + ai.frame);
		@commanderTask = null;
		// a task that fails at once (no place to build it) would use up its tries in a
		// second; wait longer after each failure
		retryFrame = ai.frame + 2 * SECOND * tries;
	}
}

/*
 * Called when a factory is finished. When the opening lists units for it,
 * remembers the factory and returns true; returns false when BARb's own opener
 * should be used.
 */
bool StartFactoryOpening(CCircuitUnit@ factory)
{
	if (ModelOrdersMode())
		return false;
	SOpening@ plan = GetOpening(factory.GetPos(ai.frame));
	if (plan is null || isOpeningOver || openingFactory !is null || factoryStep > 0)
		return false;

	const string factoryName = factory.circuitDef.GetName();
	for (uint i = 0; i < plan.factories.length(); ++i) {
		if (plan.factories[i].factory != factoryName)
			continue;

		@openingFactory = factory;
		factoryUnits = plan.factories[i].units;
		string listed = "";
		for (uint j = 0; j < factoryUnits.length(); ++j)
			listed += " " + factoryUnits[j];
		Log("factory " + factoryName + ": will make" + listed + ", frame " + ai.frame);
		return true;
	}
	Log("factory " + factoryName + ": not in the opening, BARb's opener is used");
	return false;
}

void NextFactoryStep()
{
	++factoryStep;
	factoryTries = 0;
	@factoryTask = null;
	if (factoryStep == factoryUnits.length()) {
		Log("factory units done at frame " + ai.frame + ", BARb takes over");
		@openingFactory = null;
	}
}

/*
 * Called for an idle factory. Returns the task for the opening's next unit,
 * or null when BARb should decide. One unit is queued at a time, so that a
 * task BARb gives up on can be queued again without changing the order.
 */
IUnitTask@ MakeFactoryTask(CCircuitUnit@ unit)
{
	if (openingFactory is null || unit !is openingFactory)
		return null;
	if (factoryTask !is null)
		return factoryTask;  // the factory dropped the current unit and is idle again

	while (factoryStep < factoryUnits.length()) {
		const string unitName = factoryUnits[factoryStep];
		CCircuitDef@ buildDef = GetOrderedDef(unitName);
		if (buildDef is null || factoryTries >= MAX_TRIES) {
			Log("factory unit " + (factoryStep + 1) + " " + unitName + ": skipped");
			NextFactoryStep();
			continue;
		}

		// same priorities as BARb's own opener
		Task::Priority priority;
		Task::RecruitType recruit;
		if (buildDef.IsRoleAny(Unit::Role::BUILDER.mask)) {
			priority = Task::Priority::NORMAL;
			recruit  = Task::RecruitType::BUILDPOWER;
		} else {
			priority = Task::Priority::HIGH;
			recruit  = Task::RecruitType::FIREPOWER;
		}
		@factoryTask = aiFactoryMgr.Enqueue(
			TaskS::Recruit(recruit, priority, buildDef, unit.GetPos(ai.frame), 64.f));
		++factoryTries;
		Log("factory unit " + (factoryStep + 1) + " " + unitName + ": task queued, frame " + ai.frame);
		return factoryTask;
	}
	return null;
}

/*
 * Called when a factory task ends. A finished unit moves the opening on; a
 * failed one is queued again (up to MAX_TRIES).
 */
void FactoryTaskRemoved(IUnitTask@ task, bool done)
{
	if (factoryTask is null || task !is factoryTask)
		return;
	if (done) {
		Log("factory unit " + (factoryStep + 1) + ": done, frame " + ai.frame);
		NextFactoryStep();
	} else {
		Log("factory unit " + (factoryStep + 1) + ": task failed, frame " + ai.frame);
		@factoryTask = null;
	}
}

/*
 * Called when a factory is lost. Without its factory the rest of the
 * opening's units are dropped.
 */
void FactoryRemoved(CCircuitUnit@ unit)
{
	if (openingFactory is null || unit !is openingFactory)
		return;
	Log("factory lost at frame " + ai.frame + ", BARb takes over");
	@openingFactory = null;
	@factoryTask = null;
}

/*
 * Ends the opening before it is played to the end, because it no longer
 * applies: BARb takes the commander and the factory. The commander's current
 * step is aborted (BARb finishes or reclaims a building it had started); the
 * factory finishes the unit it is making. `reason` is one word, for
 * `reason8 bot check`; `detail` says what happened.
 */
void EndOpening(const string& in reason, const string& in detail)
{
	if (isOpeningOver)
		return;
	isOpeningOver = true;
	Log("opening ended at frame " + ai.frame + ", " + reason + ": " + detail
		+ "; commander steps done " + commanderStep + " of " + opening.commander.length()
		+ ", factory units done " + factoryStep + " of " + factoryUnits.length()
		+ "; BARb takes over");
	IUnitTask@ step = commanderTask;
	@commanderTask = null;
	@openingFactory = null;
	@factoryTask = null;
	if (step !is null)
		step.Abort();
}

/*
 * Called once a second from main.as. Ends the opening when it no longer
 * applies, or the model's orders (next_order.as) when the model decides. A
 * commander stuck on a step is never idle, so this cannot wait for the
 * builder hooks.
 */
void Update()
{
	if (ModelOrdersMode()) {
		UpdateModelOrders();
		return;
	}
	if (opening is null || isOpeningOver)
		return;
	if (commanderStep >= opening.commander.length() && openingFactory is null)
		return;  // played to the end
	const int contactFrame = FirstContactFrame();
	if (contactFrame >= 0) {
		EndOpening("contact", "first contact at frame " + contactFrame + ", " + FirstContact());
		return;
	}
	if (ai.frame >= OPENING_WINDOW_SECONDS * SECOND) {
		EndOpening("time", "the game is past the opening window of "
			+ OPENING_WINDOW_SECONDS + " s");
		return;
	}
	if (commanderStep < opening.commander.length() && stepFrame >= 0
		&& ai.frame - stepFrame > STEP_LIMIT_SECONDS * SECOND)
	{
		EndOpening("step", "step " + (commanderStep + 1) + " "
			+ opening.commander[commanderStep].unit + " not finished "
			+ STEP_LIMIT_SECONDS + " s after it was queued");
	}
}

}  // namespace Reason8
