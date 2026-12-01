/*
 * Reason8 next order (docs/decisions/0007, 0008): for the whole game the bot, as one player,
 * decides the next order for every unit with build power that has nothing to do, as a
 * person notices an idle builder and gives it something to do, and gives the engine's
 * commands for it itself.
 *
 * On when our BARb library is installed and the AI's folder has a model (the learned one
 * or the stand-in); otherwise BARb decides every order, as stock BARb. Our library
 * (ai/native/NextOrder.cpp) consults the model, which sees the team's whole state, about
 * the idle builder, removes the answers the builder can never carry out and those it could
 * not carry out in the last 30 s, rescales the rest and draws among those of at least 10%;
 * it chooses the place or target, sends the commands and follows the order to its end on a
 * task of its own, which BARb's managers leave alone. This script finds the AI's start
 * position and its usual metal spots for it, and calls it from the idle hooks of
 * manager/builder.as and manager/factory.as, after the reaction delay.
 *
 * Only a unit the model has no answers for is left to BARb, until BARb gives it something
 * to do; BARb's orders to it enter the model's order history. The model's orders go on past
 * the team's first contact, which is logged, to the end of the game.
 *
 * Every line is logged with the prefix "Reason8 next order:", like the library's own.
 */

#include "common.as"
#include "next_order_table.as"
#include "state.as"


namespace Reason8 {

bool isModeChecked = false;
bool areModelOrders = false;
bool areModelOrdersOver = false;  // never set: the model decides to the end of the game
bool isContactLogged = false;

// The usual metal spots of the AI's map and position, in the order players take them
bool areUsualSpotsChosen = false;
array<float> usualX;
array<float> usualZ;
// The AI's own start, and how far the usual spots may be from it: as far as the farthest
// of them is from their position's start. A lobby game with fewer players than positions
// starts a team hundreds of units from the nearest position.
AIFloat3 ownStart;
float usualReach = 0.f;

// Units BARb decides for, until it gives them something to do
array<int> barbUnits;

void OrderLog(const string& in message)
{
	AiLog("Reason8 next order: team " + ai.teamId + ": " + message);
}

/* Whether the model decides builders' next orders in this game: decided once, from the
 * AI option, by our library. */
bool ModelOrdersMode()
{
	if (!isModeChecked) {
		isModeChecked = true;
		areModelOrders = ModelOrders();
		if (areModelOrders)
			OrderLog("the model decides the next orders of idle builders for the whole game");
	}
	return areModelOrders;
}

/*
 * The usual metal spots of the map's position whose start is nearest to `position`,
 * chosen once, and that position and its role for the model's inputs. A row of
 * USUAL_SPOTS is "<map>|<position>|<start x> <start z>|<x> <z> ...|<role>".
 */
void ChooseUsualSpots(const AIFloat3& in position)
{
	areUsualSpotsChosen = true;
	const string mapName = ai.GetMapName();
	float nearest = -1.f;
	string chosen;
	string chosenPosition;
	string chosenRole;
	string spots;
	for (uint i = 0; i < USUAL_SPOTS.length(); ++i) {
		array<string> parts = Split(USUAL_SPOTS[i], "|");
		if (parts.length() != 5 || parts[0] != mapName)
			continue;
		array<string> start = Split(parts[2], " ");
		if (start.length() != 2)
			continue;
		const float dx = float(parseFloat(start[0])) - position.x;
		const float dz = float(parseFloat(start[1])) - position.z;
		if (nearest < 0.f || dx * dx + dz * dz < nearest) {
			nearest = dx * dx + dz * dz;
			chosen = parts[1] + " (start " + parts[2] + ")";
			chosenPosition = parts[1];
			chosenRole = parts[4];
			spots = parts[3];
		}
	}
	SetStart(chosenPosition, chosenRole);
	ownStart = position;
	array<string> values = Split(spots, " ");
	for (uint i = 0; i + 1 < values.length(); i += 2) {
		usualX.insertLast(float(parseFloat(values[i])));
		usualZ.insertLast(float(parseFloat(values[i + 1])));
	}
	const float nearestDistance = sqrt(nearest);
	if (usualX.length() > 0) {
		array<string> start = Split(chosen.substr(chosen.findFirst("(start ") + 7), " ");
		const float startX = float(parseFloat(start[0]));
		const float startZ = float(parseFloat(start[1]));
		for (uint i = 0; i < usualX.length(); ++i) {
			const float dx = usualX[i] - startX;
			const float dz = usualZ[i] - startZ;
			const float distance = sqrt(dx * dx + dz * dz);
			if (distance > usualReach)
				usualReach = distance;
		}
	}
	for (uint i = 0; i < usualX.length(); ++i) {
		const float fromStartX = usualX[i] - ownStart.x;
		const float fromStartZ = usualZ[i] - ownStart.z;
		if (fromStartX * fromStartX + fromStartZ * fromStartZ <= usualReach * usualReach)
			UsualSpot(usualX[i], usualZ[i]);  // else the position's spot, far from where this AI started
	}
	OrderLog("map '" + mapName + "', start " + int(position.x) + " " + int(position.z) + ": "
		+ (usualX.length() == 0 ? "no usual metal spots, extractors go to the nearest free spot"
			: "position " + chosen + ", role " + (chosenRole.length() == 0 ? "unknown" : chosenRole) + ", "
			+ usualX.length() + " usual metal spots, " + int(nearestDistance) + " from this start; "
			+ "those within " + int(usualReach) + " of it are used"));
	// no usual spots: no position near this start, so no distance to it
	LogStartEvent(position.x, position.z, int(usualX.length()), usualX.length() == 0 ? -1 : int(nearestDistance),
		int(usualReach));
}

void LeaveToBarb(int unitId)
{
	if (barbUnits.find(unitId) < 0)
		barbUnits.insertLast(unitId);
}

/*
 * Called for an idle builder or factory, after its reaction delay, and for a builder on a
 * task that BARb reevaluates. Returns the task of the order the library gave, or null when
 * it is left to BARb.
 */
IUnitTask@ NextOrderFor(CCircuitUnit@ unit, bool isFactory)
{
	if (!ModelOrdersMode() || areModelOrdersOver)
		return null;
	if (barbUnits.find(unit.id) >= 0)
		return null;  // BARb has not given it anything yet since it was left to BARb
	if (!areUsualSpotsChosen)
		ChooseUsualSpots(unit.GetPos(ai.frame));
	IUnitTask@ task = GiveOrder(unit);
	if (task is null)
		LeaveToBarb(unit.id);
	return task;
}

/* Called with the task BARb gave a unit that got no order from the model. */
void BarbGave(CCircuitUnit@ unit, IUnitTask@ task)
{
	if (task is null || task.GetType() == Task::Type::WAIT)
		return;
	if (areModelOrders && !areModelOrdersOver)
		BarbOrdered(unit, task);  // an order of the bot all the same, for the model's history
	const int index = barbUnits.find(unit.id);
	if (index >= 0)
		barbUnits.removeAt(index);  // at its next idle the model decides again
}

/*
 * Called when a factory is finished. Returns true when the model will decide its units,
 * so that BARb's own opener does not queue them.
 */
bool FactoryTakesModelOrders(CCircuitUnit@ factory)
{
	return ModelOrdersMode() && !areModelOrdersOver;
}

/* Called once a second from main.as. */
void Update()
{
	if (!ModelOrdersMode() || areModelOrdersOver)
		return;
	LogStateEvery30Seconds();
	const int contactFrame = FirstContactFrame();
	if (contactFrame >= 0 && !isContactLogged) {
		isContactLogged = true;
		OrderLog("first contact at frame " + contactFrame + ", " + FirstContact() + "; the model goes on");
		LogContactEvent();
	}
}

}  // namespace Reason8
