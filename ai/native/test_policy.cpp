/* Tests of Policy.h against the test vectors of the neural policy
 * (tests/models/policy_vectors.json, docs/reference/policy-file.md): for
 * every decision and every order of it, the logits of every head as PyTorch
 * computed them; and of the encoding of the live entities (LiveEntities.h)
 * as reason8.policy.samples encodes them. ai/native/build.sh compiles and
 * runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_policy.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_policy
 *   ./test_policy tests/models/policy_vectors.json
 *
 * The vectors name the policy file, read from their folder. The test also
 * reports what loading it and deciding take: a decision is the encoding of
 * its inputs and one order with every head, the cells around one anchor.
 *
 * GPL-2.0-or-later. */

#include "LiveEntities.h"
#include "Policy.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

using reason8::EntitySlots;
using reason8::LiveFeature;
using reason8::LiveSpot;
using reason8::LiveUnit;
using reason8::PolicyInputs;
using reason8::PolicyNetwork;
using reason8::PreviousOrder;

namespace {

int failures = 0;

void Fail(const std::string& what)
{
	if (failures < 20) {
		std::fprintf(stderr, "test_policy: %s\n", what.c_str());
	}
	++failures;
}

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		Fail("test_policy.cpp:" + std::to_string(line) + ": " + what);
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

/* The encoding of the live entities, against values worked out by hand from
 * reason8.policy.samples and reason8.context.entities. */
void TestLiveEntities()
{
	namespace policy = reason8::policy;
	// halves and offsets as NumPy stores them
	EXPECT(policy::ToHalf(9.019176f) == 9.015625f);
	EXPECT(policy::ToHalf(0.1f) == 0.0999755859375f);
	EXPECT(policy::ToHalf(70000.f) == std::numeric_limits<float>::infinity());
	EXPECT(policy::Offset(2.5) == 2 && policy::Offset(3.5) == 4 && policy::Offset(-40000.0) == -32000);

	// a unit that moves is where it was last seen, with that snapshot's health
	reason8::SeenPlaces seen;
	seen.Snapshot(7, 150, 100.f, 200.f, 80, 100);
	seen.Line(7, 200, 110.f, 210.f);  // an idle line: a place, no health
	LiveUnit moving;
	moving.id = 7;
	moving.moves = true;
	moving.x = 500.f;
	reason8::PlaceAsSeen(moving, 299, seen.Find(7));
	EXPECT(moving.x == 110.f && moving.z == 210.f && moving.ageFrames == 99 && moving.health == 80);
	// a finished structure stands where it is, its health unknown
	LiveUnit structure;
	structure.x = 64.f;
	structure.health = 50;
	reason8::PlaceAsSeen(structure, 299, nullptr);
	EXPECT(structure.x == 64.f && structure.health == policy::HEALTH_UNKNOWN && structure.ageFrames == 0);
	// one being built and not in a snapshot yet is at 0, its health unknown
	LiveUnit frame;
	frame.finished = false;
	frame.build = 70;
	reason8::PlaceAsSeen(frame, 299, nullptr);
	EXPECT(frame.build == 0 && frame.health == policy::HEALTH_UNKNOWN);
	// for a model of state format 8 a later position line gives the place and the
	// health; a model of format 7 sees the same unit as before
	seen.Position(7, 270, 130.f, 230.f, 60);
	moving.x = 500.f;
	reason8::PlaceAsSeen(moving, 299, seen.Find(7), true);
	EXPECT(moving.x == 130.f && moving.z == 230.f && moving.ageFrames == 29 && moving.health == 60);
	reason8::PlaceAsSeen(moving, 299, seen.Find(7));
	EXPECT(moving.x == 110.f && moving.z == 210.f && moving.ageFrames == 99 && moving.health == 80);
	// a later unit line gives the place again, the position line still the health
	seen.Line(7, 280, 140.f, 240.f);
	reason8::PlaceAsSeen(moving, 299, seen.Find(7), true);
	EXPECT(moving.x == 140.f && moving.ageFrames == 19 && moving.health == 60);
	// a unit first seen in a position line
	seen.Position(8, 270, 10.f, 20.f, 90);
	LiveUnit arrived;
	arrived.moves = true;
	arrived.x = 500.f;
	reason8::PlaceAsSeen(arrived, 299, seen.Find(8), true);
	EXPECT(arrived.x == 10.f && arrived.ageFrames == 29 && arrived.health == 90);
	arrived.x = 500.f;
	reason8::PlaceAsSeen(arrived, 299, seen.Find(8));
	EXPECT(arrived.x == 500.f && arrived.ageFrames == 0 && arrived.health == policy::HEALTH_UNKNOWN);
	// a finished structure has the health of its last health line, for a model of
	// format 8 only; before its first, what the game says now, if it says
	reason8::PlaceAsSeen(structure, 299, nullptr, true, 37);
	EXPECT(structure.x == 64.f && structure.health == 37 && structure.ageFrames == 0);
	reason8::PlaceAsSeen(structure, 299, nullptr, false, 37);
	EXPECT(structure.health == policy::HEALTH_UNKNOWN);
	reason8::PlaceAsSeen(structure, 299, nullptr, true);
	EXPECT(structure.health == policy::HEALTH_UNKNOWN);
	seen.Snapshot(10, 150, 64.f, 64.f, 20, 95);  // while it was built: no health line
	reason8::PlaceAsSeen(structure, 299, seen.Find(10), true, 37);
	EXPECT(structure.health == 37);
	seen.Position(10, 270, 64.f, 64.f, 52);
	reason8::PlaceAsSeen(structure, 299, seen.Find(10), true, 37);
	EXPECT(structure.x == 64.f && structure.health == 52 && structure.ageFrames == 0);
	reason8::PlaceAsSeen(structure, 299, seen.Find(10), false, 37);
	EXPECT(structure.health == policy::HEALTH_UNKNOWN);
	// one being built keeps the snapshot's place and progress
	seen.Snapshot(9, 150, 30.f, 40.f, 20, 45);
	reason8::PlaceAsSeen(frame, 299, seen.Find(9), true, 99);
	EXPECT(frame.x == 30.f && frame.build == 45 && frame.health == 20 && frame.ageFrames == 149);
	seen.Retain(std::set<int>{});
	EXPECT(seen.Size() == 0);

	// the nearest first, ties in their order; slots and offsets around the builder
	std::vector<LiveUnit> units(3);
	units[0].id = 10;
	units[0].x = 300.f;
	units[1].id = 11;
	units[1].x = 100.4f;
	units[1].moves = true;
	units[2].id = 12;
	units[2].x = -100.4f;
	units[2].side = policy::ENEMY;
	units[2].inSight = false;
	std::vector<LiveFeature> features(1);
	features[0].id = 99;
	features[0].x = 10.f;
	features[0].metal = 0.1f;
	features[0].wreck = 3;
	std::vector<LiveSpot> spots(2);
	spots[0].index = 0;
	spots[0].x = 1000.f;
	spots[0].metal = 9.019176f;
	spots[1].index = 1;
	spots[1].x = 70.f;
	std::vector<reason8::Extractor> extractors = {
		{1000.f, 50.f, policy::SPOT_ENEMY}, {1010.f, 0.f, policy::SPOT_ALLY}, {75.f, 0.f, policy::SPOT_ENEMY}};
	reason8::MarkSpots(spots, extractors);
	EXPECT(spots[0].state == policy::SPOT_ALLY && spots[1].state == policy::SPOT_ENEMY);
	PolicyInputs inputs;
	EntitySlots slots;
	reason8::FillEntities(inputs, slots, 0.f, 0.f, units, features, spots);
	EXPECT(slots.units == 3 && slots.unitIds[0] == 11 && slots.unitIds[1] == 12 && slots.unitIds[2] == 10);
	EXPECT(inputs.unitsDx[0] == 100 && inputs.unitsDx[1] == -100 && inputs.unitsDx[2] == 300);
	EXPECT(inputs.unitsFlags[0] == (policy::UNIT_PRESENT | policy::UNIT_FINISHED | policy::UNIT_IN_SIGHT | policy::UNIT_MOVES));
	EXPECT(inputs.unitsFlags[1] == (policy::UNIT_PRESENT | policy::UNIT_FINISHED) && inputs.unitsBuild[1] == 100);
	EXPECT(inputs.unitsFlags[3] == 0 && inputs.unitsHealth[3] == policy::HEALTH_UNKNOWN && inputs.unitsTask[3] == -1);
	EXPECT(slots.TargetSlot(12, false) == 1 && slots.TargetSlot(99, true) == policy::MAX_UNITS);
	EXPECT(slots.TargetSlot(99, false) == -1 && slots.SpotSlot(1) == 1);
	EXPECT(inputs.featuresMetal[0] == 0.0999755859375f && inputs.featuresWreck[0] == 3 && inputs.featuresPresent[1] == 0);
	EXPECT(inputs.spotsMetal[0] == 9.015625f && inputs.spotsState[1] == policy::SPOT_ENEMY && inputs.spotsState[2] == -1);
}

double Seconds(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

template <typename Array>
void Fill(Array& array, const Json::Value& values)
{
	for (Json::ArrayIndex index = 0; index < values.size() && index < array.size(); ++index) {
		array[index] = static_cast<typename Array::value_type>(values[index].asDouble());
	}
}

PolicyInputs ReadInputs(const Json::Value& values)
{
	PolicyInputs inputs;
	for (const Json::Value& value : values["numeric"]) {
		inputs.numeric.push_back(value.asFloat());  // stored as the samples store them
	}
	for (const Json::Value& value : values["categorical"]) {
		inputs.categorical.push_back(value.asInt());
	}
	Fill(inputs.unitsType, values["units_type"]);
	Fill(inputs.unitsSide, values["units_side"]);
	Fill(inputs.unitsTask, values["units_task"]);
	Fill(inputs.unitsDx, values["units_dx"]);
	Fill(inputs.unitsDz, values["units_dz"]);
	Fill(inputs.unitsHealth, values["units_health"]);
	Fill(inputs.unitsBuild, values["units_build"]);
	Fill(inputs.unitsAge, values["units_age"]);
	Fill(inputs.unitsFlags, values["units_flags"]);
	Fill(inputs.featuresDx, values["features_dx"]);
	Fill(inputs.featuresDz, values["features_dz"]);
	Fill(inputs.featuresMetal, values["features_metal"]);
	Fill(inputs.featuresEnergy, values["features_energy"]);
	Fill(inputs.featuresWreck, values["features_wreck"]);
	Fill(inputs.featuresPresent, values["features_present"]);
	Fill(inputs.spotsDx, values["spots_dx"]);
	Fill(inputs.spotsDz, values["spots_dz"]);
	Fill(inputs.spotsMetal, values["spots_metal"]);
	Fill(inputs.spotsState, values["spots_state"]);
	for (const Json::Value& value : values["queue_what"]) {
		inputs.queueWhat.push_back(value.asInt());
	}
	for (const Json::Value& value : values["queue_units"]) {
		inputs.queueUnits.push_back(value.asInt());
	}
	inputs.factoryRepeat = values["factory_repeat"].asInt() != 0;
	inputs.factorySince = values.get("factory_since", -1.0).asFloat();
	return inputs;
}

void Compare(const std::string& what, const std::vector<float>& found, const Json::Value& expected, double tolerance)
{
	if (found.size() != expected.size()) {
		Fail(what + ": " + std::to_string(found.size()) + " values, expected " + std::to_string(expected.size()));
		return;
	}
	for (Json::ArrayIndex index = 0; index < expected.size(); ++index) {
		const double wanted = expected[index].asDouble();
		if (std::fabs(found[index] - wanted) > tolerance * std::max(1.0, std::fabs(wanted))) {
			Fail(what + "[" + std::to_string(index) + "]: " + std::to_string(found[index]) + ", expected "
				+ std::to_string(wanted));
			return;
		}
	}
}

/* Every head of one order, compared with the vectors' `order`; the order it
 * makes the previous one of the next. */
PreviousOrder CheckOrder(const PolicyNetwork& network, const PolicyNetwork::Encoded& encoded, int position,
	const PreviousOrder& previous, const Json::Value& order, double tolerance, const std::string& where)
{
	const std::vector<float> state = network.Order(encoded, position, previous);
	Compare(where + " what", network.What(state), order["what"], tolerance);
	const int answer = order["answer"].asInt();
	const std::vector<float> given = network.Given(state, answer);
	Compare(where + " stop", {network.Stop(given)}, order["stop"], tolerance);
	Compare(where + " facing", network.Facing(given), order["facing"], tolerance);
	Compare(where + " target", network.Targets(encoded, given, previous), order["target"], tolerance);
	Compare(where + " spot", network.Spots(encoded, given), order["spot"], tolerance);
	Compare(where + " anchors", network.Anchors(encoded, given, previous.hasPlace), order["anchors"], tolerance);
	Compare(where + " cell", network.Cells(encoded, given, order["anchor"].asInt()), order["cell"], tolerance);
	if (order.isMember("quantity") != network.HasFactoryQueue()) {
		Fail(where + ": the vectors and the file disagree on the factory queue's heads");
	} else if (network.HasFactoryQueue()) {
		Compare(where + " quantity", network.Quantity(given), order["quantity"], tolerance);
		Compare(where + " repeat", {network.Repeat(given)}, order["repeat"], tolerance);
	}
	PreviousOrder next;
	next.answer = answer;
	next.dx = static_cast<std::int16_t>(order["dx"].asInt());
	next.dz = static_cast<std::int16_t>(order["dz"].asInt());
	next.hasPlace = order["has_place"].asInt() != 0;
	return next;
}

}  // namespace

/* The policy file at `path` with its header changed by `change`, as bytes. */
std::vector<char> Changed(const std::string& path, const std::function<void(Json::Value&)>& change)
{
	std::ifstream file(path, std::ios::binary);
	std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	std::uint32_t length = 0;
	for (int byte = 3; byte >= 0; --byte) {
		length = (length << 8) | static_cast<unsigned char>(bytes[8 + byte]);
	}
	Json::Value header;
	Json::CharReaderBuilder reader;
	std::string errors;
	std::istringstream text(std::string(bytes.data() + 12, length));
	Json::parseFromStream(reader, text, &header, &errors);
	change(header);
	Json::StreamWriterBuilder writer;
	writer["indentation"] = "";
	const std::string written = Json::writeString(writer, header);
	std::vector<char> result(bytes.begin(), bytes.begin() + 8);
	const std::uint32_t size = static_cast<std::uint32_t>(written.size());
	for (int byte = 0; byte < 4; ++byte) {
		result.push_back(static_cast<char>((size >> (8 * byte)) & 0xff));
	}
	result.insert(result.end(), written.begin(), written.end());
	result.insert(result.end(), bytes.begin() + 12 + length, bytes.end());
	return result;
}

Json::Value& TensorNamed(Json::Value& header, const std::string& tensorName)
{
	for (Json::Value& tensor : header["tensors"]) {
		if (tensor["name"].asString() == tensorName) {
			return tensor;
		}
	}
	static Json::Value none;
	return none;
}

/* A complete policy file whose header is wrong in one way is refused when it
 * is loaded, not read outside its numbers when it decides. */
void TestMalformedFiles(const std::string& path)
{
	std::string error;
	EXPECT(PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error) != nullptr);
	const std::vector<std::pair<std::string, std::function<void(Json::Value&)>>> changes = {
		{"a tensor left out", [](Json::Value& header) {
			Json::Value kept(Json::arrayValue);
			for (const Json::Value& tensor : header["tensors"]) {
				if (tensor["name"].asString() != "entities.side.weight") {
					kept.append(tensor);
				}
			}
			header["tensors"] = kept;
		}},
		{"a weight as wide as another input", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "vector.weight")["shape"];
			std::swap(shape[0], shape[1]);  // as many numbers, read the wrong way
		}},
		{"a bias shorter than its weight", [](Json::Value& header) {
			TensorNamed(header, "torso.0.bias")["shape"][0] = 3;
		}},
		{"an answer embedding without the first order's row", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "answer.weight")["shape"];
			shape[0] = shape[0].asInt() - 1;
		}},
		{"a unit type embedding without the radar blip's row", [](Json::Value& header) {
			// a radar blip that is no unit type of the file takes the row after them:
			// an embedding with a row for each unit type but not that one is refused
			header["inputs"]["radar_blip"] = "<not a unit type>";
			TensorNamed(header, "entities.unit_type.weight")["shape"][0] = header["inputs"]["unit_types"].size();
		}},
		{"too few positions", [](Json::Value& header) {
			TensorNamed(header, "position.weight")["shape"][0] = 15;
		}},
		{"no answers", [](Json::Value& header) { header["inputs"]["answers"] = Json::Value(Json::arrayValue); }},
		{"a shape whose size overflows", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "cell.2.weight")["shape"];
			shape[0] = Json::Value::UInt64(1) << 32;
			shape[1] = Json::Value::UInt64(1) << 32;
		}},
		{"a third dimension", [](Json::Value& header) { TensorNamed(header, "stop.weight")["shape"].append(1); }},
		{"a factory queue of other buckets than its heads", [](Json::Value& header) {
			header["factory_queue"]["units"].append(100);
		}},
		{"a factory queue bucket of no unit", [](Json::Value& header) { header["factory_queue"]["units"][0] = 0; }},
		{"a factory queue bucket of too many units", [](Json::Value& header) {
			header["factory_queue"]["units"][0] = 1000000000;
		}},
		{"factory visits of other slots than the shape's", [](Json::Value& header) {
			header["factory_visits"]["queue_slots"] = 3;
		}},
		{"a remove class too many", [](Json::Value& header) { header["factory_visits"]["remove_units"].append(5); }},
		{"a remove class of too many units", [](Json::Value& header) {
			header["factory_visits"]["remove_units"][1] = 1000000;
		}},
		{"no poll frames", [](Json::Value& header) { header["factory_visits"]["poll_frames"] = 0; }},
		{"polls days apart", [](Json::Value& header) { header["factory_visits"]["poll_frames"] = 30 * 86400; }},
		{"a queue slot embedding without every slot's row", [](Json::Value& header) {
			TensorNamed(header, "queue_slot.weight")["shape"][0] = 7;
		}},
		{"a quantity head of other buckets", [](Json::Value& header) {
			header["shape"]["quantities"] = header["shape"]["quantities"].asInt() + 1;
			header["factory_queue"]["units"].append(100);
		}},
	};
	for (const auto& [what, change] : changes) {
		error.clear();
		const bool refused = PolicyNetwork::FromBytes(Changed(path, change), error) == nullptr;
		Expect(refused && !error.empty(), "a policy file with " + what + " is refused", __LINE__);
	}
	// a file without the factory queue's heads is read as before
	error.clear();
	const auto withoutQueue = PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) {
		header["shape"]["quantities"] = 0;
		header.removeMember("factory_queue");
	}), error);
	EXPECT(withoutQueue != nullptr && !withoutQueue->HasFactoryQueue());
	const auto withQueue = PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(withQueue != nullptr && withQueue->HasFactoryQueue() && withQueue->QueueUnits() == std::vector<int>({1, 5, 20}));
	// a file without the factory visits' heads is read as before, its torso
	// without the queue (the vectors' tensors are then the wrong width: refused)
	error.clear();
	const auto withVisits = PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(withVisits != nullptr && withVisits->HasFactoryVisits() && withVisits->QueueSlots() == 8
		&& withVisits->PollFrames() == 300 && withVisits->RemoveUnits().size() == 10
		&& withVisits->RemoveUnits().back() == PolicyNetwork::REMOVE_EVERY);
	error.clear();
	const auto withoutVisits = PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) {
		header["shape"]["queue_slots"] = 0;
		header.removeMember("factory_visits");
	}), error);
	EXPECT(withoutVisits == nullptr && error.find("torso.0") != std::string::npos);
	// a file says which state format its entities are of; one that does not is of format 7
	error.clear();
	const auto plain = PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(plain != nullptr && plain->StateFormat() == 7 && !plain->EachSecond());
	const auto eachSecond =
		PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = 8; }), error);
	EXPECT(eachSecond != nullptr && eachSecond->StateFormat() == 8 && eachSecond->EachSecond());
	error.clear();
	const auto later =
		PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = 9; }), error);
	EXPECT(later == nullptr && !error.empty());
	error.clear();
	const auto text =
		PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = "eight"; }), error);
	EXPECT(text == nullptr && !error.empty());
}

int main(int argc, char** argv)
{
	if (argc != 2) {
		std::fprintf(stderr, "usage: test_policy <vectors.json>\n");
		return 2;
	}
	TestLiveEntities();
	const std::string vectorsPath = argv[1];
	std::ifstream file(vectorsPath, std::ios::binary);
	Json::CharReaderBuilder builder;
	Json::Value vectors;
	std::string errors;
	if (!Json::parseFromStream(builder, file, &vectors, &errors)) {
		std::fprintf(stderr, "test_policy: cannot read %s: %s\n", vectorsPath.c_str(), errors.c_str());
		return 2;
	}
	const std::size_t slash = vectorsPath.find_last_of("/\\");
	const std::string folder = slash == std::string::npos ? "." : vectorsPath.substr(0, slash);
	const std::string path = folder + "/" + vectors["model_file"].asString();
	std::string error;
	const auto loadStart = std::chrono::steady_clock::now();
	const std::shared_ptr<const PolicyNetwork> network = PolicyNetwork::Load(path, error);
	const double loadSeconds = Seconds(loadStart);
	if (!network) {
		std::fprintf(stderr, "test_policy: %s\n", error.c_str());
		return 1;
	}
	TestMalformedFiles(path);
	const double tolerance = vectors["tolerance"].asDouble();
	const Json::Value& decisions = vectors["decisions"];
	int orders = 0;
	for (Json::ArrayIndex number = 0; number < decisions.size(); ++number) {
		const PolicyInputs inputs = ReadInputs(decisions[number]["inputs"]);
		const PolicyNetwork::Encoded encoded = network->Encode(inputs);
		const Json::Value& decision = decisions[number];
		if (decision.isMember("act") != network->HasFactoryVisits()) {
			Fail("decision " + std::to_string(number) + ": the vectors and the file disagree on the factory visits' heads");
		} else if (network->HasFactoryVisits()) {
			const std::string where = "decision " + std::to_string(number);
			Compare(where + " act", {network->Act(encoded)}, decision["act"], tolerance);
			Compare(where + " adds", {network->Adds(encoded)}, decision["adds"], tolerance);
			Compare(where + " visit_repeat", {network->VisitRepeat(encoded)}, decision["visit_repeat"], tolerance);
			Compare(where + " remove", network->Remove(encoded), decision["remove"], tolerance);
		}
		PreviousOrder previous;
		const Json::Value& given = decisions[number]["orders"];
		for (Json::ArrayIndex position = 0; position < given.size(); ++position) {
			const std::string where = "decision " + std::to_string(number) + ", order " + std::to_string(position);
			previous = CheckOrder(*network, encoded, static_cast<int>(position), previous, given[position], tolerance, where);
			++orders;
		}
	}

	// what a decision takes: the inputs encoded and one order with every head
	const int rounds = std::max(20, static_cast<int>(400 / std::max<Json::ArrayIndex>(decisions.size(), 1)));
	std::vector<PolicyInputs> all;
	for (const Json::Value& decision : decisions) {
		all.push_back(ReadInputs(decision["inputs"]));
	}
	float sink = 0.f;
	const auto timeStart = std::chrono::steady_clock::now();
	for (int round = 0; round < rounds; ++round) {
		for (const PolicyInputs& inputs : all) {
			const PolicyNetwork::Encoded encoded = network->Encode(inputs);
			const std::vector<float> state = network->Order(encoded, 0, PreviousOrder());
			const std::vector<float> given = network->Given(state, 0);
			sink += network->What(state)[0] + network->Stop(given) + network->Facing(given)[0]
				+ network->Targets(encoded, given, PreviousOrder())[0] + network->Spots(encoded, given)[0]
				+ network->Anchors(encoded, given, false)[0] + network->Cells(encoded, given, 0)[0];
		}
	}
	const double milliseconds = 1000.0 * Seconds(timeStart) / (rounds * std::max<std::size_t>(all.size(), 1));
	std::printf("test_policy: %s: %zu weights, %.2f MB; loaded in %.3f s; %.3f ms per decision%s\n",
		network->Name().c_str(), network->Weights(), network->Bytes() / 1e6, loadSeconds, milliseconds,
		sink == 12345.f ? "!" : "");
	if (failures > 0) {
		std::fprintf(stderr, "test_policy: %d of the checks of %d orders failed\n", failures, orders);
		return 1;
	}
	std::printf("test_policy: all %d orders of %u decisions of %s reproduced\n", orders, decisions.size(),
		network->Name().c_str());
	return 0;
}
