/* Tests of Policy.h against the test vectors of the neural policy
 * (tests/models/policy_vectors.json, policy_attention_vectors.json of a
 * network whose entities attend to each other, and policy_factory_vectors.json
 * of one that answers about a factory's queue; docs/reference/policy-file.md): for
 * every decision and every order of it, the logits of every head as PyTorch
 * computed them; and of the encoding of the live entities (LiveEntities.h)
 * as reason8.policy.samples encodes them. ai/native/build.sh compiles and
 * runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_policy.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_policy
 *   ./test_policy tests/models/policy_vectors.json tests/models/policy_attention_vectors.json \
 *       tests/models/policy_factory_vectors.json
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
#include <optional>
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

void TestFeatureEligibility()
{
	std::vector<LiveFeature> features;
	LiveFeature object;
	object.id = 7;
	reason8::FeatureContents{0.f, 0.f, true}.AppendIfEligible(features, object, 1.f);
	reason8::FeatureContents{10.f, 0.f, false}.AppendIfEligible(features, object, 1.f);
	EXPECT(features.empty());

	reason8::FeatureContents{0.f, 20.f, true}.AppendIfEligible(features, object, 0.25f);
	object.id = 8;
	object.wreck = 3;
	reason8::FeatureContents{10.f, 0.f, true}.AppendIfEligible(features, object, 0.f);
	object.id = 9;
	reason8::FeatureContents{0.5f, 0.f, true}.AppendIfEligible(features, object, 0.25f);
	EXPECT(features.size() == 3);
	EXPECT(features.at(0).id == 7 && features.at(0).energy == 5.f);
	EXPECT(features.at(1).id == 8 && features.at(1).metal == 0.f && features.at(1).wreck == 3);
	EXPECT(features.at(2).id == 9 && features.at(2).metal == 0.125f);
}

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
	// an enemy that came into sight since its last written place is where it did, until
	// the next; one the team has had in sight for longer is where it was written
	reason8::SightEntries entries;
	entries.Enter(8, 285, 30.f, 40.f);
	arrived.id = 8;
	const auto placed = [&](const reason8::SeenPlaces::Seen* written) {
		arrived.x = 500.f;
		arrived.z = 600.f;
		entries.Place(arrived, written);
		return arrived.x == 30.f && arrived.z == 40.f;
	};
	EXPECT(placed(nullptr) && placed(seen.Find(8)));
	seen.Position(8, 285, 11.f, 21.f, 90);
	EXPECT(!placed(seen.Find(8)) && arrived.x == 500.f);
	entries.Enter(8, 290, 30.f, 40.f);
	EXPECT(placed(seen.Find(8)));
	seen.Line(8, 291, 12.f, 22.f);
	EXPECT(!placed(seen.Find(8)));
	entries.Forget(8);
	EXPECT(!placed(nullptr));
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

/* An answer about a factory's queue: there exactly where the vectors have it. */
void CompareFactoryAnswer(const std::string& what, const std::optional<float>& found, const Json::Value& expected,
	double tolerance)
{
	Expect(found.has_value() == !expected.isNull(), what + " is there only in a file that has it", __LINE__);
	if (found.has_value() && !expected.isNull()) {
		Compare(what, {*found}, expected, tolerance);
	}
}

/* Every head of one order, compared with the vectors' `order`; the order it
 * makes the previous one of the next. */
PreviousOrder CheckOrder(const PolicyNetwork& network, const PolicyNetwork::Encoded& encoded, int position,
	const PreviousOrder& previous, const Json::Value& order, double tolerance, const std::string& where)
{
	const PolicyNetwork::OrderEvaluation orderEvaluation = network.EvaluateOrder(encoded, position, previous);
	Compare(where + " what", orderEvaluation.what, order["what"], tolerance);
	const int answer = order["answer"].asInt();
	const PolicyNetwork::HeadsEvaluation heads = network.EvaluateHeads(encoded, orderEvaluation.state, answer, previous);
	Compare(where + " stop", {heads.stop}, order["stop"], tolerance);
	Compare(where + " facing", heads.facing, order["facing"], tolerance);
	Compare(where + " target", heads.targets, order["target"], tolerance);
	Compare(where + " spot", heads.spots, order["spot"], tolerance);
	Compare(where + " anchors", heads.anchors, order["anchors"], tolerance);
	Compare(where + " cell", network.Cells(encoded, heads.given, order["anchor"].asInt()), order["cell"], tolerance);
	CompareFactoryAnswer(where + " repeat", heads.repeat, order["repeat"], tolerance);
	CompareFactoryAnswer(where + " replace", heads.replace, order["replace"], tolerance);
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

/* A complete ONNX policy bundle whose header is wrong in one way is refused
 * when it is loaded. */
void TestMalformedFiles(const std::string& path)
{
	std::string error;
	const auto valid = PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(valid != nullptr);
	const std::vector<std::pair<std::string, std::function<void(Json::Value&)>>> changes = {
		{"wrong format", [](Json::Value& header) { header["format"] = "reason8.neural-policy-onnx/99"; }},
		{"a missing subgraph", [](Json::Value& header) { header["models"].removeMember("heads"); }},
		{"a subgraph outside the file", [](Json::Value& header) { header["models"]["encode"]["size"] = 999999999; }},
		{"zero-length subgraph", [](Json::Value& header) { header["models"]["cell"]["size"] = 0; }},
		{"wrong payload byte count", [](Json::Value& header) { header["model_bytes"] = 1; }},
		{"no answers", [](Json::Value& header) { header["inputs"]["answers"] = Json::Value(Json::arrayValue); }},
		{"unsupported state format", [](Json::Value& header) { header["settings"]["state_format"] = 9; }},
		{"non-integer state format", [](Json::Value& header) { header["settings"]["state_format"] = "eight"; }},
	};
	for (const auto& [what, change] : changes) {
		error.clear();
		const bool refused = PolicyNetwork::FromBytes(Changed(path, change), error) == nullptr;
		Expect(refused && !error.empty(), "a policy file with " + what + " is refused", __LINE__);
	}
	error.clear();
	const auto plain = PolicyNetwork::FromBytes(
		Changed(path, [](Json::Value& header) { header["settings"].removeMember("state_format"); }), error);
	EXPECT(plain != nullptr && plain->StateFormat() == 7 && !plain->EachSecond());
	const auto eachSecond = PolicyNetwork::FromBytes(
		Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = 8; }), error);
	EXPECT(eachSecond != nullptr && eachSecond->StateFormat() == 8 && eachSecond->EachSecond());
	// it would leave a factory building the same units for the rest of the game
	error.clear();
	const auto neverLooksAgain = PolicyNetwork::FromBytes(Changed(path, [](Json::Value& header) {
		header["shape"]["factory_repeat"] = true;
		header["shape"]["factory_change"] = false;
	}), error);
	EXPECT(neverLooksAgain == nullptr && error.find("factory_change") != std::string::npos);
	if (plain == nullptr || plain->AttentionLayers() == 0) {
		return;
	}
	const std::vector<std::pair<std::string, std::function<void(Json::Value&)>>> attentionChanges = {
		{"heads that do not split an entity", [](Json::Value& header) { header["shape"]["attention_heads"] = 3; }},
		{"no heads", [](Json::Value& header) { header["shape"]["attention_heads"] = 0; }},
		{"every entity attending", [](Json::Value& header) { header["shape"].removeMember("attention_nearest"); }},
		{"as many attending as there are entities",
			[](Json::Value& header) { header["shape"]["attention_nearest"] = reason8::policy::ENTITIES; }},
	};
	for (const auto& [what, change] : attentionChanges) {
		error.clear();
		const bool refused = PolicyNetwork::FromBytes(Changed(path, change), error) == nullptr;
		Expect(refused && !error.empty(), "a policy file with " + what + " is refused", __LINE__);
	}
}

/* A policy file whose format, shape and graphs do not agree on the answers about a
 * factory's queue is refused: a lost answer would look like a bad policy. */
void TestFactoryAnswersAgree(const std::string& path)
{
	std::string error;
	const auto valid = PolicyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(valid != nullptr);
	if (valid == nullptr) {
		return;
	}
	const bool answersQueues = valid->AnswersChange() || valid->AnswersReplace() || valid->AnswersRepeat();
	const std::vector<std::string> named = valid->QueueAnswers();
	EXPECT(named.empty() != answersQueues);
	EXPECT((std::ranges::find(named, "change") != named.end()) == valid->AnswersChange());
	for (const char* const answer : {"factory_change", "factory_replace", "factory_repeat"}) {
		error.clear();
		const auto changed = PolicyNetwork::FromBytes(Changed(path, [&](Json::Value& header) {
			header["shape"][answer] = !header["shape"].get(answer, false).asBool();
			header["format"] = reason8::POLICY_FACTORY_ONNX_FORMAT;
		}), error);
		Expect(changed == nullptr && error.find(answer) != std::string::npos,
			std::string("a policy file whose graphs and shape differ in ") + answer + " is refused", __LINE__);
	}
	error.clear();
	const auto otherFormat = PolicyNetwork::FromBytes(Changed(path, [&](Json::Value& header) {
		header["format"] = answersQueues ? reason8::POLICY_ONNX_FORMAT : reason8::POLICY_FACTORY_ONNX_FORMAT;
	}), error);
	Expect(otherFormat == nullptr && !error.empty(), "a policy file of the other format is refused", __LINE__);
}

/* Checks the policy of the vectors at `vectorsPath` against them, and reports
 * what loading it and deciding take; false when it cannot be read. */
bool CheckVectors(const std::string& vectorsPath)
{
	std::ifstream file(vectorsPath, std::ios::binary);
	Json::CharReaderBuilder builder;
	Json::Value vectors;
	std::string errors;
	if (!Json::parseFromStream(builder, file, &vectors, &errors)) {
		std::fprintf(stderr, "test_policy: cannot read %s: %s\n", vectorsPath.c_str(), errors.c_str());
		return false;
	}
	const std::size_t slash = vectorsPath.find_last_of("/\\");
	const std::string folder = slash == std::string::npos ? "." : vectorsPath.substr(0, slash);
	const std::string path = folder + "/" + vectors["model_file"].asString();
	std::string error;
	const auto loadStart = std::chrono::steady_clock::now();
	const std::shared_ptr<const PolicyNetwork> network = PolicyNetwork::Load(path, error);
	const double loadSeconds = Seconds(loadStart);
	if (!network) {
		std::fprintf(stderr, "test_policy: %s: %s\n", path.c_str(), error.c_str());
		return false;
	}
	TestMalformedFiles(path);
	TestFactoryAnswersAgree(path);
	// a policy says that it answers exactly where its file has the answer
	const Json::Value& decided = vectors["decisions"][0];
	EXPECT(network->AnswersChange() == decided.isMember("change"));
	EXPECT(network->AnswersRepeat() == decided["orders"][0].isMember("repeat"));
	EXPECT(network->AnswersReplace() == decided["orders"][0].isMember("replace"));
	const int failuresBefore = failures;
	const double tolerance = vectors["tolerance"].asDouble();
	const Json::Value& decisions = vectors["decisions"];
	int orders = 0;
	for (Json::ArrayIndex number = 0; number < decisions.size(); ++number) {
		const PolicyInputs inputs = ReadInputs(decisions[number]["inputs"]);
		const PolicyNetwork::Encoded encoded = network->Encode(inputs);
		CompareFactoryAnswer(network->Name() + ": decision " + std::to_string(number) + " change", encoded.change,
			decisions[number]["change"], tolerance);
		PreviousOrder previous;
		const Json::Value& given = decisions[number]["orders"];
		for (Json::ArrayIndex position = 0; position < given.size(); ++position) {
			const std::string where = network->Name() + ": decision " + std::to_string(number) + ", order "
				+ std::to_string(position);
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
			const PolicyNetwork::OrderEvaluation orderEvaluation = network->EvaluateOrder(encoded, 0, PreviousOrder());
			const PolicyNetwork::HeadsEvaluation heads = network->EvaluateHeads(
				encoded, orderEvaluation.state, 0, PreviousOrder());
			sink += orderEvaluation.what[0] + heads.stop + heads.facing[0] + heads.targets[0]
				+ heads.spots[0] + heads.anchors[0] + network->Cells(encoded, heads.given, 0)[0];
		}
	}
	const double milliseconds = 1000.0 * Seconds(timeStart) / (rounds * std::max<std::size_t>(all.size(), 1));
	std::printf("test_policy: %s: %zu weights, %.2f MB, %d layers of attention; loaded in %.3f s; "
		"%.3f ms per decision%s\n",
		network->Name().c_str(), network->Weights(), network->Bytes() / 1e6, network->AttentionLayers(),
		loadSeconds, milliseconds, sink == 12345.f ? "!" : "");
	if (failures == failuresBefore) {
		std::printf("test_policy: all %d orders of %u decisions of %s reproduced\n", orders, decisions.size(),
			network->Name().c_str());
	}
	return true;
}

int main(int argc, char** argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "usage: test_policy <vectors.json> ...\n");
		return 2;
	}
	TestFeatureEligibility();
	TestLiveEntities();
	for (int index = 1; index < argc; ++index) {
		if (!CheckVectors(argv[index])) {
			return 2;
		}
	}
	if (failures > 0) {
		std::fprintf(stderr, "test_policy: %d checks failed\n", failures);
		return 1;
	}
	return 0;
}
