/* Tests of ArmyModel.h against the test vectors of the army model
 * (tests/models/army_vectors.json, docs/reference/army-model-file.md): for
 * every decision, the logits of every head as PyTorch computed them, given
 * the answer and the units the vectors name. ai/native/build.sh compiles and
 * runs it before it builds the library, with BARb's jsoncpp:
 *
 *   g++ -std=c++20 -O2 -I ai/native -I <BARb>/src/lib ai/native/test_army.cpp \
 *       <BARb>/src/lib/json/jsoncpp.cpp -o test_army
 *   ./test_army tests/models/army_vectors.json
 *
 * The vectors name the model file, read from their folder. The test also
 * checks that malformed files are refused at load, and reports what loading
 * the file and deciding take: a decision is the encoding of its inputs and
 * every head once, the cells around one anchor.
 *
 * GPL-2.0-or-later. */

#include "ArmyModel.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using reason8::ArmyInputs;
using reason8::ArmyNetwork;
namespace army = reason8::army;

namespace {

int failures = 0;

void Fail(const std::string& what)
{
	if (failures < 20) {
		std::fprintf(stderr, "test_army: %s\n", what.c_str());
	}
	++failures;
}

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		Fail("test_army.cpp:" + std::to_string(line) + ": " + what);
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

double Seconds(std::chrono::steady_clock::time_point since)
{
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

template <typename Array>
int Fill(Array& to, const Json::Value& values)
{
	const int count = std::min<int>(static_cast<int>(values.size()), static_cast<int>(to.size()));
	for (int index = 0; index < count; ++index) {
		to[index] = static_cast<typename Array::value_type>(values[index].asInt());
	}
	return count;
}

ArmyInputs ReadInputs(const Json::Value& given)
{
	ArmyInputs inputs;
	inputs.threat.clear();
	for (const Json::Value& value : given["threat"]) {
		inputs.threat.push_back(value.asFloat());
	}
	inputs.frame = given["frame"].asInt();
	inputs.baseDx = static_cast<std::int16_t>(given["base_dx"].asInt());
	inputs.baseDz = static_cast<std::int16_t>(given["base_dz"].asInt());
	inputs.hasVector = given["vector_index"].asInt() >= 0;
	inputs.vectorAge = given["vector_age"].asFloat();
	for (const Json::Value& number : given["numeric"]) {
		inputs.numeric.push_back(number.asFloat());
	}
	for (const Json::Value& code : given["categorical"]) {
		inputs.categorical.push_back(code.asInt());
	}
	inputs.counts[army::GROUP_ARMY] = Fill(inputs.armyType, given["army_type"]);
	Fill(inputs.armyDx, given["army_dx"]);
	Fill(inputs.armyDz, given["army_dz"]);
	Fill(inputs.armyHealth, given["army_health"]);
	Fill(inputs.armyOrder, given["army_order"]);
	Fill(inputs.armyOrderDx, given["army_order_dx"]);
	Fill(inputs.armyOrderDz, given["army_order_dz"]);
	Fill(inputs.armyOrderAge, given["army_order_age"]);
	Fill(inputs.armyGroup, given["army_group"]);
	inputs.counts[army::GROUP_ENEMIES] = Fill(inputs.enemiesType, given["enemies_type"]);
	Fill(inputs.enemiesDx, given["enemies_dx"]);
	Fill(inputs.enemiesDz, given["enemies_dz"]);
	Fill(inputs.enemiesHealth, given["enemies_health"]);
	Fill(inputs.enemiesFlags, given["enemies_flags"]);
	inputs.counts[army::GROUP_HURT] = Fill(inputs.hurtClass, given["hurt_class"]);
	Fill(inputs.hurtDx, given["hurt_dx"]);
	Fill(inputs.hurtDz, given["hurt_dz"]);
	Fill(inputs.hurtAge, given["hurt_age"]);
	Fill(inputs.hurtFlags, given["hurt_flags"]);
	inputs.counts[army::GROUP_REMEMBERED] = Fill(inputs.rememberedType, given["remembered_type"]);
	Fill(inputs.rememberedDx, given["remembered_dx"]);
	Fill(inputs.rememberedDz, given["remembered_dz"]);
	Fill(inputs.rememberedAge, given["remembered_age"]);
	Fill(inputs.rememberedFlags, given["remembered_flags"]);
	inputs.counts[army::GROUP_ALLIES] = Fill(inputs.alliesType, given["allies_type"]);
	Fill(inputs.alliesDx, given["allies_dx"]);
	Fill(inputs.alliesDz, given["allies_dz"]);
	Fill(inputs.alliesHealth, given["allies_health"]);
	Fill(inputs.armyGiven, given["army_given"]);
	inputs.counts[army::GROUP_THREATS] = Fill(inputs.threatsDx, given["threats_dx"]);
	Fill(inputs.threatsDz, given["threats_dz"]);
	Fill(inputs.threatsKinds, given["threats_kinds"]);
	Fill(inputs.threatsAnswered, given["threats_answered"]);
	const char* const numbers[army::THREAT_NUMBERS] = {"members", "since_threat_s", "events_known", "since_last_event_s",
		"enemy_metal", "enemy_units", "enemy_radar", "own_army_units", "own_army_metal"};
	for (int number = 0; number < army::THREAT_NUMBERS; ++number) {
		const Json::Value& values = given[std::string("threats_") + numbers[number]];
		for (int slot = 0; slot < inputs.counts[army::GROUP_THREATS]; ++slot) {
			inputs.threatsNumbers[slot][number] = values[slot].asFloat();
		}
	}
	return inputs;
}

/* Whether `found` holds `expected` within `tolerance` of each value (at least of 1). */
void Compare(const std::vector<float>& found, const Json::Value& expected, double tolerance, const std::string& what)
{
	if (found.size() < expected.size()) {
		Fail(what + ": " + std::to_string(found.size()) + " logits, expected " + std::to_string(expected.size()));
		return;
	}
	for (Json::ArrayIndex index = 0; index < expected.size(); ++index) {
		const double want = expected[index].asDouble();
		const double got = found[index];
		if (std::fabs(got - want) > tolerance * std::max(1.0, std::fabs(want))) {
			Fail(what + "[" + std::to_string(index) + "]: " + std::to_string(got) + ", expected " + std::to_string(want));
			return;
		}
	}
}

void CheckDecision(const ArmyNetwork& network, const Json::Value& decision, double tolerance, const std::string& where)
{
	const ArmyInputs inputs = ReadInputs(decision["inputs"]);
	const ArmyNetwork::Encoded encoded = network.Encode(inputs);
	Compare(network.What(encoded), decision["what"], tolerance, where + ": what");
	std::vector<float> given = network.Given(encoded, decision["answer"].asInt());
	Compare(network.Threats(encoded, given, inputs), decision["threats"], tolerance, where + ": threats");
	given = network.GivenThreat(encoded, given, decision["threat"].asInt());
	const std::pair<float, float> threat = ArmyNetwork::ThreatPlace(inputs, decision["threat"].asInt());
	Compare(network.Units(encoded, given, inputs, threat), decision["units"], tolerance, where + ": units");
	std::array<bool, army::MAX_ARMY> chosen{};
	for (Json::ArrayIndex slot = 0; slot < decision["chosen"].size() && slot < chosen.size(); ++slot) {
		chosen[slot] = decision["chosen"][slot].asInt() != 0;
	}
	const ArmyNetwork::Placed placed = network.Where(encoded, given, inputs, chosen, threat);
	Compare(placed.anchorLogits, decision["anchors"], tolerance, where + ": anchors");
	const int anchor = decision["anchor"].asInt();
	const int best = static_cast<int>(std::max_element(placed.anchorLogits.begin(), placed.anchorLogits.end())
		- placed.anchorLogits.begin());
	Expect(best == anchor, where + ": the most likely anchor is " + std::to_string(anchor), __LINE__);
	Compare(network.Cells(placed, anchor), decision["cell"], tolerance, where + ": cell");
	Compare(network.Command(placed), decision["command"], tolerance, where + ": command");
}

/* The bytes of the file at `path` with its header changed by `change`. */
std::vector<char> Changed(const std::string& path, const std::function<void(Json::Value&)>& change)
{
	std::ifstream file(path, std::ios::binary);
	std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	std::uint32_t length = 0;
	for (int byte = 3; byte >= 0; --byte) {
		length = (length << 8) | static_cast<unsigned char>(bytes[8 + byte]);
	}
	Json::Value header;
	Json::CharReaderBuilder builder;
	std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
	std::string errors;
	reader->parse(bytes.data() + 12, bytes.data() + 12 + length, &header, &errors);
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

/* A complete file whose header is wrong in one way is refused when it is
 * loaded, not read outside its numbers when it decides; so is one cut short
 * or of another kind. */
void TestMalformedFiles(const std::string& path)
{
	std::string error;
	EXPECT(ArmyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error) != nullptr);
	const std::vector<std::pair<std::string, std::function<void(Json::Value&)>>> changes = {
		{"a tensor left out", [](Json::Value& header) {
			Json::Value kept(Json::arrayValue);
			for (const Json::Value& tensor : header["tensors"]) {
				if (tensor["name"].asString() != "anchor_keys.hurt.weight") {
					kept.append(tensor);
				}
			}
			header["tensors"] = kept;
		}},
		{"a weight as wide as another input", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "vector.weight")["shape"];
			std::swap(shape[0], shape[1]);
		}},
		{"a bias shorter than its weight", [](Json::Value& header) {
			TensorNamed(header, "torso.0.bias")["shape"][0] = 3;
		}},
		{"an entity network of the wrong width", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "encoders.networks.hurt.0.weight")["shape"];
			shape[1] = shape[1].asInt() - 1;
		}},
		{"a unit type embedding without the unknown type's row", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "encoders.unit_type.weight")["shape"];
			shape[0] = shape[0].asInt() - 1;
		}},
		{"a class for fewer unit types", [](Json::Value& header) {
			Json::Value& classes = header["inputs"]["type_class"];
			Json::Value removed;
			classes.removeIndex(classes.size() - 1, &removed);
		}},
		{"a group the shape leaves out", [](Json::Value& header) { header["shape"]["use_hurt"] = false; }},
		{"other sizes", [](Json::Value& header) { header["settings"]["limits"]["army"] = 32; }},
		{"other answers", [](Json::Value& header) { header["inputs"]["answers"][0] = "attack"; }},
		{"a shape whose size overflows", [](Json::Value& header) {
			Json::Value& shape = TensorNamed(header, "cell.2.weight")["shape"];
			shape[0] = Json::Value::UInt64(1) << 32;
			shape[1] = Json::Value::UInt64(1) << 32;
		}},
		{"a third dimension", [](Json::Value& header) { TensorNamed(header, "command.weight")["shape"].append(1); }},
		{"another format", [](Json::Value& header) { header["format"] = "reason8.neural-policy/1"; }},
		{"other moment features", [](Json::Value& header) {
			Json::Value removed;
			header["inputs"]["threat_features"].removeIndex(3, &removed);
		}},
		{"no network for the threats", [](Json::Value& header) {
			Json::Value kept(Json::arrayValue);
			for (const Json::Value& tensor : header["tensors"]) {
				if (tensor["name"].asString() != "threat_key.weight") {
					kept.append(tensor);
				}
			}
			header["tensors"] = kept;
		}},
	};
	for (const auto& [what, change] : changes) {
		error.clear();
		const bool refused = ArmyNetwork::FromBytes(Changed(path, change), error) == nullptr;
		Expect(refused && !error.empty(), "an army model file with " + what + " is refused", __LINE__);
	}
	// a file says which state format its entities are of; one that does not is of format 7
	error.clear();
	const auto plain = ArmyNetwork::FromBytes(Changed(path, [](Json::Value&) {}), error);
	EXPECT(plain != nullptr && plain->StateFormat() == 7 && !plain->EachSecond());
	const auto eachSecond =
		ArmyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = 8; }), error);
	EXPECT(eachSecond != nullptr && eachSecond->StateFormat() == 8 && eachSecond->EachSecond());
	error.clear();
	const auto later =
		ArmyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = 9; }), error);
	EXPECT(later == nullptr && !error.empty());
	error.clear();
	const auto text =
		ArmyNetwork::FromBytes(Changed(path, [](Json::Value& header) { header["settings"]["state_format"] = "eight"; }), error);
	EXPECT(text == nullptr && !error.empty());
	std::vector<char> bytes = Changed(path, [](Json::Value&) {});
	std::vector<char> shorter(bytes.begin(), bytes.end() - 4);
	error.clear();
	EXPECT(ArmyNetwork::FromBytes(shorter, error) == nullptr && !error.empty());
	std::vector<char> other = bytes;
	std::memcpy(other.data(), "R8POLICY", 8);
	error.clear();
	EXPECT(ArmyNetwork::FromBytes(other, error) == nullptr && !error.empty());
	error.clear();
	EXPECT(ArmyNetwork::FromBytes(std::vector<char>(5, 'x'), error) == nullptr && !error.empty());
	error.clear();
	EXPECT(ArmyNetwork::Load(path + ".missing", error) == nullptr && !error.empty());
}

void TestHelpers()
{
	EXPECT(army::CellOffset(0).first == -480.f && army::CellOffset(0).second == -480.f);
	EXPECT(army::CellOffset(army::CELLS - 1).first == 480.f);
	EXPECT(army::CellOffset(17).first == -416.f && army::CellOffset(17).second == -416.f);
	ArmyInputs inputs;
	inputs.SetMoment(1, 0, 2, 60.f);
	EXPECT(inputs.threat.size() == army::MOMENT_FEATURES);
	EXPECT(inputs.threat[0] == reason8::network::ToHalf(std::log1p(1.f)) && inputs.threat[1] == 0.f);
	inputs.armyOrder[0] = 0;
	inputs.armyOrderDx[0] = 0;
	inputs.armyOrderDz[0] = 0;
	EXPECT(!ArmyNetwork::OrderHasPlace(inputs, 0));
	inputs.armyOrderDz[0] = 5;
	EXPECT(ArmyNetwork::OrderHasPlace(inputs, 0));
	inputs.armyOrder[0] = -1;
	EXPECT(!ArmyNetwork::OrderHasPlace(inputs, 0));
}

/* Checks the vectors at `vectorsPath`; 0 when they all hold. */
int CheckVectors(const std::string& vectorsPath)
{
	std::ifstream file(vectorsPath, std::ios::binary);
	Json::CharReaderBuilder builder;
	Json::Value vectors;
	std::string errors;
	if (!Json::parseFromStream(builder, file, &vectors, &errors)) {
		std::fprintf(stderr, "test_army: cannot read %s: %s\n", vectorsPath.c_str(), errors.c_str());
		return 2;
	}
	const std::size_t slash = vectorsPath.find_last_of("/\\");
	const std::string folder = slash == std::string::npos ? "." : vectorsPath.substr(0, slash);
	const std::string path = folder + "/" + vectors["model_file"].asString();
	std::string error;
	const auto loadStart = std::chrono::steady_clock::now();
	const std::shared_ptr<const ArmyNetwork> network = ArmyNetwork::Load(path, error);
	const double loadSeconds = Seconds(loadStart);
	if (!network) {
		std::fprintf(stderr, "test_army: %s\n", error.c_str());
		return 1;
	}
	TestMalformedFiles(path);
	const double tolerance = vectors["tolerance"].asDouble();
	const Json::Value& decisions = vectors["decisions"];
	for (Json::ArrayIndex number = 0; number < decisions.size(); ++number) {
		CheckDecision(*network, decisions[number], tolerance, "decision " + std::to_string(number));
	}

	// what a decision takes: the inputs encoded and every head once
	const int rounds = std::max(20, static_cast<int>(400 / std::max<Json::ArrayIndex>(decisions.size(), 1)));
	std::vector<ArmyInputs> all;
	for (const Json::Value& decision : decisions) {
		all.push_back(ReadInputs(decision["inputs"]));
	}
	float sink = 0.f;
	const auto timeStart = std::chrono::steady_clock::now();
	for (int round = 0; round < rounds; ++round) {
		for (const ArmyInputs& inputs : all) {
			const ArmyNetwork::Encoded encoded = network->Encode(inputs);
			std::vector<float> given = network->Given(encoded, army::SEND);
			const std::vector<float> threats = network->Threats(encoded, given, inputs);
			const int best = static_cast<int>(std::max_element(threats.begin(), threats.end()) - threats.begin());
			given = network->GivenThreat(encoded, given, best);
			const std::pair<float, float> threat = ArmyNetwork::ThreatPlace(inputs, best);
			const std::vector<float> units = network->Units(encoded, given, inputs, threat);
			std::array<bool, army::MAX_ARMY> chosen{};
			for (int slot = 0; slot < army::MAX_ARMY; ++slot) {
				chosen[slot] = units[slot] > 0.f && slot < inputs.counts[army::GROUP_ARMY];
			}
			const ArmyNetwork::Placed placed = network->Where(encoded, given, inputs, chosen, threat);
			sink += network->What(encoded)[0] + network->Cells(placed, 0)[0] + network->Command(placed)[0];
		}
	}
	const double milliseconds = 1000.0 * Seconds(timeStart) / (rounds * std::max<std::size_t>(all.size(), 1));
	std::printf("test_army: %s: %zu weights, %.2f MB; loaded in %.3f s; %.3f ms per decision%s\n",
		network->Name().c_str(), network->Weights(), network->Bytes() / 1e6, loadSeconds, milliseconds,
		sink == 12345.f ? "!" : "");
	if (failures > 0) {
		std::fprintf(stderr, "test_army: %d checks of %u decisions failed\n", failures, decisions.size());
		return 1;
	}
	std::printf("test_army: all %u decisions of %s reproduced\n", decisions.size(), network->Name().c_str());
	return 0;
}

}  // namespace

int main(int argc, char** argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "usage: test_army <vectors.json>...\n");
		return 2;
	}
	TestHelpers();
	int result = 0;
	for (int file = 1; file < argc; ++file) {
		result = std::max(result, CheckVectors(argv[file]));
	}
	return result;
}
