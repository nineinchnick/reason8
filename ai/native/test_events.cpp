/* Tests of the event file (Events.h) without the engine. ai/native/build.sh
 * compiles and runs it before it builds the library, on Linux and, for the
 * Windows library, as a Windows program:
 *
 *   g++ -std=c++20 -I ai/native ai/native/test_events.cpp ai/native/Events.cpp -o test_events && ./test_events
 *
 * GPL-2.0-or-later. */

#include "AiOptions.h"
#include "Events.h"
#include "Sha256.h"
#include "TeamNews.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace events = reason8::events;
using events::Event;
using events::Kind;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& what, int line)
{
	if (!condition) {
		std::fprintf(stderr, "test_events.cpp:%d: %s\n", line, what.c_str());
		++failures;
	}
}

#define EXPECT(condition) Expect((condition), #condition, __LINE__)

std::filesystem::path Folder()
{
	// a name with a space and a letter outside ASCII, as a Windows user folder may have
	const std::u8string name = u8"reason8 events t\u00e9st";
	std::filesystem::path folder = std::filesystem::temp_directory_path() / std::filesystem::path(name);
	std::filesystem::remove_all(folder);
	std::filesystem::create_directories(folder);
	return folder;
}

std::string Utf8(const std::filesystem::path& path)
{
	const std::u8string text = path.u8string();
	return std::string(text.begin(), text.end());
}

std::string Contents(const std::filesystem::path& path)
{
	std::ifstream file(path, std::ios::binary);
	std::stringstream text;
	text << file.rdbuf();
	return text.str();
}

std::vector<std::string> Lines(const std::string& text)
{
	std::vector<std::string> lines;
	std::size_t start = 0;
	while (start < text.size()) {
		const std::size_t end = text.find('\n', start);
		if (end == std::string::npos) {
			lines.push_back(text.substr(start));
			break;
		}
		lines.push_back(text.substr(start, end - start));
		start = end + 1;
	}
	return lines;
}

void TestNumbers()
{
	EXPECT(events::Number(0.1) == "0.1");
	EXPECT(events::Number(0.1f) == "0.1");
	EXPECT(events::Number(1.0 / 3.0) == "0.3333333333333333");
	EXPECT(events::Number(1.f / 3.f) == "0.33333334");
	EXPECT(events::Number(-2.5) == "-2.5");
	EXPECT(events::Number(1e30) == "1e+30");
	EXPECT(events::Number(std::numeric_limits<double>::quiet_NaN()) == "null");
	EXPECT(events::Number(std::numeric_limits<float>::infinity()) == "null");
	// shortest text that reads back as the same value
	const double value = 1234.5678901234567;
	EXPECT(std::stod(events::Number(value)) == value);
}

void TestSha256()
{
	reason8::Sha256 empty;
	EXPECT(empty.Hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
	reason8::Sha256 abc;
	abc.Add("abc");
	EXPECT(abc.Hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
	reason8::Sha256 two;  // two blocks
	two.Add("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
	EXPECT(two.Hex() == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "model.bin";
	std::string text(200000, 'a');
	std::ofstream(path, std::ios::binary) << text;
	reason8::Sha256 whole;
	whole.Add(text);
	const reason8::FileHash hash = reason8::HashFile(Utf8(path));
	EXPECT(hash.bytes == 200000);
	EXPECT(hash.sha256 == whole.Hex());

	const std::filesystem::path emptyFile = folder / "empty.bin";
	std::ofstream(emptyFile, std::ios::binary);
	const reason8::FileHash emptyHash = reason8::HashFile(Utf8(emptyFile));
	EXPECT(emptyHash.bytes == 0);
	EXPECT(emptyHash.sha256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

	// Directories and missing paths fail instead of hashing as 0 bytes.
	const reason8::FileHash dirHash = reason8::HashFile(Utf8(folder));
	EXPECT(dirHash.bytes == -1 && dirHash.sha256.empty());
	const reason8::FileHash cachedDirHash = reason8::HashOf(Utf8(folder));
	EXPECT(cachedDirHash.bytes == -1 && cachedDirHash.sha256.empty());

	const std::filesystem::path lateFile = folder / "missing";
	const reason8::FileHash missing = reason8::HashFile(Utf8(lateFile));
	EXPECT(missing.bytes == -1 && missing.sha256.empty());
	// HashOf must not cache a failed read.
	const reason8::FileHash failedCached = reason8::HashOf(Utf8(lateFile));
	EXPECT(failedCached.bytes == -1 && failedCached.sha256.empty());
	std::ofstream(lateFile, std::ios::binary) << "abc";
	const reason8::FileHash retried = reason8::HashOf(Utf8(lateFile));
	EXPECT(retried.bytes == 3);
	EXPECT(retried.sha256 == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

	std::filesystem::remove_all(folder);
}

void TestAiOptions()
{
	bool valid = false;
	EXPECT(reason8::ParseOnOffOption(nullptr, true, valid) && valid);
	EXPECT(!reason8::ParseOnOffOption(nullptr, false, valid) && valid);
	EXPECT(reason8::ParseOnOffOption("", true, valid) && valid);
	EXPECT(!reason8::ParseOnOffOption("", false, valid) && valid);
	EXPECT(reason8::ParseOnOffOption("on", false, valid) && valid);
	EXPECT(!reason8::ParseOnOffOption("off", true, valid) && valid);
	EXPECT(reason8::ParseOnOffOption("yes", true, valid) && !valid);
	EXPECT(!reason8::ParseOnOffOption("true", false, valid) && !valid);
	EXPECT(reason8::ParseOnOffOption("OFF", true, valid) && !valid);
	EXPECT(!reason8::ParseOnOffOption(" on", false, valid) && !valid);
}

/* Malformed relay notices describe protocol, reason, and byte length without
 * copying or slicing raw user text, keeping JSONL output valid UTF-8 even when
 * a multibyte UTF-8 sequence crosses byte 120 or invalid raw bytes are present. */
void TestMalformedRelayNoticeUtf8()
{
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "relay.jsonl";
	EXPECT(events::OpenForTest(Utf8(path), 1 << 20));
	// Place a 4-byte UTF-8 character across byte 120 and append invalid raw bytes.
	std::string payload = "R8POINT1 1 nan 2 ";
	payload.append(119 - payload.size(), 'a');
	payload.append("\xF0\x9F\x9A\x80");
	payload.append("\xFF\xFE\x80", 3);
	const std::string text = reason8::news::DescribeMalformedRelay(
		payload, reason8::news::MalformedReason::INVALID_COORDINATES, true);
	{
		Event line(1, 2, 100, Kind::notice);
		line.Str("code", "marker_relay_malformed").Str("text", text);
	}
	events::CloseForTest();
	const std::string content = Contents(path);
	EXPECT(content.find("R8POINT1") != std::string::npos);
	EXPECT(content.find("invalid or out-of-bounds coordinates") != std::string::npos);
	EXPECT(content.find(std::to_string(payload.size()) + " bytes") != std::string::npos);
	EXPECT(content.find("suppressed") != std::string::npos);
	// Every byte written for this notice must be pure printable ASCII (plus newline).
	for (unsigned char byte : content) {
		EXPECT((byte >= 0x20 && byte <= 0x7E) || byte == '\n');
	}
	std::filesystem::remove_all(folder);
}

void TestQuoted()
{
	EXPECT(events::Quoted("armmex") == "\"armmex\"");
	EXPECT(events::Quoted("a \"b\" \\ c") == "\"a \\\"b\\\" \\\\ c\"");
	EXPECT(events::Quoted("line\nnext\r\t") == "\"line\\nnext\\r\\t\"");
	EXPECT(events::Quoted(std::string("\x01", 1)) == "\"\\u0001\"");
	EXPECT(events::Quoted("t\xc3\xa9st") == "\"t\xc3\xa9st\"");  // UTF-8 kept
}

void TestLines()
{
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "game.jsonl";
	EXPECT(events::OpenForTest(Utf8(path), 1 << 20));
	EXPECT(events::On());
	events::Update(900);
	{
		Event line(3, 1, 900, Kind::decision);
		line.Int("unit", 12345)
			.Str("unit_def", "armck")
			.Str("builder_kind", "construction")
			.Num("x", 100.5f)
			.Bool("again", false)
			.Str("outcome", "chosen")
			.Str("answer", "armmex")
			.Num("p", 0.25)
			.Null("held_back")
			.Array("top");
		line.Array(nullptr).Item("armmex").Item(0.25f).End();
		line.Array(nullptr).Item("armsolar").Item(0.125f).End();
		line.End();
	}
	{
		Event line(3, 1, 901, Kind::governor_minute);
		const std::vector<int> frames = {25, 150, 651};
		line.Int("minute", 1).Items("action_frames", frames).Object("by_topic").Int("16", 3);
		// left open: closed at the end of the line
	}
	events::Update(950);  // under the flush thresholds: nothing written yet
	EXPECT(Contents(path).empty());
	events::Update(900 + 300);  // ten game seconds later: written
	const std::vector<std::string> lines = Lines(Contents(path));
	EXPECT(lines.size() == 2);
	EXPECT(lines.size() == 2
		&& lines[0]
			== "{\"v\":1,\"frame\":900,\"team\":1,\"ai\":3,\"kind\":\"decision\",\"unit\":12345,\"unit_def\":\"armck\","
			   "\"builder_kind\":\"construction\",\"x\":100.5,\"again\":false,\"outcome\":\"chosen\",\"answer\":\"armmex\","
			   "\"p\":0.25,\"held_back\":null,\"top\":[[\"armmex\",0.25],[\"armsolar\",0.125]]}");
	EXPECT(lines.size() == 2
		&& lines[1]
			== "{\"v\":1,\"frame\":901,\"team\":1,\"ai\":3,\"kind\":\"governor_minute\",\"minute\":1,"
			   "\"action_frames\":[25,150,651],\"by_topic\":{\"16\":3}}");
	events::CloseForTest();
	// lines end in \n alone on every platform: the file is written as bytes
	EXPECT(Contents(path).find('\r') == std::string::npos);
	EXPECT(!events::On());
	{
		Event line(3, 1, 902, Kind::decision);  // the file is closed: nothing, no crash
		EXPECT(!line.On());
		line.Int("unit", 1);
	}
	EXPECT(Lines(Contents(path)).size() == 2);
	std::filesystem::remove_all(folder);
}

/* The general's threat line keeps the place the size was measured from as
 * the floating-point values the calculation used: an enemy 1,199.6 map units
 * from (1000.9, 0) is within reach, and from (1000, 0) it would not be.
 * tests/bot/test_general_inputs.py reads this line. */
void TestThreatLine()
{
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "game.jsonl";
	EXPECT(events::OpenForTest(Utf8(path), 1 << 20));
	events::Update(900);
	{
		Event line(3, 1, 1801, Kind::general_threat);
		events::WriteGeneralThreat(line, {
			.moment = 1800,
			.threatFrame = 1790,
			.own = true,
			.x = 1000.9f,
			.z = 7300.25f,
			.metal = 2140.5,
			.enemies = {512, 77},
		});
	}
	events::Update(900 + 1200);
	const std::vector<std::string> lines = Lines(Contents(path));
	EXPECT(lines.size() == 1
		&& lines[0]
			== "{\"v\":1,\"frame\":1801,\"team\":1,\"ai\":3,\"kind\":\"general_threat\",\"moment\":1800,"
			   "\"threat_frame\":1790,\"own\":true,\"x\":1000.9,\"z\":7300.25,\"metal\":2140.5,\"enemies\":[512,77]}");
	events::CloseForTest();
	std::filesystem::remove_all(folder);
}

/* The army's forget line names the structure, the ground read and the cells of
 * the sight map, so a forget can be traced. tests/bot/test_general_inputs.py
 * reads this line. */
void TestForgottenLine()
{
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "game.jsonl";
	EXPECT(events::OpenForTest(Utf8(path), 1 << 20));
	events::Update(900);
	{
		Event line(2, 4, 1801, Kind::structure_forgotten);
		events::WriteStructureForgotten(line, {
			.moment = 1800,
			.unit = 14733,
			.unitDef = "cormex",
			.x = 8640.f,
			.z = 5648.5f,
			.until = 1500,
			.half = 24.f,
			.underWater = true,
			.ground = -82.75f,
			.sonar = false,
			.cell = 32.f,
			.cells = {269, 175, 270, 177},
		});
	}
	events::Update(900 + 1200);
	const std::vector<std::string> lines = Lines(Contents(path));
	EXPECT(lines.size() == 1
		&& lines[0]
			== "{\"v\":1,\"frame\":1801,\"team\":4,\"ai\":2,\"kind\":\"structure_forgotten\",\"moment\":1800,"
			   "\"unit\":14733,\"unit_def\":\"cormex\",\"x\":8640,\"z\":5648.5,\"until\":1500,\"half\":24,"
			   "\"under_water\":true,\"ground\":-82.75,\"sonar\":false,\"cell\":32,\"cells\":[269,175,270,177]}");
	events::CloseForTest();
	std::filesystem::remove_all(folder);
}

void TestCap()
{
	const std::filesystem::path folder = Folder();
	const std::filesystem::path path = folder / "capped.jsonl";
	EXPECT(events::OpenForTest(Utf8(path), 1000));
	for (int index = 0; index < 100; ++index) {
		Event(0, 0, index, Kind::order_wait).Int("unit", index).Int("frames", 300);
	}
	events::CloseForTest();
	const std::string text = Contents(path);
	const std::vector<std::string> lines = Lines(text);
	EXPECT(text.size() < 1200);
	EXPECT(!lines.empty() && lines.back().find("\"kind\":\"capped\"") != std::string::npos);
	EXPECT(!text.empty() && text.back() == '\n');  // whole lines only
	std::filesystem::remove_all(folder);
}

void TestStartAndRelease()
{
	const std::filesystem::path folder = Folder();
	events::Start start;
	start.skirmishAIId = 2;
	start.teamId = 4;
	start.shortName = "Reason8 test";
	start.engine = "2026.09.03";
	start.builtFor = "2026.09.03";
	start.directory = Utf8(folder / "reason8" / "events");  // created when missing
	start.options = {{"batch_cap", "1"}};
	const std::string said = events::Open(start);
	EXPECT(said.starts_with("events to "));
	const std::string path = events::Path();
	EXPECT(path.find("Reason8_test.jsonl") != std::string::npos);
	events::Start second = start;
	second.skirmishAIId = 3;
	second.teamId = 5;
	EXPECT(events::Open(second).empty());  // the same file, said once
	events::Close(2, 4, 600);
	EXPECT(events::On());  // the other AI still plays
	events::Close(3, 5, 600);
	EXPECT(!events::On());
	const std::vector<std::string> lines = Lines(Contents(std::filesystem::path(std::u8string(path.begin(), path.end()))));
	EXPECT(lines.size() == 5);
	EXPECT(lines.size() == 5 && lines[0].find("\"kind\":\"file\"") != std::string::npos);
	EXPECT(lines.size() == 5 && lines[1].find("\"options\":{\"batch_cap\":\"1\"}") != std::string::npos);
	EXPECT(lines.size() == 5 && lines[4].find("\"kind\":\"release\"") != std::string::npos);

	// a second game of the process in the same second keeps the first one's file
	EXPECT(events::Open(start).starts_with("events to "));
	const std::string second_path = events::Path();
	events::Close(2, 4, 1);
	EXPECT(second_path != path);
	EXPECT(Lines(Contents(std::filesystem::path(std::u8string(path.begin(), path.end())))).size() == 5);

	// not wanted, or nowhere to write: no file, and the game goes on
	events::Start off = start;
	off.wanted = false;
	EXPECT(events::Open(off) == "no event file (the AI option event_file)");
	EXPECT(!events::On());
	events::Close(2, 4, 0);
	events::Start nowhere = start;
	const std::filesystem::path blocked = folder / "a file";
	std::ofstream(blocked) << "not a directory";
	nowhere.directory = Utf8(blocked / "events");
	EXPECT(events::Open(nowhere).starts_with("no event file: cannot write in "));
	{
		Event line(2, 4, 1, Kind::order_wait);
		line.Int("unit", 1);
	}
	events::Close(2, 4, 1);
	std::filesystem::remove_all(folder);
}

}  // namespace

int main()
{
	TestNumbers();
	TestAiOptions();
	TestMalformedRelayNoticeUtf8();
	TestQuoted();
	TestSha256();
	TestLines();
	TestThreatLine();
	TestForgottenLine();
	TestCap();
	TestStartAndRelease();
	if (failures > 0) {
		std::fprintf(stderr, "test_events: %d failed\n", failures);
		return EXIT_FAILURE;
	}
	std::printf("test_events: ok\n");
	return EXIT_SUCCESS;
}
