/* Reason8 events; see Events.h. GPL-2.0-or-later. */

#include "Events.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace reason8::events {

namespace {

/* The buffer is written out once it holds this much, or once this many frames
 * (10 game seconds) passed since it was last written, at the start of a frame
 * (Update): not within a decision. */
constexpr std::size_t FLUSH_BYTES = 64 * 1024;
constexpr int FLUSH_FRAMES = 300;
/* A buffer this full is written out at once, wherever a line is added: the
 * memory it takes stays bounded however many lines one frame makes. */
constexpr std::size_t MAX_BUFFER_BYTES = 4 * 1024 * 1024;
/* The most a game's file holds; a last "capped" line says it was reached. */
constexpr std::size_t CAP_BYTES = 256ull * 1024 * 1024;

long long Now()
{
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

int ProcessId()
{
#ifdef _WIN32
	return _getpid();
#else
	return static_cast<int>(getpid());
#endif
}

/* A name safe in a file name on every platform. */
std::string Safe(std::string_view text)
{
	std::string safe;
	for (char c : text) {
		const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
		safe += plain ? c : '_';
	}
	return safe.empty() ? "AI" : safe;
}

/* The time now in UTC, as the engine names its demos. */
std::string UtcTime(const char* format)
{
	const std::time_t now = std::time(nullptr);
	std::tm local{};
#ifdef _WIN32
	gmtime_s(&local, &now);
#else
	gmtime_r(&now, &local);
#endif
	char text[32];
	const std::size_t length = std::strftime(text, sizeof(text), format, &local);
	return std::string(text, length);
}

std::filesystem::path PathOf(const std::string& utf8)
{
	// the engine's paths are UTF-8; on Windows a narrow path would be read in the
	// code page
	return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

/* The one file of the process, shared by its AIs. */
class Writer {
public:
	Writer() = default;
	Writer(Writer&&) = default;
	Writer& operator=(Writer&&) = default;
	/* A library unloaded without release (an AI whose init failed, a hard
	 * exit) still writes out what it holds. */
	~Writer()
	{
		try {
			Close();
		} catch (...) {
		}
	}

	bool Open(const std::filesystem::path& where, std::size_t capBytes)
	{
		stream.open(where, std::ios::binary | std::ios::trunc);
		if (!stream.is_open()) {
			return false;
		}
		cap = capBytes;
		const std::u8string text = where.u8string();
		path = std::string(text.begin(), text.end());
		on = true;
		return true;
	}

	void Add(std::string&& line)
	{
		if (!on) {
			return;
		}
		if (capped) {
			++dropped;
			return;
		}
		if (written + buffer.size() + line.size() > cap) {
			capped = true;
			++dropped;
			std::string last = "{\"v\":" + std::to_string(SCHEMA_VERSION)
				+ ",\"frame\":-1,\"team\":-1,\"ai\":-1,\"kind\":\"capped\",\"bytes\":"
				+ std::to_string(written + buffer.size()) + "}\n";
			buffer += last;
			++lines;
			Flush();
			return;
		}
		buffer += line;
		++lines;
		if (buffer.size() >= MAX_BUFFER_BYTES) {
			Flush();
		}
	}

	void Update(int frame)
	{
		if (!on || buffer.empty()) {
			lastFlushFrame = frame;  // nothing waits: the time counts from here
			return;
		}
		if (buffer.size() >= FLUSH_BYTES || frame >= lastFlushFrame + FLUSH_FRAMES || frame < lastFlushFrame) {
			Flush();
			lastFlushFrame = frame;
		}
	}

	/* Writes the buffer out: whole lines, so a crash leaves a readable file. */
	void Flush()
	{
		if (!on || buffer.empty()) {
			return;
		}
		const long long start = Now();
		stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
		stream.flush();
		writeNanoseconds += Now() - start;
		++flushes;
		if (!stream) {
			// a full disk or a gone directory: nothing more is written, the game goes on
			on = false;
			dropped += 1;
			buffer.clear();
			return;
		}
		written += buffer.size();
		buffer.clear();
	}

	void Close()
	{
		Flush();
		if (stream.is_open()) {
			stream.close();
		}
		on = false;
	}

	bool on = false;
	bool capped = false;
	bool tried = false;  // the first AI decided whether there is a file
	std::set<int> users;  // the AIs that started and have not ended
	std::string path;
	std::size_t cap = CAP_BYTES;
	std::size_t written = 0;
	std::string buffer;
	long long lines = 0;
	long long flushes = 0;
	long long dropped = 0;
	long long writeNanoseconds = 0;
	long long emitNanoseconds = 0;
	int lastFlushFrame = 0;

private:
	std::ofstream stream;
};

std::mutex mutex;
Writer writer;

const char* const KIND_NAMES[] = {
#define REASON8_EVENT_NAME(name, fields) #name,
	REASON8_EVENT_KINDS(REASON8_EVENT_NAME)
#undef REASON8_EVENT_NAME
};

}  // namespace

const char* KindName(Kind kind)
{
	return KIND_NAMES[static_cast<int>(kind)];
}

std::string Quoted(std::string_view text)
{
	std::string quoted = "\"";
	for (const char c : text) {
		switch (c) {
		case '"': quoted += "\\\""; break;
		case '\\': quoted += "\\\\"; break;
		case '\n': quoted += "\\n"; break;
		case '\r': quoted += "\\r"; break;
		case '\t': quoted += "\\t"; break;
		default:
			if (static_cast<unsigned char>(c) < 0x20) {
				char escaped[8];
				std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned char>(c));
				quoted += escaped;
			} else {
				quoted += c;
			}
		}
	}
	return quoted + "\"";
}

std::string Number(double value)
{
	if (!std::isfinite(value)) {
		return "null";
	}
	char text[32];
	const auto result = std::to_chars(text, text + sizeof(text), value);
	return std::string(text, result.ptr);
}

std::string Number(float value)
{
	if (!std::isfinite(value)) {
		return "null";
	}
	char text[32];
	const auto result = std::to_chars(text, text + sizeof(text), value);
	return std::string(text, result.ptr);
}

Event::Event(int skirmishAIId, int teamId, int frame, Kind kind)
{
	{
		std::lock_guard<std::mutex> lock(mutex);
		on = writer.on && !writer.capped;
	}
	if (!on) {
		return;
	}
	started = Now();
	line.reserve(256);
	line = "{\"v\":" + std::to_string(SCHEMA_VERSION) + ",\"frame\":" + std::to_string(frame) + ",\"team\":"
		+ std::to_string(teamId) + ",\"ai\":" + std::to_string(skirmishAIId) + ",\"kind\":\"" + KindName(kind) + "\"";
	first.push_back(false);
}

Event::~Event()
{
	if (!on) {
		return;
	}
	try {
		Emit();
	} catch (...) {
		// out of memory: the line is lost, the game goes on
	}
}

void Event::Emit()
{
	while (first.size() > 1) {
		End();  // a field left open is closed: the line stays JSON
	}
	line += "}\n";
	const long long spent = Now() - started;
	std::lock_guard<std::mutex> lock(mutex);
	writer.emitNanoseconds += spent;
	writer.Add(std::move(line));
}

void Event::Separate()
{
	if (!first.back()) {
		line += ',';
	}
	first.back() = false;
}

void Event::Key(const char* key)
{
	Separate();
	line += Quoted(key);  // keys can come from data: unit and input names
	line += ':';
}

void Event::PutInteger(long long value)
{
	line += std::to_string(value);
}

Event& Event::Num(const char* key, double value)
{
	if (on) {
		Key(key);
		line += Number(value);
	}
	return *this;
}

Event& Event::Num(const char* key, float value)
{
	if (on) {
		Key(key);
		line += Number(value);
	}
	return *this;
}

Event& Event::Str(const char* key, std::string_view value)
{
	if (on) {
		Key(key);
		line += Quoted(value);
	}
	return *this;
}

Event& Event::Bool(const char* key, bool value)
{
	if (on) {
		Key(key);
		line += value ? "true" : "false";
	}
	return *this;
}

Event& Event::Null(const char* key)
{
	if (on) {
		Key(key);
		line += "null";
	}
	return *this;
}

Event& Event::Array(const char* key)
{
	if (on) {
		if (key == nullptr) {
			Separate();
		} else {
			Key(key);
		}
		line += '[';
		first.push_back(true);
		closing.push_back(']');
	}
	return *this;
}

Event& Event::Object(const char* key)
{
	if (on) {
		if (key == nullptr) {
			Separate();
		} else {
			Key(key);
		}
		line += '{';
		first.push_back(true);
		closing.push_back('}');
	}
	return *this;
}

Event& Event::End()
{
	if (on && first.size() > 1) {
		first.pop_back();
		line += closing.back();
		closing.pop_back();
	}
	return *this;
}

std::string Open(const Start& start)
{
	std::string said;
	bool opened = false;
	{
		std::lock_guard<std::mutex> lock(mutex);
		writer.users.insert(start.skirmishAIId);
		if (!writer.tried) {
			writer.tried = true;
			if (!start.wanted) {
				said = "no event file (the AI option event_file)";
			} else {
				said = std::string("no event file: cannot write in ") + (start.directory.empty() ? DIRECTORY : start.directory);
				try {
					std::error_code error;
					const std::filesystem::path directory = PathOf(start.directory);
					std::filesystem::create_directories(directory, error);
					const std::string stem = UtcTime("%Y-%m-%d_%H-%M-%S") + "_" + std::to_string(ProcessId()) + "_"
						+ Safe(start.shortName);
					// a game that started in the same second in this process keeps its file
					std::filesystem::path path = directory / PathOf(stem + ".jsonl");
					for (int again = 2; std::filesystem::exists(path, error) && again < 100; ++again) {
						path = directory / PathOf(stem + "_" + std::to_string(again) + ".jsonl");
					}
					if (!start.directory.empty() && writer.Open(path, CAP_BYTES)) {
						opened = true;
						said = "events to " + writer.path;
					}
				} catch (...) {
					// a path the platform cannot hold: no file, the AI plays on
				}
			}
		}
	}
	if (opened) {
		Event(-1, -1, -1, Kind::file)
			.Int("schema", SCHEMA_VERSION)
			.Str("short_name", start.shortName)
			.Str("engine", start.engine)
			.Str("built_for", start.builtFor)
			.Str("started", UtcTime("%Y-%m-%dT%H:%M:%SZ"))
			.Int("pid", ProcessId())
			.Int("cap_bytes", CAP_BYTES);
	}
	Event line(start.skirmishAIId, start.teamId, start.frame, Kind::start);
	line.Str("short_name", start.shortName).Str("engine", start.engine).Str("built_for", start.builtFor).Object("options");
	for (const auto& [key, value] : start.options) {
		line.Str(key.c_str(), value);
	}
	line.End();
	return said;
}

void Update(int frame)
{
	std::lock_guard<std::mutex> lock(mutex);
	writer.Update(frame);
}

void Close(int skirmishAIId, int teamId, int frame)
{
	long long lines, bytes, flushes, writeNanoseconds, emitNanoseconds, dropped;
	{
		std::lock_guard<std::mutex> lock(mutex);
		lines = writer.lines + 1;
		bytes = static_cast<long long>(writer.written + writer.buffer.size());
		flushes = writer.flushes;
		writeNanoseconds = writer.writeNanoseconds;
		emitNanoseconds = writer.emitNanoseconds;
		dropped = writer.dropped;
	}
	Event(skirmishAIId, teamId, frame, Kind::release)
		.Int("lines", lines)
		.Int("bytes", bytes)
		.Int("flushes", flushes)
		.Num("write_ms", static_cast<double>(writeNanoseconds) / 1e6)  // a double: the build makes 1e6 a float
		.Num("emit_ms", static_cast<double>(emitNanoseconds) / 1e6)
		.Int("dropped", dropped);
	std::lock_guard<std::mutex> lock(mutex);
	writer.users.erase(skirmishAIId);
	writer.Flush();
	if (writer.users.empty()) {
		writer.Close();
		writer = Writer();  // a next game in this process opens a file of its own
	}
}

double WriteMilliseconds()
{
	std::lock_guard<std::mutex> lock(mutex);
	return static_cast<double>(writer.writeNanoseconds) / 1e6;
}

bool On()
{
	std::lock_guard<std::mutex> lock(mutex);
	return writer.on;
}

std::string Path()
{
	std::lock_guard<std::mutex> lock(mutex);
	return writer.path;
}

bool OpenForTest(const std::string& path, std::size_t capBytes)
{
	std::lock_guard<std::mutex> lock(mutex);
	writer.Close();
	writer = Writer();
	writer.tried = true;
	writer.users.insert(0);
	return writer.Open(PathOf(path), capBytes);
}

void CloseForTest()
{
	std::lock_guard<std::mutex> lock(mutex);
	writer.Close();
	writer = Writer();
}

void WriteGeneralThreat(Event& line, const GeneralThreat& threat)
{
	line.Int("moment", threat.moment)
		.Int("threat_frame", threat.threatFrame)
		.Bool("own", threat.own)
		.Num("x", threat.x)
		.Num("z", threat.z)
		.Num("metal", threat.metal)
		.Items("enemies", threat.enemies);
}

void WriteStructureForgotten(Event& line, const ForgottenStructure& forgotten)
{
	line.Int("moment", forgotten.moment)
		.Int("unit", forgotten.unit)
		.Str("unit_def", forgotten.unitDef)
		.Num("x", forgotten.x)
		.Num("z", forgotten.z)
		.Int("until", forgotten.until)
		.Num("half", forgotten.half)
		.Bool("under_water", forgotten.underWater)
		.Num("ground", forgotten.ground)
		.Bool("sonar", forgotten.sonar)
		.Num("cell", forgotten.cell)
		.Items("cells", forgotten.cells);
}

}  // namespace reason8::events
