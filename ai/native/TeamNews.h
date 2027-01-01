/* Reason8 team news: what each AI of the library follows about its own team
 * (ArmyAnswers.cpp: the threats that open, the units hurt and lost, the pings
 * it gives), posted where the other AIs of the process in its ally team read
 * it, as players hear of their teammates' fights and see their pings. The
 * army's general (GeneralController.cpp) reads it for the inputs its training
 * builds from every player of the team (reason8/army/sql/general).
 *
 * A teammate that is not an AI of this process shares no threats or
 * losses. A trusted host can relay public points. GPL-2.0-or-later. */

#ifndef REASON8_TEAM_NEWS_H
#define REASON8_TEAM_NEWS_H

#include <algorithm>
#include <charconv>
#include <cmath>
#include <deque>
#include <map>
#include <string>
#include <string_view>
#include <utility>

namespace reason8::news {

/* News older than this is dropped: the general reads at most the last 90 s. */
constexpr int KEPT_FRAMES = 120 * 30;

/* Recoil's MAX_PLAYERS (GlobalConstants.h, matching PingHost::SCRIPT_PLAYERS). */
constexpr int MAX_RELAY_PLAYERS = 251;

/* Cap malformed relay notices per ally-team board per game so a buggy widget
 * cannot flood the engine log or event file. */
constexpr int MAX_MALFORMED_NOTICES = 10;

enum class ReceiveStatus {
	IGNORED,
	ACCEPTED,
	MALFORMED,
};

enum class MalformedReason {
	NONE,
	MISSING_ARGUMENTS,
	INVALID_PLAYER,
	INVALID_COORDINATES,
};

inline const char* MalformedReasonText(MalformedReason reason)
{
	switch (reason) {
		case MalformedReason::NONE: return "none";
		case MalformedReason::MISSING_ARGUMENTS: return "missing arguments";
		case MalformedReason::INVALID_PLAYER: return "invalid player id";
		case MalformedReason::INVALID_COORDINATES: return "invalid or out-of-bounds coordinates";
	}
	return "unknown";
}

/* Safe ASCII description of a malformed relay message: never slices or echoes
 * raw user payload bytes into engine logs or UTF-8 JSONL event files. */
inline std::string DescribeMalformedRelay(std::string_view message, MalformedReason reason, bool suppressed)
{
	const std::string_view protocol = message.starts_with("R8RELAY1") ? "R8RELAY1" : "R8POINT1";
	std::string text = "malformed " + std::string(protocol) + " marker relay message (" + MalformedReasonText(reason)
		+ ", " + std::to_string(message.size()) + " bytes)";
	if (suppressed) {
		text += " (further malformed relay messages suppressed)";
	}
	return text;
}

struct Threat {
	long id = 0;  // the order of posting, over all news of the board
	int team = -1;
	int frame = 0;  // its first event
	float x = 0.f, z = 0.f;
	/* -1 when the threat opens. Otherwise the id of the news it opened with: an
	 * event the poster learned late (a health drop, at the next snapshot)
	 * happened before the first one it told of, and is the first event now. */
	long opened = -1;
};

struct Hurt {
	enum How { HIT, DAMAGED, LOST };
	long id = 0;
	int team = -1;
	int frame = 0;
	float x = 0.f, z = 0.f;
	How how = HIT;
	int defId = -1;
};

struct Ping {
	long id = 0;
	int team = -1;
	int frame = 0;
	float x = 0.f, z = 0.f;
	bool help = false;  // its label asks for help
};

struct Point {
	int team;
	int frame;
	float x, z;
	std::string label;

	bool ClampToMap(int widthSquares, int heightSquares)
	{
		if (!std::isfinite(x) || !std::isfinite(z) || widthSquares <= 0 || heightSquares <= 0) {
			return false;
		}
		// Recoil converts negative coordinates to unsigned before clamping them.
		x = std::clamp(x, 0.f, widthSquares * 8.f - 1.f);
		z = std::clamp(z, 0.f, heightSquares * 8.f - 1.f);
		return true;
	}
};

struct Board {
	int subscribers = 0;
	int malformedNotices = 0;
	std::deque<Threat> threats;
	std::deque<Hurt> hurt;
	std::deque<Ping> pings;

	void Post(const Threat& item) { Add(threats, item); }
	void Post(const Hurt& item) { Add(hurt, item); }
	void Sent(Point point)
	{
		// Recoil sends a map point as integer coordinates under the host's id.
		point.x = std::trunc(point.x);
		point.z = std::trunc(point.z);
		if (relayHost < 0) {
			Add(pings, Ping{.team = point.team, .frame = point.frame, .x = point.x, .z = point.z,
				.help = AsksForHelp(point.label)});
			return;
		}
		PruneOne(pending, point.frame);
		pending.push_back(std::move(point));
	}

	bool TakeMalformedNotice(bool& suppressed)
	{
		if (malformedNotices >= MAX_MALFORMED_NOTICES) {
			suppressed = true;
			return false;
		}
		++malformedNotices;
		suppressed = malformedNotices == MAX_MALFORMED_NOTICES;
		return true;
	}

	template <class Engine>
	ReceiveStatus Receive(const Engine& engine, int ai, std::string_view message, MalformedReason* reason = nullptr)
	{
		auto malformed = [reason](MalformedReason why) {
			if (reason != nullptr) {
				*reason = why;
			}
			return ReceiveStatus::MALFORMED;
		};
		if (reason != nullptr) {
			*reason = MalformedReason::NONE;
		}
		if (message == "R8RELAY1 off") {
			relayHost = -1;
			pending.clear();
			return ReceiveStatus::ACCEPTED;
		}
		const bool start = message.starts_with("R8RELAY1 ");
		const bool pointMessage = message.starts_with("R8POINT1 ");
		if (!start && !pointMessage) {
			if (message == "R8RELAY1" || message == "R8POINT1") {
				return malformed(MalformedReason::MISSING_ARGUMENTS);
			}
			return ReceiveStatus::IGNORED;
		}
		message.remove_prefix(9);
		int player = -1;
		const char* end = message.data() + message.size();
		const auto [next, error] = std::from_chars(message.data(), end, player);
		const bool hasTrailingSpace = next != end && *next == ' ';
		if (error != std::errc{} || player < 0 || player >= MAX_RELAY_PLAYERS
			|| (start ? next != end : (next != end && !hasTrailingSpace))) {
			return malformed(MalformedReason::INVALID_PLAYER);
		}
		message.remove_prefix(static_cast<std::size_t>(next - message.data()) + (hasTrailingSpace ? 1 : 0));
		// Check team and alliance before validating the rest of R8POINT1 so
		// truncated or malformed points from enemies or spectators are ignored
		// without consuming our notice budget.
		const int team = engine.Game_getPlayerTeam(ai, player);
		if (team < 0 || engine.Game_getTeamAllyTeam(ai, team) != engine.Game_getMyAllyTeam(ai)) {
			return ReceiveStatus::IGNORED;
		}
		if (start) {
			relayHost = player;
			return ReceiveStatus::ACCEPTED;
		}
		if (!hasTrailingSpace) {
			return malformed(MalformedReason::INVALID_COORDINATES);
		}
		Ping point{.team = team, .frame = engine.Game_getCurrentFrame(ai)};
		if (!Read(message, point.x) || !Read(message, point.z)
			|| !(point.x >= 0 && point.x < engine.Map_getWidth(ai) * 8)
			|| !(point.z >= 0 && point.z < engine.Map_getHeight(ai) * 8)) {
			return malformed(MalformedReason::INVALID_COORDINATES);
		}
		point.help = AsksForHelp(message);
		Prune(point.frame);
		if (player == relayHost) {
			const auto echo = std::ranges::find_if(pending, [&](const Point& sent) {
				return sent.x == point.x && sent.z == point.z && sent.label == message;
			});
			if (echo != pending.end()) {
				point.team = echo->team;
				pending.erase(echo);
			}
		}
		Add(pings, point);
		return ReceiveStatus::ACCEPTED;
	}

	/* The id the next news will have: news with a lower one is posted. */
	long Next() const { return next; }

	void Prune(int frame)
	{
		PruneOne(threats, frame);
		PruneOne(hurt, frame);
		PruneOne(pings, frame);
		PruneOne(pending, frame);
	}

private:
	static bool AsksForHelp(std::string_view label)
	{
		const auto lower = [](char c) { return 'A' <= c && c <= 'Z' ? char(c + ('a' - 'A')) : c; };
		bool boundary = true;
		for (; !label.empty(); label.remove_prefix(1)) {
			if (boundary) {
				const auto prefix = label.substr(0, 4);
				if (std::ranges::equal(prefix, std::string_view("need"), {}, lower)
					|| std::ranges::equal(prefix, std::string_view("help"), {}, lower)) {
					return true;
				}
			}
			const char c = lower(label.front());
			boundary = !(('a' <= c && c <= 'z') || ('0' <= c && c <= '9') || c == '_');
		}
		return false;
	}

	template <class T>
	static bool Read(std::string_view& text, T& value, bool last = false)
	{
		const auto end = text.data() + text.size();
		const auto [next, error] = std::from_chars(text.data(), end, value);
		if (error != std::errc{} || (last ? next != end : next == end || *next != ' ')) {
			return false;
		}
		text.remove_prefix(next - text.data() + (next != end));
		return true;
	}

	int relayHost = -1;
	std::deque<Point> pending;

	template <typename T>
	void Add(std::deque<T>& items, T item)
	{
		item.id = next++;
		items.push_back(item);
		Prune(item.frame);
	}

	template <typename T>
	static void PruneOne(std::deque<T>& items, int frame)
	{
		while (!items.empty() && frame - items.front().frame > KEPT_FRAMES) {
			items.pop_front();
		}
	}

	long next = 0;
};

/* The board of an ally team, shared by the AIs of the process. A post keeps
 * the order of the frames it is posted at, not of the frames it is about: a
 * health drop is known a snapshot late. */
inline std::map<int, Board>& Boards()
{
	static std::map<int, Board> boards;
	return boards;
}

inline Board* Subscribers(int allyTeam)
{
	auto& boards = Boards();
	if (boards.empty()) {
		return nullptr;
	}
	const auto found = boards.find(allyTeam);
	return found == boards.end() || found->second.subscribers == 0 ? nullptr : &found->second;
}

inline Board& Of(int allyTeam)
{
	return Boards()[allyTeam];
}

/* Forgets the boards nobody reads, when the process's last army model is released: a
 * next game in the same process starts at frame 0 and must not read this one's news. A
 * unified player still at play keeps its board, and erases it as it goes. */
inline void Clear()
{
	std::erase_if(Boards(), [](const auto& entry) { return entry.second.subscribers == 0; });
}

}  // namespace reason8::news

#endif  // REASON8_TEAM_NEWS_H
