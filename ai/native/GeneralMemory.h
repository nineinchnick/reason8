/* Team observations appended to the general's grid. GPL-2.0-or-later. */
#pragma once

#include "GeneralInputs.h"

namespace reason8::general {

inline constexpr std::array<const char*, 3> COVERAGE_NAMES = {"recent_sight_share", "sight_age", "never_seen"};
inline constexpr std::array<const char*, 5> CONTACT_NAMES = {
	"enemy_commander", "known_enemy_defences", "known_enemy_factories", "known_enemy_structures", "known_structure_age"};

struct MemoryChannels {
	bool coverage = false;
	bool contacts = false;

	int Count() const
	{
		return static_cast<int>((coverage ? COVERAGE_NAMES.size() : 0) + (contacts ? CONTACT_NAMES.size() : 0));
	}

	bool Read(std::span<const std::string> names)
	{
		coverage = std::ranges::equal(names.first(std::min(names.size(), COVERAGE_NAMES.size())), COVERAGE_NAMES);
		if (coverage) {
			names = names.subspan(COVERAGE_NAMES.size());
		}
		contacts = std::ranges::equal(names, CONTACT_NAMES);
		return names.empty() || contacts;
	}
};

struct Structure {
	int x = 0;
	int z = 0;
	float metal = 0.f;
	bool defence = false;
	bool factory = false;
	std::optional<int> lostAt;
};

class SightMemory {
public:
	MemoryChannels channels;

	void Seen(int id, Structure structure) { structures.insert_or_assign(id, structure); }

	void Lost(int id, int frame)
	{
		auto found = structures.find(id);
		if (found != structures.end() && !found->second.lostAt) {
			found->second.lostAt = frame;
		}
	}

	void Destroyed(int id)
	{
		// Destruction may also be reported for a radar blip. Only direct sight counts.
		auto found = structures.find(id);
		if (found != structures.end() && !found->second.lostAt) {
			structures.erase(found);
		}
	}

	// Sample the same points as writeCoverage, including the last partial row.
	void Snapshot(int frame, const Layout& layout, std::span<const int> los, int resolution)
	{
		const int width = layout.columns * CELL, depth = layout.rows * CELL;
		const int spacing = std::max(width, depth) / 64;
		const int columns = width / resolution, rows = depth / resolution;
		auto visible = [&](int x, int z) {
			return los[std::min(z / resolution, rows - 1) * columns + std::min(x / resolution, columns - 1)] != 0;
		};
		if (channels.contacts) {
			std::erase_if(structures, [&](const auto& entry) {
				const auto& structure = entry.second;
				return structure.lostAt && *structure.lostAt <= frame
					&& visible(structure.x / spacing * spacing + spacing / 2, structure.z / spacing * spacing + spacing / 2);
			});
		}
		if (!channels.coverage) {
			return;
		}
		std::array<int, CELLS> points{}, seen{};
		for (int z = 0; z < depth; z += spacing) {
			for (int x = 0; x < width; x += spacing) {
				const int centreX = x + spacing / 2, centreZ = z + spacing / 2;
				const int cell = layout.CellOf(centreX, centreZ);
				++points[cell];
				seen[cell] += visible(centreX, centreZ);
			}
		}
		for (int cell = 0; cell < CELLS; ++cell) {
			if (!points[cell]) {
				continue;
			}
			share[cell] = static_cast<float>(seen[cell]) / points[cell];
			if (seen[cell]) {
				lastSight[cell] = frame;
			}
		}
	}

	void Append(Grid& grid, const Layout& layout, int frame, std::span<const int> commanders) const
	{
		if (channels.coverage) {
			for (int cell = 0; cell < CELLS; ++cell) {
				grid.push_back(RoundToHalf(share[cell]));
			}
			for (int cell = 0; cell < CELLS; ++cell) {
				const int age = lastSight[cell] && !share[cell] ? frame - *lastSight[cell] : 0;
				grid.push_back(RoundToHalf(static_cast<float>(age / MINUTE_SCALE)));
			}
			for (int cell = 0; cell < CELLS; ++cell) {
				grid.push_back(layout.OnMap(cell) && !lastSight[cell] ? 1.f : 0.f);
			}
		}
		if (!channels.contacts) {
			return;
		}
		std::array<double, CELLS> defences{}, factories{}, total{};
		std::array<int, CELLS> latest{};
		for (const auto& [id, structure] : structures) {
			const int cell = layout.CellOf(structure.x, structure.z);
			total[cell] += structure.metal;
			defences[cell] += structure.defence ? structure.metal : 0;
			factories[cell] += structure.factory ? structure.metal : 0;
			latest[cell] = std::max(latest[cell], structure.lostAt.value_or(frame));
		}
		for (const int count : commanders) {
			grid.push_back(static_cast<float>(count));
		}
		for (const auto* metal : {&defences, &factories, &total}) {
			for (const double value : *metal) {
				grid.push_back(RoundToHalf(static_cast<float>(std::log1p(value / 100.))));
			}
		}
		for (int cell = 0; cell < CELLS; ++cell) {
			grid.push_back(total[cell] ? RoundToHalf(static_cast<float>((frame - latest[cell]) / MINUTE_SCALE)) : 0.f);
		}
	}

private:
	std::array<float, CELLS> share{};
	std::array<std::optional<int>, CELLS> lastSight{};
	std::map<int, Structure> structures;
};

}  // namespace reason8::general
