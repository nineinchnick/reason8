/* Reason8 structure middles: where a structure's base stands, from the place
 * the engine gives, without the engine. GPL-2.0-or-later.
 *
 * The engine's interface for AIs gives a unit's place as the middle of its
 * body (Unit_getPos: the middle, plus radar's error, none in sight), and gives
 * AIs no other. The state export and the samples have the unit's base. A
 * structure stands still and its middle is a fixed point of its body, so its
 * base is the place given less one offset per unit type, turned by the
 * structure's facing as the engine turns it. The table (reason8/
 * structure_middles.txt in the AI's folder) is measured in the game by
 * tools/structure_middles.py.
 *
 * A unit that moves leans with the ground it stands on, which turns its offset
 * out of the map's plane in a way the interface does not tell; its place stays
 * the middle. Those offsets are small: 3 map units or less for nine in ten. */

#ifndef REASON8_STRUCTURE_MIDDLES_H
#define REASON8_STRUCTURE_MIDDLES_H

#include <istream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace reason8 {

/* The engine's facings of a structure: where its front points. */
enum class Facing {
	SOUTH = 0,
	EAST = 1,
	NORTH = 2,
	WEST = 3,
};

/* A structure's middle from its base in the body's own axes, map units. */
struct BodyOffset {
	float right = 0.f;
	float front = 0.f;
};

struct MapPlace {
	float x = 0.f;
	float z = 0.f;
};

class StructureMiddles {
public:
	/* Reads the table: "<unit> <right> <front>" lines; '#' starts a comment.
	 * Returns the unit types read. */
	int Load(std::istream& in)
	{
		offsets.clear();
		std::string line;
		while (std::getline(in, line)) {
			if (line.empty() || line[0] == '#') {
				continue;
			}
			std::istringstream fields(line);
			std::string name;
			BodyOffset offset;
			if (fields >> name >> offset.right >> offset.front) {
				offsets[name] = offset;
			}
		}
		return static_cast<int>(offsets.size());
	}

	/* The offset of `unit`; none for a type the table does not list. */
	BodyOffset Of(const std::string& unit) const
	{
		const auto found = offsets.find(unit);
		return found == offsets.end() ? BodyOffset{} : found->second;
	}

private:
	std::unordered_map<std::string, BodyOffset> offsets;
};

/* The base of a structure whose middle stands at `middle`: the engine's front
 * of each facing, and its right (-front z, front x). A facing out of range is
 * taken as south, as the engine takes it. */
inline MapPlace BaseOf(MapPlace middle, BodyOffset offset, int facing)
{
	float frontX = 0.f;
	float frontZ = 1.f;
	switch (static_cast<Facing>(facing)) {
		case Facing::SOUTH:
			break;
		case Facing::EAST:
			frontX = 1.f;
			frontZ = 0.f;
			break;
		case Facing::NORTH:
			frontZ = -1.f;
			break;
		case Facing::WEST:
			frontX = -1.f;
			frontZ = 0.f;
			break;
	}
	const float rightX = -frontZ;
	const float rightZ = frontX;
	return {
		.x = middle.x - offset.right * rightX - offset.front * frontX,
		.z = middle.z - offset.right * rightZ - offset.front * frontZ,
	};
}

}  // namespace reason8

#endif
