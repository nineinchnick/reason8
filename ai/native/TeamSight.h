/* Reason8: the team's sight and sonar maps, read from the engine (SightMap.h).
 *
 * GPL-2.0-or-later. */

#pragma once

#include "SightMap.h"

#include "ExternalAI/Interface/SSkirmishAICallback.h"

namespace reason8 {

inline void ReadSightMap(const SSkirmishAICallback* engine, int ai, SightMap& sight)
{
	const int mip = engine->Mod_getLosMipLevel(ai);
	const int width = engine->Map_getWidth(ai) >> mip;
	const int depth = engine->Map_getHeight(ai) >> mip;
	const float square = static_cast<float>(8 << mip);  // SQUARE_SIZE map units
	const std::span<int> cells = sight.Reset(width, depth, square);
	engine->Map_getLosMap(ai, cells.data(), static_cast<int>(cells.size()));
}

/* The team's sonar, at radar resolution: the engine shows a unit under water
 * only where it covers the unit's base (CLosHandler::InLos, InRadar). */
inline void ReadSonarMap(const SSkirmishAICallback* engine, int ai, SightMap& sonar)
{
	const int mip = engine->Mod_getRadarMipLevel(ai);
	const int width = engine->Map_getWidth(ai) >> mip;
	const int depth = engine->Map_getHeight(ai) >> mip;
	const float square = static_cast<float>(8 << mip);
	const std::span<int> cells = sonar.Reset(width, depth, square);
	engine->Map_getSonarMap(ai, cells.data(), static_cast<int>(cells.size()));
}

}  // namespace reason8
