#ifndef GAME_CLIENT_COMPONENTS_WORLD3D_MAP_H
#define GAME_CLIENT_COMPONENTS_WORLD3D_MAP_H

#include <base/vmath.h>

#include <game/client/component.h>

#include <bitset>
#include <cstdint>
#include <vector>

class CMapItemGroup;

/**
 * Decides how the current map is drawn in 3D: which parts of it are solid, which layers show their front
 * side and how far away everything else is. This only depends on the map, so it is done once when the map
 * is loaded.
 */
class CWorld3DMap : public CComponentInterfaces
{
public:
	/**
	 * How a layer of the map is drawn.
	 */
	enum class EPlace
	{
		/**
		 * Drawn like in 2D behind the world.
		 */
		BACKGROUND,
		/**
		 * Part of the world, behind the tees.
		 */
		BACK,
		/**
		 * Part of the world, in front of the tees.
		 */
		FRONT,
		/**
		 * Drawn like in 2D in front of the world.
		 */
		FOREGROUND,
	};

	enum class EKind
	{
		TERRAIN,
		/**
		 * Covers large areas behind the tees.
		 */
		WALL,
		DECORATION,
		/**
		 * Has to be readable, so it is in front of the world and never covered by terrain.
		 */
		TEXT,
	};

	/**
	 * Where the connected parts of a layer behind the tees are placed, sorted from the front to the back.
	 */
	enum class EArea : uint8_t
	{
		NONE,
		UNKNOWN,
		/**
		 * Like `UNKNOWN`, but the tile looks like `FRINGE`.
		 */
		UNKNOWN_FRINGE,
		/**
		 * Mostly blades of grass or something similar along the front edge of the terrain.
		 */
		FRINGE,
		/**
		 * At the front side of the terrain, where it cannot be covered. Signs for example.
		 */
		FLOATING,
		/**
		 * On top of the terrain, a bit behind the tees.
		 */
		STANDING,
		/**
		 * Art of freeze, at the back of it. Its edges would be too far away from the ones of freeze otherwise.
		 */
		FREEZE,
		/**
		 * At the back of the world.
		 */
		WALL,
		NUM,
	};

	class CLayerPart
	{
	public:
		EArea m_Area;
		int m_AreaBits;
	};

	class CLayerInfo
	{
	public:
		const CMapItemGroup *m_pGroup = nullptr;
		EPlace m_Place = EPlace::BACKGROUND;
		EKind m_Kind = EKind::DECORATION;
		/**
		 * Position of the layer in the world, see @link C3DCell::m_TerrainLayer @endlink.
		 */
		int m_Index = 0;
		bool m_IsEntities = false;
		bool m_HasTerrain = false;
		/**
		 * A layer at @link EPlace::FOREGROUND @endlink is drawn before this one.
		 */
		bool m_IsAfterForeground = false;
		/**
		 * Freeze can be recognized by this layer, but also other places look like that.
		 */
		bool m_CoversFreeze = false;
		/**
		 * Parts of a layer at @link EPlace::BACK @endlink with their own depth, from the back to the front.
		 */
		std::vector<CLayerPart> m_vParts;
		/**
		 * Bits in @link C3DCell::m_aAreaBits @endlink that tell to which part a tile belongs.
		 */
		int m_AreaMask = 0;
		/**
		 * The parts that are not at the back look like they have been cut out of a thick board.
		 */
		bool m_HasThickness = false;
		/**
		 * Tiles that are filled at the bottom and empty at the top.
		 */
		std::bitset<256> m_IsFringe;
	};

	/**
	 * Has to be called for every map that is drawn in 3D.
	 */
	void Prepare();
	void Clear();
	/**
	 * @return `true` if @link Prepare @endlink has been called for the current map.
	 */
	bool IsPrepared() const { return m_Prepared; }
	/**
	 * @return `true` if the current map can be drawn in 3D.
	 */
	bool IsReady() const { return m_Ready; }

	/**
	 * @param Index Index of the layer in the map.
	 */
	const CLayerInfo *LayerInfo(int Index) const;
	/**
	 * @return `true` if some of the terrain is drawn in front of the tees in 2D.
	 */
	bool CoversTees() const;
	/**
	 * Tells which kinds of terrain that need special care there can be in a part of the map.
	 *
	 * @param TopLeft Top left corner of the part.
	 * @param BottomRight Bottom right corner of the part.
	 *
	 * @return @link Map3DFlag::TRANSLUCENT @endlink, @link Map3DFlag::HALF_TRANSLUCENT @endlink and @link Map3DFlag::DARK @endlink.
	 */
	uint8_t TerrainFlags(vec2 TopLeft, vec2 BottomRight) const;

private:
	bool m_Prepared = false;
	bool m_Ready = false;
	std::vector<CLayerInfo> m_vLayerInfos;
	/**
	 * The kinds of terrain in each block of the map, see @link TerrainFlags @endlink.
	 */
	std::vector<uint8_t> m_vBlockFlags;
	int m_NumBlocksX = 0;
	int m_NumBlocksY = 0;
};

#endif
