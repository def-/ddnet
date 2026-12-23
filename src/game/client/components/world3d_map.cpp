#include "world3d_map.h"

#include "world3d_shape.h"

#include <base/color.h>
#include <base/log.h>
#include <base/math.h>
#include <base/str.h>
#include <base/time.h>

#include <engine/graphics.h>
#include <engine/graphics3d.h>
#include <engine/image.h>
#include <engine/map.h>
#include <engine/storage.h>

#include <game/client/gameclient.h>
#include <game/layers.h>
#include <game/map/render_map.h>
#include <game/mapitems.h>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>

static constexpr float TILE_SIZE = 32.0f;
static constexpr uint8_t NO_LAYER = 255;
static constexpr int MAX_AREA_BITS = 16;
static constexpr size_t MAX_MAP_CELLS = 16 * 1024 * 1024; // the analysis of larger maps would need too much memory
static constexpr size_t MAX_AREA_SEARCH_CELLS = 8 * 1024 * 1024;
static constexpr int BLOCK_SIZE = 16; // see CWorld3DMap::m_vBlockFlags

/**
 * Average look of a tile of a tileset.
 */
class CTileLook
{
public:
	/**
	 * Part of the pixels that are opaque.
	 */
	float m_Opacity = 1.0f;
	/**
	 * What is behind the tile cannot be seen, unlike for shadows and glass.
	 */
	bool m_IsOpaque = true;
	/**
	 * At least about half of the place is covered by something opaque. Many large blocks end in the middle of a tile.
	 */
	bool m_CoversHalf = true;
	bool m_IsShadow = false;
	/**
	 * Average alpha of the pixels that are not empty.
	 */
	float m_FilledAlpha = 1.0f;
	/**
	 * Filled at the bottom and empty at the top.
	 */
	bool m_IsFringe = false;
	ColorRGBA m_Color = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	/**
	 * Only rounds off the edge between other tiles.
	 */
	bool m_IsCornerPiece = false;
	/**
	 * Index of the shape of the tile, or `NO_SHAPE` if all of it is filled.
	 */
	int m_Shape = NO_SHAPE;
	static constexpr int NO_SHAPE = -1;
	/**
	 * Average colors next to the sides of the tile.
	 */
	std::array<ColorRGBA, (size_t)ESide::NUM> m_aSides;

	/**
	 * Changes the look to the one of a tile that is drawn with this color.
	 */
	void Multiply(const ColorRGBA &Color)
	{
		m_Opacity *= Color.a;
		m_IsOpaque &= Color.a > 0.8f;
		m_CoversHalf &= Color.a > 0.8f;
		m_FilledAlpha *= Color.a;
		m_Color = m_Color.Multiply(Color);
		for(ColorRGBA &Side : m_aSides)
			Side = Side.Multiply(Color);
	}

	/**
	 * @return `false` for tiles that show nothing or almost nothing.
	 */
	bool IsVisible() const { return std::max(m_Opacity, m_Color.a) > 0.04f; }
	/**
	 * @return Average color next to a side of the tile when it is drawn with these flags.
	 */
	const ColorRGBA &SideColor(ESide Side, int TileFlags) const
	{
		static constexpr std::array<ESide, (size_t)ESide::NUM> ROTATED_SIDES = {ESide::BOTTOM, ESide::TOP, ESide::LEFT, ESide::RIGHT};
		if(TileFlags & TILEFLAG_ROTATE)
			Side = ROTATED_SIDES[(size_t)Side];
		const bool IsFlipped = (TileFlags & (Side == ESide::LEFT || Side == ESide::RIGHT ? TILEFLAG_XFLIP : TILEFLAG_YFLIP)) != 0;
		return m_aSides[IsFlipped ? (size_t)OppositeSide(Side) : (size_t)Side];
	}
};

using TTileLooks = std::array<CTileLook, 256>;

/**
 * Collects all pixels of a tile to find out what it looks like.
 */
class CTileMeasure
{
public:
	/**
	 * Has to be called for all rows of the tile.
	 *
	 * @param pPixels Colors of the pixels in RGBA format.
	 * @param NumPixels Number of pixels in the row. Some tiles have none if the image is very narrow.
	 * @param PosY Vertical position of the row in the tile, which has the size 1.
	 */
	void AddRow(const uint8_t *pPixels, int NumPixels, float PosY)
	{
		if(NumPixels <= 0)
			return;
		std::array<int64_t, 3> aColor = {0, 0, 0};
		int64_t SumAlpha = 0;
		int MaxAlpha = 0;
		int NumFilled = 0;
		int NumOpaque = 0;
		int NumCovered = 0;
		for(int i = 0; i < NumPixels; ++i)
		{
			const uint8_t *pPixel = &pPixels[i * 4];
			const int Alpha = pPixel[3];
			for(size_t Channel = 0; Channel < aColor.size(); ++Channel)
				aColor[Channel] += pPixel[Channel] * Alpha;
			SumAlpha += Alpha;
			MaxAlpha = std::max(MaxAlpha, Alpha);
			NumFilled += Alpha > 12;
			NumOpaque += Alpha > 127;
			NumCovered += Alpha > 200;
		}
		for(size_t Channel = 0; Channel < aColor.size(); ++Channel)
			m_aColor[Channel] += aColor[Channel];
		const int BorderSize = std::max(NumPixels / 8, 1);
		m_aSides[(size_t)ESide::LEFT].Add(pPixels, BorderSize);
		m_aSides[(size_t)ESide::RIGHT].Add(pPixels + (NumPixels - BorderSize) * 4, BorderSize);
		if(PosY < 0.125f)
			m_aSides[(size_t)ESide::TOP].Add(pPixels, NumPixels);
		else if(PosY > 0.875f)
			m_aSides[(size_t)ESide::BOTTOM].Add(pPixels, NumPixels);
		m_Num += NumPixels;
		m_Alpha += SumAlpha;
		m_MaxAlpha = std::max(m_MaxAlpha, MaxAlpha);
		m_NumFilled += NumFilled;
		m_NumOpaque += NumOpaque;
		m_NumCovered += NumCovered;
		if(PosY < 0.35f)
		{
			m_NumOpaqueTop += NumOpaque;
			m_NumTop += NumPixels;
		}
		else if(PosY > 0.88f)
		{
			m_NumOpaqueBottom += NumOpaque;
			m_NumBottom += NumPixels;
		}
	}

	bool IsPartlyFilled() const { return m_Alpha > 0 && m_Alpha < m_Num * m_MaxAlpha * 0.97f; }

	CTileLook Look() const
	{
		CTileLook Look;
		Look.m_Opacity = m_Num > 0 ? m_NumOpaque / (float)m_Num : 0.0f;
		Look.m_IsOpaque = m_NumCovered * 2 > m_Num;
		Look.m_CoversHalf = m_NumCovered > m_Num * 0.4f;
		Look.m_FilledAlpha = m_NumFilled > 0 ? std::min(m_Alpha / (m_NumFilled * 255.0f), 1.0f) : 0.0f;
		Look.m_IsFringe = m_NumTop > 0 && m_NumBottom > 0 && m_NumOpaqueTop < m_NumTop * 0.2f && m_NumOpaqueBottom > m_NumBottom * 0.9f;
		const float Weight = 1.0f / (std::max(m_Alpha, (int64_t)1) * 255.0f);
		Look.m_Color = ColorRGBA(m_aColor[0] * Weight, m_aColor[1] * Weight, m_aColor[2] * Weight, m_Num > 0 ? m_Alpha / (m_Num * 255.0f) : 0.0f);
		Look.m_IsShadow = !Look.m_IsOpaque && std::max({Look.m_Color.r, Look.m_Color.g, Look.m_Color.b}) < 0.05f;
		for(size_t Side = 0; Side < m_aSides.size(); ++Side)
			Look.m_aSides[Side] = m_aSides[Side].Average();
		return Look;
	}

private:
	/**
	 * Average color of some of the pixels.
	 */
	class CAverage
	{
	public:
		void Add(const uint8_t *pPixels, int NumPixels)
		{
			for(int i = 0; i < NumPixels; ++i)
			{
				const int Alpha = pPixels[i * 4 + 3];
				for(size_t Channel = 0; Channel < m_aColor.size(); ++Channel)
					m_aColor[Channel] += pPixels[i * 4 + Channel] * Alpha;
				m_Alpha += Alpha;
			}
			m_Num += NumPixels;
		}

		ColorRGBA Average() const
		{
			const float Weight = 1.0f / (std::max(m_Alpha, (int64_t)1) * 255.0f);
			return ColorRGBA(m_aColor[0] * Weight, m_aColor[1] * Weight, m_aColor[2] * Weight, m_Num > 0 ? m_Alpha / (m_Num * 255.0f) : 0.0f);
		}

	private:
		std::array<int64_t, 3> m_aColor = {0, 0, 0};
		int64_t m_Alpha = 0;
		int64_t m_Num = 0;
	};

	std::array<int64_t, 3> m_aColor = {0, 0, 0};
	int64_t m_Num = 0;
	int64_t m_Alpha = 0;
	int m_MaxAlpha = 0;
	int64_t m_NumFilled = 0;
	int64_t m_NumOpaque = 0;
	int64_t m_NumCovered = 0;
	int64_t m_NumOpaqueTop = 0;
	int64_t m_NumTop = 0;
	int64_t m_NumOpaqueBottom = 0;
	int64_t m_NumBottom = 0;
	std::array<CAverage, (size_t)ESide::NUM> m_aSides;
};

/**
 * Measures all tiles of a tileset.
 *
 * @param pData Pixels of the image in RGBA format.
 * @param Width Width of the image.
 * @param Height Height of the image.
 * @param vShapes The shapes of the tiles that are only partly filled are added here.
 */
static TTileLooks MeasureTiles(const uint8_t *pData, int Width, int Height, std::vector<CTileShape> &vShapes)
{
	const auto &&FirstPixel = [](int Tile, int Size) { return (int)(((int64_t)Size * Tile + 15) / 16); };
	TTileLooks aLooks;
	for(size_t i = 0; i < aLooks.size(); ++i)
	{
		const ivec2 Tile = ivec2(i % 16, i / 16);
		const ivec2 Start = ivec2(FirstPixel(Tile.x, Width), FirstPixel(Tile.y, Height));
		const ivec2 Size = ivec2(FirstPixel(Tile.x + 1, Width), FirstPixel(Tile.y + 1, Height)) - Start;
		const auto &&Row = [&](int y) { return &pData[((size_t)y * Width + Start.x) * 4]; };
		CTileMeasure Measure;
		for(int y = Start.y; y < Start.y + Size.y; ++y)
			Measure.AddRow(Row(y), Size.x, (y + 0.5f) * 16.0f / Height - Tile.y);
		aLooks[i] = Measure.Look();
		if(!Measure.IsPartlyFilled())
			continue;
		CTileShape Shape;
		Shape.Measure(Row(Start.y), Size.x, Size.y, Width);
		aLooks[i].m_IsCornerPiece = Shape.IsCornerPiece();
		aLooks[i].m_Shape = vShapes.size();
		vShapes.push_back(Shape);
	}
	return aLooks;
}

/**
 * Everything together that can be seen at a tile in 2D.
 */
class CVisibleTile
{
public:
	/**
	 * Has to be called for the tiles of all layers from the back to the front.
	 *
	 * @param Look What the tile looks like.
	 * @param TileFlags Tells how the tile is rotated and mirrored.
	 * @param IsLarge `false` for small things on top of the terrain or a wall.
	 */
	void AddTile(const CTileLook &Look, int TileFlags, bool IsLarge)
	{
		for(size_t i = 0; i < m_aSides.size(); ++i)
		{
			CSide &Side = m_aSides[i];
			const ColorRGBA &Color = Look.SideColor((ESide)i, TileFlags);
			if(m_IsEmpty || IsLarge)
				Side.m_HasOutline |= Color.a < Look.m_Color.a - 0.1f || !IsSimilar(Color, Look.m_Color, 0.25f, 0.02f);
			else if(Color.a < Look.m_FilledAlpha * 0.85f)
				continue; // most of the side can still be seen
			const float Alpha = Color.a + Side.m_Color.a * (1.0f - Color.a);
			const auto &&Mix = [&](float Above, float Below) { return (Above * Color.a + Below * Side.m_Color.a * (1.0f - Color.a)) / Alpha; };
			if(Alpha > 0.0f)
				Side.m_Color = ColorRGBA(Mix(Color.r, Side.m_Color.r), Mix(Color.g, Side.m_Color.g), Mix(Color.b, Side.m_Color.b), Alpha);
		}
		m_IsEmpty = false;
	}

	/**
	 * @param Side A side of the tile.
	 * @param Other What is next to this side of the tile.
	 * @return `true` if no edge can be seen between both tiles.
	 */
	bool IsSeamless(ESide Side, const CVisibleTile &Other) const
	{
		const CSide &A = m_aSides[(size_t)Side];
		const CSide &B = Other.m_aSides[(size_t)OppositeSide(Side)];
		return !A.m_HasOutline && !B.m_HasOutline && std::min(A.m_Color.a, B.m_Color.a) > 0.1f && absolute(A.m_Color.a - B.m_Color.a) <= 0.02f && IsSimilar(A.m_Color, B.m_Color, 0.055f, 0.004f);
	}

	/**
	 * @return `true` if something ends in this tile.
	 */
	bool HasOutline() const
	{
		return std::any_of(m_aSides.begin(), m_aSides.end(), [&](const CSide &Side) {
			return Side.m_HasOutline || absolute(Side.m_Color.a - m_aSides[0].m_Color.a) > 0.1f || !IsSimilar(Side.m_Color, m_aSides[0].m_Color, 0.25f, 0.02f);
		});
	}

private:
	static bool IsSimilar(const ColorRGBA &A, const ColorRGBA &B, float RelativeDifference, float AbsoluteDifference)
	{
		const float MaxDifference = RelativeDifference * std::max({A.r, A.g, A.b, B.r, B.g, B.b}) + AbsoluteDifference;
		return absolute(A.r - B.r) <= MaxDifference && absolute(A.g - B.g) <= MaxDifference && absolute(A.b - B.b) <= MaxDifference;
	}

	class CSide
	{
	public:
		/**
		 * Average color next to this side.
		 */
		ColorRGBA m_Color = ColorRGBA(0.0f, 0.0f, 0.0f, 0.0f);
		/**
		 * What the tile shows ends before this side, or it has another color there.
		 */
		bool m_HasOutline = false;
	};
	std::array<CSide, (size_t)ESide::NUM> m_aSides;
	bool m_IsEmpty = true;
};

/**
 * What is seen at a place in 2D.
 */
class CSurface
{
public:
	/**
	 * Has to be called for the tiles of all layers from the back to the front.
	 *
	 * @param Look What the tile looks like.
	 * @param LayerIndex Index of the layer in the list of all layers.
	 * @param Layer The same, but not larger than `NO_LAYER`.
	 * @param Tile The tile itself.
	 */
	void AddTile(const CTileLook &Look, uint16_t LayerIndex, uint8_t Layer, const CTile &Tile)
	{
		const uint8_t Flags = Tile.m_Flags & (TILEFLAG_XFLIP | TILEFLAG_YFLIP | TILEFLAG_ROTATE);
		if(Look.m_IsOpaque && Look.m_Opacity >= 0.85f)
			CoverAll(LayerIndex, Tile.m_Index, Flags);
		else if(std::max(Look.m_Opacity, Look.m_Color.a) > 0.04f)
			AddDetail((LayerIndex * 256 + Tile.m_Index) * 16 + Flags + 1);

		if(Look.m_Opacity >= 0.4f)
		{
			m_Layer = Layer;
			m_LayerCoversMost = Look.m_Opacity >= 0.7f;
		}
		if(!m_IsOpaque && Look.m_Opacity < 0.4f)
			return;
		const std::array<float, 3> aNewColor = {Look.m_Color.r, Look.m_Color.g, Look.m_Color.b};
		const float Alpha = m_IsOpaque ? Look.m_Color.a : 1.0f;
		for(size_t i = 0; i < m_aColor.size(); ++i)
			m_aColor[i] = round_to_int(mix((float)m_aColor[i], aNewColor[i] * 255.0f, Alpha));
		m_IsOpaque |= Look.m_Opacity >= 0.85f;
	}

	/**
	 * Has to be called for the quads between the tiles.
	 *
	 * @param LayerIndex Index of the layer in the list of all layers.
	 * @param Id Is the same at two places if the quad looks the same there.
	 * @param OpaqueColor Set if nothing can be seen anymore of what is behind.
	 */
	void AddQuad(uint16_t LayerIndex, uint32_t Id, const std::optional<std::array<uint8_t, 3>> &OpaqueColor)
	{
		if(OpaqueColor.has_value())
		{
			CoverAll(LayerIndex, 0, 0);
			m_aColor = *OpaqueColor;
		}
		AddDetail(Id);
		m_HasQuads = true;
	}

	/**
	 * @return `true` if the same tiles and quads are visible at both places.
	 */
	bool HasSameContent(const CSurface &Other) const
	{
		return m_CoveredBy == Other.m_CoveredBy && m_CoveredByTile == Other.m_CoveredByTile && m_Details == Other.m_Details;
	}

	/**
	 * @return Is the same for all places where the same tiles are drawn in the same way.
	 */
	uint64_t ContentId() const { return ((((uint64_t)m_CoveredBy << 8 | m_CoveredByTile) << 8 | m_CoveredByFlags) << 32) | m_Details; }

	/**
	 * Index of the topmost layer that covers everything behind it, or `NOT_COVERED`.
	 */
	uint16_t m_CoveredBy = NOT_COVERED;
	uint8_t m_CoveredByTile = 0;
	uint8_t m_CoveredByFlags = 0;
	/**
	 * Depends on everything that can be seen in front of this layer.
	 */
	uint32_t m_Details = 0;
	bool m_HasQuads = false;
	static constexpr uint16_t NOT_COVERED = 0xffff;

	/**
	 * @return `true` if nothing can be seen of a layer here, because of another one in front of it.
	 */
	bool IsCovered(size_t LayerIndex) const { return m_CoveredBy != NOT_COVERED && m_CoveredBy > LayerIndex; }

	bool IsOpaque() const { return m_IsOpaque; }
	/**
	 * @return `true` if this is almost black, see @link Map3DFlag::DARK @endlink.
	 */
	bool IsDark() const { return (m_Layer != NO_LAYER || m_CoveredBy != NOT_COVERED) && std::max({m_aColor[0], m_aColor[1], m_aColor[2]}) < 64; }

	/**
	 * @return The topmost layer that covers a large part of the tile, or `NO_LAYER`.
	 */
	uint8_t Layer() const { return m_Layer; }

	/**
	 * @return `true` if both places look like parts of the same surface.
	 */
	bool IsSameSurface(const CSurface &Other) const
	{
		static constexpr int MAX_DIFFERENCE = 12;
		// the tiles at the edges often look different, but they are in the same layer
		if(m_Layer == Other.m_Layer && (m_IsOpaque || m_LayerCoversMost))
			return true;
		if(!m_IsOpaque || !Other.m_IsOpaque)
			return false;
		for(size_t i = 0; i < m_aColor.size(); ++i)
		{
			if(absolute(m_aColor[i] - Other.m_aColor[i]) > MAX_DIFFERENCE)
				return false;
		}
		return true;
	}

private:
	void CoverAll(uint16_t LayerIndex, uint8_t Tile, uint8_t Flags)
	{
		m_CoveredBy = LayerIndex;
		m_CoveredByTile = Tile;
		m_CoveredByFlags = Flags;
		m_Details = 0;
		m_HasQuads = false;
	}
	void AddDetail(uint32_t Id) { m_Details = (std::rotl(m_Details, 5) ^ Id) * 0x9E3779B1u; }

	bool m_IsOpaque = false;
	uint8_t m_Layer = NO_LAYER;
	bool m_LayerCoversMost = false;
	std::array<uint8_t, 3> m_aColor = {0, 0, 0};
};

/**
 * A layer that is part of the world and shows no entities. Its tiles are the ones that are seen at the middle
 * of each tile of the game. The tiles at the border of the layer are repeated outside of it.
 */
class CWorldLayer
{
public:
	CWorld3DMap::CLayerInfo *m_pInfo = nullptr;
	const CMapItemLayer *m_pLayer = nullptr;
	TTileLooks m_aLooks;
	/**
	 * Number of tiles that are far away from the edge of what the layer shows.
	 */
	size_t m_NumInside = 0;

	int Image() const
	{
		return m_pLayer->m_Type == LAYERTYPE_TILES ? reinterpret_cast<const CMapItemLayerTilemap *>(m_pLayer)->m_Image : reinterpret_cast<const CMapItemLayerQuads *>(m_pLayer)->m_Image;
	}

	void SetTiles(const CTile *pTiles, const CMapItemLayerTilemap *pTilemap, int Width)
	{
		m_pTiles = pTiles;
		m_Width = pTilemap->m_Width;
		m_Height = pTilemap->m_Height;
		m_vColumns.resize(Width);
		for(int x = 0; x < Width; ++x)
			m_vColumns[x] = LayerCoordinate(x + 0.5f, m_pInfo->m_pGroup->m_OffsetX, m_Width);
	}

	/**
	 * Has to be `true` to use the functions below.
	 */
	bool HasTiles() const { return m_pTiles != nullptr; }
	/**
	 * @return `true` if the tiles are drawn between the ones of the game.
	 */
	bool IsShifted() const { return m_pInfo->m_pGroup->m_OffsetX % 32 != 0 || m_pInfo->m_pGroup->m_OffsetY % 32 != 0; }
	const CTile *Row(int y) const { return m_pTiles + (size_t)LayerCoordinate(y + 0.5f, m_pInfo->m_pGroup->m_OffsetY, m_Height) * m_Width; }
	int Column(int x) const { return m_vColumns[x]; }
	const CTile &Tile(ivec2 Pos) const { return Row(Pos.y)[Column(Pos.x)]; }
	const CTileLook &Look(ivec2 Pos) const { return m_aLooks[Tile(Pos).m_Index]; }
	/**
	 * @return `true` if something of the layer can be seen at a tile of the game. Parts of up to four tiles are there if the layer is shifted.
	 */
	bool IsVisibleAt(ivec2 Pos) const
	{
		const auto &&IsVisible = [&](float PartX, float PartY) {
			const int TileX = LayerCoordinate(Pos.x + PartX, m_pInfo->m_pGroup->m_OffsetX, m_Width);
			const int TileY = LayerCoordinate(Pos.y + PartY, m_pInfo->m_pGroup->m_OffsetY, m_Height);
			return m_aLooks[m_pTiles[(size_t)TileY * m_Width + TileX].m_Index].IsVisible();
		};
		static constexpr float LAST_PIXEL = 1.0f - 1.0f / TILE_SIZE;
		if(!IsShifted())
			return Look(Pos).IsVisible();
		return IsVisible(0.0f, 0.0f) || IsVisible(LAST_PIXEL, 0.0f) || IsVisible(0.0f, LAST_PIXEL) || IsVisible(LAST_PIXEL, LAST_PIXEL);
	}

private:
	/**
	 * @return Row or column of the layer at a position in the game.
	 */
	static int LayerCoordinate(float GameCoordinate, float GroupOffset, int LayerSize)
	{
		return std::clamp(std::floor(GameCoordinate + GroupOffset / TILE_SIZE), 0.0f, LayerSize - 1.0f);
	}

	const CTile *m_pTiles = nullptr;
	int m_Width = 0;
	int m_Height = 0;
	std::vector<int> m_vColumns;
};

/**
 * Goes through the map step by step. Every step needs the results of the ones before it.
 */
class CMapAnalysis
{
public:
	using EPlace = CWorld3DMap::EPlace;
	using EKind = CWorld3DMap::EKind;
	using EArea = CWorld3DMap::EArea;
	using CLayerPart = CWorld3DMap::CLayerPart;
	using CLayerInfo = CWorld3DMap::CLayerInfo;

	CMapAnalysis(IGraphics *pGraphics, IMap *pMap, const CLayers *pLayers);
	void Run();
	void LogResult(std::chrono::nanoseconds Duration) const;

	int m_Width;
	int m_Height;
	// they belong to the graphics afterwards
	C3DCell *m_pCells;
	uint8_t *m_pFreezeColors;
	uint8_t *m_pFreezeShapes;
	std::vector<CLayerInfo> m_vLayerInfos;
	int m_NumBlocksX;
	int m_NumBlocksY;
	std::vector<uint8_t> m_vBlockFlags;

private:
	enum class EAccess : uint8_t
	{
		UNKNOWN,
		REACHABLE, // a tee or an item can get here
		BLOCKED, // nobody can pass, because everybody is teleported away
	};

	/**
	 * How often the tiles of a layer are used at different places.
	 */
	class CTileCounts
	{
	public:
		size_t m_Num = 0;
		size_t m_NumSolid = 0;
		size_t m_NumFreeze = 0;
		// only tiles that are not covered by a layer in front of them
		size_t m_NumVisible = 0;
		size_t m_NumVisibleSolid = 0;
		size_t m_NumInside = 0; // far away from the edge of what the layer shows
		// only tiles on top of translucent terrain
		size_t m_NumOnTranslucent = 0;
		size_t m_NumLines = 0; // tiles with at most a line along their edges
		// for each tile of the tileset, only at places that are not solid
		std::array<size_t, 256> m_aNumOpen = {};
		std::array<size_t, 256> m_aNumFreeze = {};
	};

	/**
	 * A layer that shows where freeze is.
	 */
	class CFreezeArt
	{
	public:
		size_t m_LayerIndex;
		/**
		 * Most of what the layer shows is freeze.
		 */
		bool m_IsFreezeLayer = false;
		std::bitset<256> m_ShowsFreeze; // for each tile of the tileset
		std::bitset<256> m_HasOutline; // tiles that only fill a part of a place and have a clear shape
		std::bitset<256> m_IsFilled; // tiles that fill all of it
	};

	class CTopLayer
	{
	public:
		uint8_t m_Layer = NO_LAYER;
		bool m_IsOpaque = false;
		bool m_IsShadow = false;
	};

	enum class ECell
	{
		SOLID,
		FREEZE,
		OPEN,
		NUM,
	};

	/**
	 * The edges between an area and cells of one kind.
	 */
	class CEdges
	{
	public:
		size_t m_NumVisible = 0;
		/**
		 * Only the ones next to a cell of the area where a tee can get.
		 */
		size_t m_NumVisibleReachable = 0;
		size_t m_NumInvisible = 0;
		/**
		 * A cell at an invisible edge.
		 */
		size_t m_Source = 0;
	};
	using TEdges = std::array<CEdges, (size_t)ECell::NUM>;

	void PlaceLayers();
	void ReadGameTiles();
	void LoadLayers();
	void FindSurfaces();
	/**
	 * Makes the inside of terrain solid that is hollow. Nobody can get there, and it looks like the
	 * terrain around it in 2D.
	 */
	void FillHollowTerrain();
	/**
	 * Finds out what the layers show.
	 */
	void AnalyzeLayers();
	/**
	 * Some maps draw freeze with tiles that also cover other places, for example with everything that is
	 * dark. It looks the same in 2D, so all of it is shown as freeze if its edges are mostly the ones of freeze.
	 */
	void AddWideFreeze();
	/**
	 * Makes places solid that cannot be seen in 2D: everything behind the layers that cover large areas
	 * in front of the tees, and connected places that are covered by the terrain, for example closed holes
	 * and secret ways. The latter stay as they are if they are open on most sides.
	 */
	void FillHiddenPlaces();
	/**
	 * Nobody can see in 2D where something is solid that looks the same everywhere. The edges between
	 * solid and other tiles must not be recognizable in 3D either at such places.
	 */
	void RemoveInvisibleEdges();
	void FinishCells();
	/**
	 * Decides how far away everything is that is behind the tees and does not belong to the terrain.
	 */
	void FindDepths();
	/**
	 * Freeze has the same shape as what is seen of it in 2D. It can also be seen next to the tiles of the
	 * game when it has round corners for example.
	 */
	void FindFreezeShapes();

	void AddQuadSurfaces(size_t LayerIndex);
	void FindVisibleTiles();
	CTileCounts CountTiles(size_t LayerIndex) const;
	void AnalyzeQuads(const CWorldLayer &Layer) const;
	void AnalyzeTiles(const CWorldLayer &Layer, const CTileCounts &Counts) const;
	void AddFreezeArt(size_t LayerIndex, const CTileCounts &Counts);
	void FindOutlines(CFreezeArt &Art);
	/**
	 * @return `true` if the inside of freeze is not filled, because the layer shows a pattern.
	 */
	bool IsPattern(const CFreezeArt &Art) const;
	void AddTerrain(size_t LayerIndex, const CTileCounts &Counts);
	/**
	 * Decides where the connected areas of a layer are placed.
	 */
	void FindAreas(const CWorldLayer &Layer, std::vector<EArea> &vAreas) const;
	/**
	 * Finds the places next to the edges of walls and in their holes.
	 */
	void FindWallEdges();
	/**
	 * @return `true` if most of what the quads show is at the edges of walls or behind them.
	 */
	bool AreQuadsAtWall(const CWorldLayer &Layer) const;

	/**
	 * @return Average color of a layer whose color can change over time.
	 */
	ColorRGBA LayerColor(const CMapItemLayerTilemap *pLayer);
	TTileLooks ImageLooks(int Image);
	/**
	 * Counts how many layers use the data of the map.
	 */
	void CountDataUses();
	/**
	 * Unloads data of the map if there are no other layers that use it. Other components have pointers to the data of
	 * layers, and a broken map can use the same data for an image and a layer.
	 *
	 * @param DataIndex Index of the data in the map.
	 * @param MaxUses Number of layers that do not need the data anymore.
	 */
	void UnloadData(int DataIndex, int MaxUses);
	/**
	 * Unloads the tiles of the layers. They are not needed anymore after they have been uploaded to the graphics card.
	 */
	void UnloadTiles();
	const char *ImageName(int Image) const;
	bool IsText(int Image) const;
	bool IsGrass(int Image) const;
	std::span<const CQuad> Quads(const CWorldLayer &Layer) const;
	/**
	 * @return `true` if most of the area of the quads is covered by ones that are large in both directions.
	 */
	bool HasLargeQuads(const CWorldLayer &Layer) const;
	/**
	 * Calls a function with the index of each cell whose middle is covered by a quad.
	 */
	template<typename TFunction>
	void ForEachCellOfQuad(const CQuad &Quad, const CMapItemGroup *pGroup, TFunction &&Function) const;

	size_t CellIndex(ivec2 Pos) const { return (size_t)Pos.y * m_Width + Pos.x; }
	ivec2 CellPos(size_t Index) const { return ivec2(Index % m_Width, Index / m_Width); }
	/**
	 * @return The side of a cell at which another cell is.
	 */
	static ESide SideTo(size_t Index, size_t NextIndex)
	{
		if(NextIndex == Index + 1)
			return ESide::RIGHT;
		if(NextIndex + 1 == Index)
			return ESide::LEFT;
		return NextIndex > Index ? ESide::BOTTOM : ESide::TOP;
	}
	/**
	 * @return `true` if it is known that no edge can be seen in 2D between two places next to each other.
	 */
	bool LooksTheSame(size_t IndexA, size_t IndexB) const;
	/**
	 * @return `true` if two cells next to each other look the same and nothing ends in them. Many walls end with
	 *         grass or round corners in the open cells next to them, so their edges can be seen there.
	 */
	bool GoesOn(size_t Index, size_t Next) const;
	TEdges CountEdges(const std::vector<ivec2> &vPositions) const;
	/**
	 * @param vPositions Positions of the area.
	 * @param MaxNum The search stops when this number of cells is reached.
	 * @return All freeze that is connected to an area and looks the same.
	 */
	std::vector<ivec2> FreezeNextTo(const std::vector<ivec2> &vPositions, size_t MaxNum) const;
	/**
	 * Makes cells the same as another cell that looks like them in 2D.
	 */
	void CopyCell(size_t Source, const std::vector<ivec2> &vPositions);
	bool IsSolid(size_t Index) const { return (m_pCells[Index].m_Flags & Map3DFlag::SOLID) != 0; }
	bool IsFreeze(size_t Index) const { return (m_pCells[Index].m_Flags & Map3DFlag::FREEZE) != 0; }
	static bool IsTranslucent(float TerrainAlpha) { return TerrainAlpha > 0.05f && TerrainAlpha < 0.85f; }
	/**
	 * Calls a function for all tiles that show freeze at a place, or that look like it.
	 */
	template<typename TFunction>
	void ForEachFreezeTile(ivec2 Pos, TFunction &&Function) const;
	/**
	 * @return Index of the shape of these tiles together.
	 */
	uint8_t FreezeShape(ivec2 Pos);
	void AddFreezeColor(size_t Index, const ColorRGBA &Above);
	/**
	 * @param Index Index of the cell at the place.
	 * @param Cover Index of the layer that covers most of the place.
	 * @return Index of the layer where the front side of the place has to start when it is solid.
	 */
	uint8_t FrontSideLayer(size_t Index, size_t Cover) const;
	ECell CellKind(size_t Index) const { return IsSolid(Index) ? ECell::SOLID : (IsFreeze(Index) ? ECell::FREEZE : ECell::OPEN); }
	/**
	 * Calls a function with the position and the index of all neighbors of a cell.
	 */
	template<typename TFunction>
	void ForEachNeighbor(ivec2 Pos, TFunction &&Function) const
	{
		for(const ivec2 &Way : {ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1)})
		{
			const ivec2 Next = Pos + Way;
			if(Next.x >= 0 && Next.y >= 0 && Next.x < m_Width && Next.y < m_Height)
				Function(Next, CellIndex(Next));
		}
	}
	/**
	 * Calls a function for each area of connected cells.
	 *
	 * @param IsPart Tells if the cell with an index belongs to an area.
	 * @param IsSameArea Tells if two cells next to each other belong to the same area. Both are part of one.
	 * @param Function Is called with all positions of an area. It may change these cells.
	 */
	template<typename TIsPart, typename TIsSameArea, typename TFunction>
	void ForEachArea(TIsPart &&IsPart, TIsSameArea &&IsSameArea, TFunction &&Function) const
	{
		std::vector<bool> vVisited(m_NumCells, false);
		std::vector<ivec2> vPositions;
		for(int y = 0; y < m_Height; ++y)
		{
			for(int x = 0; x < m_Width; ++x)
			{
				const ivec2 Start = ivec2(x, y);
				if(vVisited[CellIndex(Start)] || !IsPart(CellIndex(Start)))
					continue;
				vPositions.assign(1, Start);
				vVisited[CellIndex(Start)] = true;
				size_t NumChecked = 0;
				while(NumChecked < vPositions.size())
				{
					const ivec2 Pos = vPositions[NumChecked];
					++NumChecked;
					ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
						if(vVisited[Index] || !IsPart(Index) || !IsSameArea(CellIndex(Pos), Index))
							return;
						vVisited[Index] = true;
						vPositions.push_back(Next);
					});
				}
				Function(vPositions);
			}
		}
	}

	IGraphics *m_pGraphics;
	IMap *m_pMap;
	const CLayers *m_pLayers;
	CMapBasedEnvelopePointAccess m_EnvelopePoints;
	std::map<int, int> m_DataUses; // number of layers that use the data with an index

	size_t m_NumCells;
	std::vector<EAccess> m_vAccess;
	std::vector<CWorldLayer> m_vLayers; // from the back to the front
	std::vector<CSurface> m_vSurfaces;
	std::vector<CVisibleTile> m_vVisibleTiles; // all different ones
	std::vector<uint32_t> m_vVisibleTileIndices; // for each cell
	static constexpr uint32_t UNKNOWN_TILE = 0xffffffff;
	std::vector<CTopLayer> m_vTopLayers;
	std::vector<float> m_vTerrainAlpha; // of all layers of the terrain together
	std::vector<uint8_t> m_vHiddenBy; // layers of the terrain that cover places that are not solid
	std::vector<CFreezeArt> m_vFreezeArt;
	std::vector<ColorRGBA> m_vFreezeColors;
	std::vector<CTileShape> m_vTileShapes; // of all images
	std::vector<CTileShape> m_vFreezeShapes;
	std::unordered_map<uint64_t, uint8_t> m_FreezeShapeIndices; // for each combination of tiles
	std::vector<EArea> m_vAreasAbove; // of the layers in front of the current one
	std::vector<bool> m_vIsAtWallEdge;
	static constexpr size_t MIN_WALL_SIZE = 30;

	size_t m_NumSolid = 0;
	size_t m_NumFreeze = 0;
	size_t m_NumHollow = 0;
	size_t m_NumWideFreeze = 0;
	size_t m_NumAddedFreeze = 0;
	size_t m_NumHiddenFreeze = 0;
	size_t m_NumFallback = 0;
	size_t m_NumUnknown = 0;
	size_t m_NumExtended = 0;
	size_t m_NumFilled = 0;
	size_t m_NumInvisibleSolid = 0;
	size_t m_NumInvisibleOpen = 0;
	size_t m_NumTranslucent = 0;
	size_t m_NumHalfTranslucent = 0;
};

CMapAnalysis::CMapAnalysis(IGraphics *pGraphics, IMap *pMap, const CLayers *pLayers) :
	m_Width(pLayers->GameLayer()->m_Width),
	m_Height(pLayers->GameLayer()->m_Height),
	m_NumBlocksX((m_Width + BLOCK_SIZE - 1) / BLOCK_SIZE),
	m_NumBlocksY((m_Height + BLOCK_SIZE - 1) / BLOCK_SIZE),
	m_pGraphics(pGraphics),
	m_pMap(pMap),
	m_pLayers(pLayers),
	m_EnvelopePoints(pMap),
	m_NumCells((size_t)m_Width * m_Height)
{
	m_pCells = static_cast<C3DCell *>(malloc(m_NumCells * sizeof(C3DCell)));
	m_pFreezeColors = static_cast<uint8_t *>(malloc(m_NumCells * 4));
	m_pFreezeShapes = static_cast<uint8_t *>(calloc((size_t)Freeze3DShape::PICTURE_SIZE * Freeze3DShape::PICTURE_SIZE, 1));
	m_vBlockFlags.resize((size_t)m_NumBlocksX * m_NumBlocksY, 0);
	m_vAccess.resize(m_NumCells, EAccess::UNKNOWN);
	m_vSurfaces.resize(m_NumCells);
	m_vTopLayers.resize(m_NumCells);
	m_vTerrainAlpha.resize(m_NumCells, 0.0f);
	m_vHiddenBy.resize(m_NumCells, NO_LAYER);
	m_vFreezeColors.resize(m_NumCells, ColorRGBA(0.0f, 0.0f, 0.0f, 0.0f));
}

void CMapAnalysis::Run()
{
	PlaceLayers();
	CountDataUses();
	ReadGameTiles();
	LoadLayers();
	FindSurfaces();
	// the inside of thick terrain has to be solid before anything else is decided
	FillHollowTerrain();
	AnalyzeLayers();
	AddWideFreeze();
	FillHiddenPlaces();
	FindVisibleTiles();
	RemoveInvisibleEdges();
	FinishCells();
	FindDepths();
	FindFreezeShapes();
	UnloadTiles();
}

void CMapAnalysis::LogResult(std::chrono::nanoseconds Duration) const
{
	log_debug("world3d", "Prepared map '%s' in %.1f ms. Size=%dx%d Layers=%" PRIzu " Solid=%" PRIzu " Fallback=%" PRIzu " Unknown=%" PRIzu " Extended=%" PRIzu " Filled=%" PRIzu " Invisible=%" PRIzu "+%" PRIzu " Translucent=%" PRIzu "+%" PRIzu " Hollow=%" PRIzu " Freeze=%" PRIzu " Wide=%" PRIzu " Added=%" PRIzu " Shapes=%" PRIzu " Hidden=%" PRIzu,
		m_pMap->BaseName(), std::chrono::duration<float, std::milli>(Duration).count(), m_Width, m_Height, m_vLayers.size(), m_NumSolid, m_NumFallback, m_NumUnknown, m_NumExtended, m_NumFilled, m_NumInvisibleSolid, m_NumInvisibleOpen, m_NumTranslucent, m_NumHalfTranslucent, m_NumHollow, m_NumFreeze, m_NumWideFreeze, m_NumAddedFreeze, m_vFreezeShapes.size(), m_NumHiddenFreeze);
}

void CMapAnalysis::PlaceLayers()
{
	m_vLayerInfos.resize(m_pLayers->NumLayers());

	// Find the game layer and the last group before it that does not move with the world. Everything
	// up to this group is covered by it, so it is drawn like in 2D.
	int GameGroup = -1;
	int GameLayer = -1;
	int LastBackgroundGroup = -1;
	const auto &&IsWorldGroup = [](const CMapItemGroup *pGroup) { return pGroup->m_ParallaxX == 100 && pGroup->m_ParallaxY == 100; };
	for(int GroupIndex = 0; GroupIndex < m_pLayers->NumGroups() && GameGroup == -1; ++GroupIndex)
	{
		const CMapItemGroup *pGroup = m_pLayers->GetGroup(GroupIndex);
		if(pGroup == nullptr)
			continue;
		if(!IsWorldGroup(pGroup) && pGroup->m_NumLayers > 0)
			LastBackgroundGroup = GroupIndex;
		for(int LayerIndex = 0; LayerIndex < pGroup->m_NumLayers; ++LayerIndex)
		{
			const CMapItemLayer *pLayer = m_pLayers->GetLayer(pGroup->m_StartLayer + LayerIndex);
			if(pLayer->m_Type == LAYERTYPE_TILES && (reinterpret_cast<const CMapItemLayerTilemap *>(pLayer)->m_Flags & TILESLAYERFLAG_GAME))
			{
				GameGroup = GroupIndex;
				GameLayer = pGroup->m_StartLayer + LayerIndex;
				break;
			}
		}
	}
	if(LastBackgroundGroup == GameGroup)
		LastBackgroundGroup = GameGroup - 1;

	bool HasForeground = false;
	for(int GroupIndex = 0; GroupIndex < m_pLayers->NumGroups(); ++GroupIndex)
	{
		const CMapItemGroup *pGroup = m_pLayers->GetGroup(GroupIndex);
		if(pGroup == nullptr)
			continue;
		for(int LayerIndex = 0; LayerIndex < pGroup->m_NumLayers; ++LayerIndex)
		{
			const int Index = pGroup->m_StartLayer + LayerIndex;
			const bool BeforeGame = GroupIndex < GameGroup || (GroupIndex == GameGroup && Index < GameLayer);
			CLayerInfo &Info = m_vLayerInfos[Index];
			Info.m_pGroup = pGroup;
			if(BeforeGame)
				Info.m_Place = IsWorldGroup(pGroup) && GroupIndex > LastBackgroundGroup ? EPlace::BACK : EPlace::BACKGROUND;
			else
				Info.m_Place = IsWorldGroup(pGroup) ? EPlace::FRONT : EPlace::FOREGROUND;
			const CMapItemLayer *pLayer = m_pLayers->GetLayer(Index);
			Info.m_IsEntities = pLayer->m_Type == LAYERTYPE_TILES && (reinterpret_cast<const CMapItemLayerTilemap *>(pLayer)->m_Flags & (TILESLAYERFLAG_GAME | TILESLAYERFLAG_TELE | TILESLAYERFLAG_SPEEDUP | TILESLAYERFLAG_FRONT | TILESLAYERFLAG_SWITCH | TILESLAYERFLAG_TUNE)) != 0;
			HasForeground |= Info.m_Place == EPlace::FOREGROUND && (pLayer->m_Type == LAYERTYPE_TILES || pLayer->m_Type == LAYERTYPE_QUADS);
			Info.m_IsAfterForeground = HasForeground;
			if(Info.m_Place != EPlace::BACK && Info.m_Place != EPlace::FRONT)
				continue;
			if(Info.m_IsEntities)
			{
				// all of them are in front of the terrain
				Info.m_Index = NO_LAYER;
				continue;
			}
			Info.m_Index = std::min<int>(m_vLayers.size(), NO_LAYER - 1);
			CWorldLayer Layer;
			Layer.m_pInfo = &Info;
			Layer.m_pLayer = pLayer;
			m_vLayers.push_back(Layer);
		}
	}
}

void CMapAnalysis::ReadGameTiles()
{
	const auto &&AddTile = [&](size_t Index, int Tile) {
		if(Tile == TILE_FREEZE || Tile == TILE_DFREEZE || Tile == TILE_LFREEZE)
			m_pCells[Index].m_Flags |= Map3DFlag::FREEZE;
		if(Tile > ENTITY_OFFSET)
			m_vAccess[Index] = EAccess::REACHABLE;
	};

	const CTile *pGameTiles = static_cast<const CTile *>(m_pMap->GetData(m_pLayers->GameLayer()->m_Data));
	for(size_t i = 0; i < m_NumCells; ++i)
	{
		const int Tile = pGameTiles[i].m_Index;
		m_pCells[i].m_Flags = Tile == TILE_SOLID || Tile == TILE_NOHOOK ? Map3DFlag::SOLID : 0;
		m_pCells[i].m_TerrainLayer = NO_LAYER;
		m_pCells[i].m_aAreaBits = {0, 0};
		AddTile(i, Tile);
	}

	const CMapItemLayerTilemap *pFrontLayer = m_pLayers->FrontLayer();
	if(pFrontLayer != nullptr && pFrontLayer->m_Width == m_Width && pFrontLayer->m_Height == m_Height)
	{
		const CTile *pFrontTiles = static_cast<const CTile *>(m_pMap->GetData(pFrontLayer->m_Front));
		for(size_t i = 0; pFrontTiles != nullptr && i < m_NumCells; ++i)
			AddTile(i, pFrontTiles[i].m_Index);
	}

	const CMapItemLayerTilemap *pTeleLayer = m_pLayers->TeleLayer();
	if(pTeleLayer != nullptr && pTeleLayer->m_Width == m_Width && pTeleLayer->m_Height == m_Height)
	{
		const CTeleTile *pTeleTiles = static_cast<const CTeleTile *>(m_pMap->GetData(pTeleLayer->m_Tele));
		for(size_t i = 0; pTeleTiles != nullptr && i < m_NumCells; ++i)
		{
			switch(pTeleTiles[i].m_Type)
			{
			case TILE_TELEOUT:
			case TILE_TELECHECKOUT:
				m_vAccess[i] = EAccess::REACHABLE;
				break;
			case TILE_TELEIN:
			case TILE_TELEINEVIL:
			case TILE_TELECHECKIN:
			case TILE_TELECHECKINEVIL:
				if(m_vAccess[i] == EAccess::UNKNOWN)
					m_vAccess[i] = EAccess::BLOCKED;
				break;
			}
		}
	}
}

void CMapAnalysis::LoadLayers()
{
	std::map<int, TTileLooks> ImageLooksCache;
	for(CWorldLayer &Layer : m_vLayers)
	{
		if(Layer.m_pLayer->m_Type != LAYERTYPE_TILES)
			continue;
		const CMapItemLayerTilemap *pTilemap = reinterpret_cast<const CMapItemLayerTilemap *>(Layer.m_pLayer);
		const CTile *pTiles = static_cast<const CTile *>(m_pMap->GetData(pTilemap->m_Data));
		if(pTiles == nullptr || pTilemap->m_Width <= 0 || pTilemap->m_Height <= 0)
			continue;
		Layer.SetTiles(pTiles, pTilemap, m_Width);

		if(!ImageLooksCache.contains(pTilemap->m_Image))
			ImageLooksCache[pTilemap->m_Image] = ImageLooks(pTilemap->m_Image);
		Layer.m_aLooks = ImageLooksCache[pTilemap->m_Image];
		const ColorRGBA Color = LayerColor(pTilemap);
		for(CTileLook &Look : Layer.m_aLooks)
			Look.Multiply(Color);
		Layer.m_aLooks[TILE_AIR].Multiply(ColorRGBA(1.0f, 1.0f, 1.0f, 0.0f)); // is never drawn
	}
}

void CMapAnalysis::FindSurfaces()
{
	for(size_t LayerIndex = 0; LayerIndex < m_vLayers.size(); ++LayerIndex)
	{
		const CWorldLayer &Layer = m_vLayers[LayerIndex];
		if(Layer.m_pLayer->m_Type == LAYERTYPE_QUADS)
			AddQuadSurfaces(LayerIndex);
		if(!Layer.HasTiles())
			continue;
		for(int y = 0; y < m_Height; ++y)
		{
			const CTile *pRow = Layer.Row(y);
			CSurface *pSurfaceRow = m_vSurfaces.data() + CellIndex(ivec2(0, y));
			for(int x = 0; x < m_Width; ++x)
			{
				const CTile &Tile = pRow[Layer.Column(x)];
				if(Tile.m_Index != TILE_AIR)
					pSurfaceRow[x].AddTile(Layer.m_aLooks[Tile.m_Index], LayerIndex, Layer.m_pInfo->m_Index, Tile);
			}
		}
	}
}

std::span<const CQuad> CMapAnalysis::Quads(const CWorldLayer &Layer) const
{
	if(Layer.m_pLayer->m_Type != LAYERTYPE_QUADS)
		return {};
	const CMapItemLayerQuads *pLayer = reinterpret_cast<const CMapItemLayerQuads *>(Layer.m_pLayer);
	const CQuad *pQuads = static_cast<const CQuad *>(m_pMap->GetDataSwapped(pLayer->m_Data));
	if(pQuads == nullptr)
		return {};
	return std::span(pQuads, (size_t)std::clamp(pLayer->m_NumQuads, 0, m_pMap->GetDataSize(pLayer->m_Data) / (int)sizeof(CQuad)));
}

template<typename TFunction>
void CMapAnalysis::ForEachCellOfQuad(const CQuad &Quad, const CMapItemGroup *pGroup, TFunction &&Function) const
{
	// the position in tiles, where the middle of a tile has an integer position
	std::array<vec2, 4> aPoints;
	for(size_t Point = 0; Point < aPoints.size(); ++Point)
	{
		aPoints[Point] = vec2(fx2f(Quad.m_aPoints[Point].x) - pGroup->m_OffsetX, fx2f(Quad.m_aPoints[Point].y) - pGroup->m_OffsetY) / TILE_SIZE - vec2(0.5f, 0.5f);
	}
	vec2 Min = aPoints[0];
	vec2 Max = aPoints[0];
	for(const vec2 &Point : aPoints)
	{
		Min = vec2(std::min(Min.x, Point.x), std::min(Min.y, Point.y));
		Max = vec2(std::max(Max.x, Point.x), std::max(Max.y, Point.y));
	}
	const ivec2 First = ivec2(std::clamp(std::ceil(Min.x), 0.0f, (float)m_Width), std::clamp(std::ceil(Min.y), 0.0f, (float)m_Height));
	const ivec2 Last = ivec2(std::clamp(std::floor(Max.x), -1.0f, m_Width - 1.0f), std::clamp(std::floor(Max.y), -1.0f, m_Height - 1.0f));

	const auto &&IsInside = [&](vec2 Pos, vec2 A, vec2 B, vec2 C) {
		const auto &&Side = [&](vec2 From, vec2 To) { return (To.x - From.x) * (Pos.y - From.y) - (To.y - From.y) * (Pos.x - From.x); };
		const float SideA = Side(A, B);
		const float SideB = Side(B, C);
		const float SideC = Side(C, A);
		return (SideA >= 0.0f && SideB >= 0.0f && SideC >= 0.0f) || (SideA <= 0.0f && SideB <= 0.0f && SideC <= 0.0f);
	};
	for(int y = First.y; y <= Last.y; ++y)
	{
		for(int x = First.x; x <= Last.x; ++x)
		{
			const vec2 Pos = vec2(x, y);
			if(IsInside(Pos, aPoints[0], aPoints[1], aPoints[3]) || IsInside(Pos, aPoints[0], aPoints[3], aPoints[2]))
				Function(CellIndex(ivec2(x, y)));
		}
	}
}

void CMapAnalysis::AddQuadSurfaces(size_t LayerIndex)
{
	const CWorldLayer &Layer = m_vLayers[LayerIndex];
	uint32_t Id = 0;
	for(const CQuad &Quad : Quads(Layer))
	{
		++Id;
		if(Quad.m_PosEnv >= 0)
			continue; // moves around
		const bool IsTextured = Layer.Image() >= 0;
		std::optional<std::array<uint8_t, 3>> OpaqueColor;
		if(!IsTextured && Quad.m_ColorEnv < 0 && std::all_of(std::begin(Quad.m_aColors), std::end(Quad.m_aColors), [](const CColor &Color) { return Color.a >= 255; }))
		{
			OpaqueColor = {0, 0, 0};
			for(const CColor &Color : Quad.m_aColors)
			{
				const std::array<int, 3> aCorner = {Color.r, Color.g, Color.b};
				for(size_t i = 0; i < aCorner.size(); ++i)
					(*OpaqueColor)[i] = std::max<uint8_t>((*OpaqueColor)[i], std::clamp(aCorner[i], 0, 255));
			}
		}
		// a picture looks different everywhere
		ForEachCellOfQuad(Quad, Layer.m_pInfo->m_pGroup, [&](size_t Index) { m_vSurfaces[Index].AddQuad(LayerIndex, IsTextured ? ~(uint32_t)Index : Id, OpaqueColor); });
	}
}

void CMapAnalysis::FindVisibleTiles()
{
	// most places have the same content as many others
	std::unordered_map<uint64_t, uint32_t> KnownTiles;
	m_vVisibleTileIndices.resize(m_NumCells, UNKNOWN_TILE);
	for(size_t Index = 0; Index < m_NumCells; ++Index)
	{
		const CSurface &Surface = m_vSurfaces[Index];
		if(Surface.m_HasQuads)
			continue;
		if(Index > 0 && !m_vSurfaces[Index - 1].m_HasQuads && m_vSurfaces[Index - 1].ContentId() == Surface.ContentId())
		{
			m_vVisibleTileIndices[Index] = m_vVisibleTileIndices[Index - 1];
			continue;
		}
		const auto [Known, IsNew] = KnownTiles.try_emplace(Surface.ContentId(), m_vVisibleTiles.size());
		m_vVisibleTileIndices[Index] = Known->second;
		if(!IsNew)
			continue;
		CVisibleTile VisibleTile;
		for(size_t LayerIndex = Surface.m_CoveredBy == CSurface::NOT_COVERED ? 0 : Surface.m_CoveredBy; LayerIndex < m_vLayers.size(); ++LayerIndex)
		{
			const CWorldLayer &Layer = m_vLayers[LayerIndex];
			if(!Layer.HasTiles() || Layer.m_pInfo->m_Kind == EKind::TEXT)
				continue;
			const CTile &Tile = Layer.Tile(CellPos(Index));
			if(Tile.m_Index == TILE_AIR)
				continue;
			const CTileLook &Look = Layer.m_aLooks[Tile.m_Index];
			const bool IsLarge = Layer.m_pInfo->m_Kind == EKind::TERRAIN || Layer.m_pInfo->m_Kind == EKind::WALL;
			VisibleTile.AddTile(Look, Tile.m_Flags, IsLarge && (Look.m_Opacity >= 0.5f || Look.m_CoversHalf));
		}
		m_vVisibleTiles.push_back(VisibleTile);
	}
}

bool CMapAnalysis::LooksTheSame(size_t IndexA, size_t IndexB) const
{
	const CSurface &A = m_vSurfaces[IndexA];
	if(A.HasSameContent(m_vSurfaces[IndexB]))
		return A.m_CoveredBy != CSurface::NOT_COVERED || A.m_Details != 0;
	const uint32_t TileA = m_vVisibleTileIndices[IndexA];
	const uint32_t TileB = m_vVisibleTileIndices[IndexB];
	if(TileA == UNKNOWN_TILE || TileB == UNKNOWN_TILE)
		return false;
	return m_vVisibleTiles[TileA].IsSeamless(SideTo(IndexA, IndexB), m_vVisibleTiles[TileB]);
}

void CMapAnalysis::FillHollowTerrain()
{
	std::vector<bool> vVisited(m_NumCells, false);
	std::vector<ivec2> vPositions;
	const auto &&CanVisit = [&](size_t Index) { return !IsSolid(Index) && !vVisited[Index] && m_vAccess[Index] != EAccess::BLOCKED; };
	for(int StartY = 0; StartY < m_Height; ++StartY)
	{
		for(int StartX = 0; StartX < m_Width; ++StartX)
		{
			const ivec2 Start = ivec2(StartX, StartY);
			if(!CanVisit(CellIndex(Start)))
				continue;
			// collect everything that is connected
			vPositions.assign(1, Start);
			vVisited[CellIndex(Start)] = true;
			bool Reachable = false;
			size_t NumBorder = 0;
			size_t NumSame = 0;
			std::bitset<256> ShowsTerrain; // for each layer
			for(size_t i = 0; i < vPositions.size(); ++i)
			{
				const ivec2 Pos = vPositions[i];
				const size_t Current = CellIndex(Pos);
				Reachable |= m_vAccess[Current] == EAccess::REACHABLE;
				ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
					if(IsSolid(Index))
					{
						++NumBorder;
						if(m_vSurfaces[Current].IsSameSurface(m_vSurfaces[Index]))
						{
							++NumSame;
							ShowsTerrain.set(m_vSurfaces[Current].Layer());
						}
					}
					else if(CanVisit(Index))
					{
						vVisited[Index] = true;
						vPositions.push_back(Next);
					}
				});
			}
			if(Reachable)
			{
				for(const ivec2 &Pos : vPositions)
					m_vAccess[CellIndex(Pos)] = EAccess::REACHABLE;
			}
			if(Reachable || NumBorder == 0 || NumSame * 2 < NumBorder)
				continue;
			for(const ivec2 &Pos : vPositions)
			{
				const size_t Index = CellIndex(Pos);
				// the terrain can also have thin gaps inside
				if(!m_vSurfaces[Index].IsOpaque() && !ShowsTerrain[m_vSurfaces[Index].Layer()])
					continue;
				m_pCells[Index].m_Flags = Map3DFlag::SOLID;
				++m_NumHollow;
			}
		}
	}
}

void CMapAnalysis::AnalyzeLayers()
{
	for(size_t i = 0; i < m_NumCells; ++i)
		m_NumFreeze += IsFreeze(i);

	for(size_t LayerIndex = 0; LayerIndex < m_vLayers.size(); ++LayerIndex)
	{
		const CWorldLayer &Layer = m_vLayers[LayerIndex];
		if(Layer.m_pLayer->m_Type != LAYERTYPE_TILES)
		{
			AnalyzeQuads(Layer);
			continue;
		}
		if(!Layer.HasTiles())
			continue;
		const CTileCounts Counts = CountTiles(LayerIndex);
		m_vLayers[LayerIndex].m_NumInside = Counts.m_NumInside;
		AnalyzeTiles(Layer, Counts);
		AddFreezeArt(LayerIndex, Counts);
		if(Counts.m_NumSolid > 0)
			AddTerrain(LayerIndex, Counts);
	}
}

CMapAnalysis::CTileCounts CMapAnalysis::CountTiles(size_t LayerIndex) const
{
	const CWorldLayer &Layer = m_vLayers[LayerIndex];
	const bool IsShifted = Layer.IsShifted();
	CTileCounts Counts;
	for(int y = 0; y < m_Height; ++y)
	{
		const CTile *pRow = Layer.Row(y);
		const CTile *pRowAbove = Layer.Row(y - 2);
		const CTile *pRowBelow = Layer.Row(y + 2);
		const size_t RowIndex = CellIndex(ivec2(0, y));
		for(int x = 0; x < m_Width; ++x)
		{
			const int Tile = pRow[Layer.Column(x)].m_Index;
			if(Tile == TILE_AIR)
				continue;
			// some maps have a shifted copy behind the terrain, so a part of it can be seen along the edges
			const bool IsVisible = IsShifted || !m_vSurfaces[RowIndex + x].IsCovered(LayerIndex);
			++Counts.m_Num;
			Counts.m_NumVisible += IsVisible;
			if(IsSolid(RowIndex + x))
			{
				++Counts.m_NumSolid;
				Counts.m_NumVisibleSolid += IsVisible;
				if(IsTranslucent(m_vTerrainAlpha[RowIndex + x]))
				{
					const CTileLook &Look = Layer.m_aLooks[Tile];
					++Counts.m_NumOnTranslucent;
					Counts.m_NumLines += Look.m_Color.a <= Look.m_FilledAlpha * 0.35f;
				}
			}
			else
			{
				++Counts.m_aNumOpen[Tile];
				if(IsFreeze(RowIndex + x))
				{
					++Counts.m_NumFreeze;
					++Counts.m_aNumFreeze[Tile];
				}
			}
			Counts.m_NumInside += pRowAbove[Layer.Column(x)].m_Index != TILE_AIR && pRowBelow[Layer.Column(x)].m_Index != TILE_AIR &&
					      pRow[Layer.Column(std::max(x - 2, 0))].m_Index != TILE_AIR && pRow[Layer.Column(std::min(x + 2, m_Width - 1))].m_Index != TILE_AIR;
		}
	}
	return Counts;
}

void CMapAnalysis::AnalyzeQuads(const CWorldLayer &Layer) const
{
	CLayerInfo &Info = *Layer.m_pInfo;
	if(Layer.m_pLayer->m_Type != LAYERTYPE_QUADS)
		return;
	if(IsText(Layer.Image()))
		Info.m_Kind = EKind::TEXT;
	else if(HasLargeQuads(Layer))
		Info.m_Kind = EKind::WALL;
}

void CMapAnalysis::AnalyzeTiles(const CWorldLayer &Layer, const CTileCounts &Counts) const
{
	CLayerInfo &Info = *Layer.m_pInfo;
	for(size_t i = 0; i < Layer.m_aLooks.size(); ++i)
		Info.m_IsFringe[i] = Layer.m_aLooks[i].m_IsFringe;

	// Many maps have a wall behind the terrain, so not everything at a solid tile is part of the terrain.
	const float Solid = Counts.m_NumSolid / (float)std::max(Counts.m_Num, (size_t)1);
	const float VisibleSolid = Counts.m_NumVisible > 0 ? Counts.m_NumVisibleSolid / (float)Counts.m_NumVisible : Solid;
	if(VisibleSolid >= 0.85f || (Solid >= 0.85f && VisibleSolid >= 0.6f))
		Info.m_Kind = EKind::TERRAIN;
	else if(IsText(Layer.Image()))
		Info.m_Kind = EKind::TEXT;
	else if(Counts.m_NumInside > 200 && Counts.m_NumInside >= Counts.m_Num * 0.35f)
		Info.m_Kind = EKind::WALL;
}

void CMapAnalysis::AddFreezeArt(size_t LayerIndex, const CTileCounts &Counts)
{
	// Layers and tiles that are mostly used at freeze show what it looks like. Freeze without such tiles
	// cannot be seen in 2D, so it is not shown in 3D either.
	const CWorldLayer &Layer = m_vLayers[LayerIndex];
	CFreezeArt Art;
	Art.m_LayerIndex = LayerIndex;
	Art.m_IsFreezeLayer = Counts.m_NumFreeze >= (Counts.m_Num - Counts.m_NumSolid) * 0.5f && Counts.m_NumFreeze >= m_NumFreeze * 0.3f;
	for(size_t i = 0; i < Art.m_ShowsFreeze.size(); ++i)
		Art.m_ShowsFreeze[i] = Counts.m_aNumFreeze[i] > 0 && (Art.m_IsFreezeLayer || Counts.m_aNumFreeze[i] >= Counts.m_aNumOpen[i] * 0.85f) && Layer.m_aLooks[i].m_Color.a > 0.02f;
	if(Art.m_ShowsFreeze.none())
		return;
	FindOutlines(Art);
	for(size_t i = 0; i < Art.m_ShowsFreeze.size(); ++i)
	{
		if(Layer.m_aLooks[i].m_IsCornerPiece && !Art.m_HasOutline[i])
			Art.m_ShowsFreeze[i] = false;
	}

	for(int y = 0; y < m_Height; ++y)
	{
		const CTile *pRow = Layer.Row(y);
		const size_t RowIndex = CellIndex(ivec2(0, y));
		for(int x = 0; x < m_Width; ++x)
		{
			const uint8_t Tile = pRow[Layer.Column(x)].m_Index;
			if(Art.m_ShowsFreeze[Tile] && IsFreeze(RowIndex + x))
				AddFreezeColor(RowIndex + x, Layer.m_aLooks[Tile].m_Color);
		}
	}
	m_vFreezeArt.push_back(Art);
}

void CMapAnalysis::AddFreezeColor(size_t Index, const ColorRGBA &Above)
{
	ColorRGBA &Color = m_vFreezeColors[Index];
	const float Alpha = Above.a + Color.a * (1.0f - Above.a);
	if(Alpha <= 0.0f)
		return;
	const auto &&Mix = [&](float A, float B) { return (A * Above.a + B * Color.a * (1.0f - Above.a)) / Alpha; };
	Color = ColorRGBA(Mix(Above.r, Color.r), Mix(Above.g, Color.g), Mix(Above.b, Color.b), Alpha);
}

void CMapAnalysis::FindOutlines(CFreezeArt &Art)
{
	for(size_t i = 0; i < Art.m_HasOutline.size(); ++i)
	{
		const int Index = m_vLayers[Art.m_LayerIndex].m_aLooks[i].m_Shape;
		const bool HasOutline = Index != CTileLook::NO_SHAPE && m_vTileShapes[Index].FindOutline();
		Art.m_IsFilled[i] = Index == CTileLook::NO_SHAPE || (HasOutline && m_vTileShapes[Index].IsFilled());
		Art.m_HasOutline[i] = HasOutline && !Art.m_IsFilled[i];
	}
	if(IsPattern(Art))
		Art.m_HasOutline.reset();
}

bool CMapAnalysis::IsPattern(const CFreezeArt &Art) const
{
	const CWorldLayer &Layer = m_vLayers[Art.m_LayerIndex];
	size_t NumInside = 0;
	size_t NumFilled = 0;
	for(int y = 1; y < m_Height - 1; ++y)
	{
		const CTile *pRow = Layer.Row(y);
		for(int x = 1; x < m_Width - 1; ++x)
		{
			const size_t Index = CellIndex(ivec2(x, y));
			const uint8_t Tile = pRow[Layer.Column(x)].m_Index;
			if(!Art.m_ShowsFreeze[Tile] || !IsFreeze(Index) || !IsFreeze(Index - 1) || !IsFreeze(Index + 1) || !IsFreeze(Index - m_Width) || !IsFreeze(Index + m_Width))
				continue;
			++NumInside;
			NumFilled += !Art.m_HasOutline[Tile];
		}
	}
	return NumInside >= 10 && NumFilled < NumInside * 0.5f;
}

void CMapAnalysis::AddTerrain(size_t LayerIndex, const CTileCounts &Counts)
{
	const CWorldLayer &Layer = m_vLayers[LayerIndex];
	const bool IsTerrain = Layer.m_pInfo->m_Kind == EKind::TERRAIN;
	const bool HasGrass = IsGrass(reinterpret_cast<const CMapItemLayerTilemap *>(Layer.m_pLayer)->m_Image);
	// the whole layer can be a bit translucent, but shadows do not hide anything
	float LayerOpacity = 0.0f;
	float LayerAlpha = 0.0f;
	for(const CTileLook &Look : Layer.m_aLooks)
	{
		LayerOpacity = std::max(LayerOpacity, Look.m_Opacity);
		LayerAlpha = std::max(LayerAlpha, Look.m_Color.a);
	}
	const bool IsOutline = Counts.m_NumLines > Counts.m_NumOnTranslucent * 0.95f;
	const auto &&IsHiding = [&](const CTileLook &Look) { return Look.m_Opacity >= std::max(0.7f * LayerOpacity, 0.5f) && Look.m_Color.a >= 0.7f * LayerAlpha; };
	for(int y = 0; y < m_Height; ++y)
	{
		const CTile *pRow = Layer.Row(y);
		const size_t RowIndex = CellIndex(ivec2(0, y));
		for(int x = 0; x < m_Width; ++x)
		{
			const size_t Index = RowIndex + x;
			const CTileLook &Look = Layer.m_aLooks[pRow[Layer.Column(x)].m_Index];
			if(!IsSolid(Index))
			{
				if(IsTerrain && IsHiding(Look) && !IsFreeze(Index) && !m_vSurfaces[Index].IsCovered(LayerIndex))
				{
					if(m_vHiddenBy[Index] == NO_LAYER)
						m_vHiddenBy[Index] = Layer.m_pInfo->m_Index;
					m_vTerrainAlpha[Index] += (1.0f - m_vTerrainAlpha[Index]) * Look.m_FilledAlpha;
				}
				continue;
			}
			C3DCell &Cell = m_pCells[Index];
			// the lowest layer of the terrain is where its front side starts
			if(IsTerrain && Cell.m_TerrainLayer == NO_LAYER && Layer.IsVisibleAt(ivec2(x, y)))
				Cell.m_TerrainLayer = Layer.m_pInfo->m_Index;
			// an outline does not make translucent terrain opaque
			if(Cell.m_TerrainLayer != NO_LAYER && !(IsOutline && IsTranslucent(m_vTerrainAlpha[Index])))
				m_vTerrainAlpha[Index] += (1.0f - m_vTerrainAlpha[Index]) * Look.m_FilledAlpha;
			// shadows and the like belong to what they cover
			CTopLayer &Top = m_vTopLayers[Index];
			const bool IsTop = Look.m_Opacity >= 0.5f ? Look.m_IsOpaque || !Top.m_IsOpaque : Look.m_CoversHalf && Top.m_IsShadow;
			if(IsTop)
			{
				Top.m_Layer = Layer.m_pInfo->m_Index;
				Top.m_IsOpaque = Look.m_IsOpaque;
				Top.m_IsShadow = Look.m_IsShadow;
			}
			if(HasGrass && Look.m_Opacity > 0.04f && !Look.m_IsShadow)
				Cell.m_Flags |= Map3DFlag::GRASS;
			else if(IsTop)
				Cell.m_Flags &= ~Map3DFlag::GRASS;
		}
	}
}

void CMapAnalysis::AddWideFreeze()
{
	const auto &&IsUncovered = [&](size_t Index) { return IsFreeze(Index) && m_vFreezeColors[Index].a <= 0.0f; };
	size_t NumUncovered = 0;
	for(size_t i = 0; i < m_NumCells; ++i)
		NumUncovered += IsUncovered(i);
	if(NumUncovered <= m_NumFreeze * 0.3f)
		return;

	for(size_t LayerIndex = 0; LayerIndex < m_vLayers.size(); ++LayerIndex)
	{
		const CWorldLayer &Layer = m_vLayers[LayerIndex];
		if(!Layer.HasTiles() || Layer.m_pInfo->m_Kind == EKind::TERRAIN)
			continue;
		const auto &&IsCovered = [&](ivec2 Pos, size_t Index) {
			const CTileLook &Look = Layer.Look(Pos);
			return Look.m_Color.a > 0.02f && !Look.m_IsCornerPiece && !IsSolid(Index);
		};
		const auto &&ForEachCovered = [&](const auto &Function) {
			for(int y = 0; y < m_Height; ++y)
			{
				for(int x = 0; x < m_Width; ++x)
				{
					const ivec2 Pos = ivec2(x, y);
					if(IsCovered(Pos, CellIndex(Pos)))
						Function(Pos, CellIndex(Pos));
				}
			}
		};

		size_t NumCovered = 0;
		size_t NumOpaque = 0;
		size_t NumEdges = 0;
		size_t NumFreezeEdges = 0;
		ForEachCovered([&](ivec2 Pos, size_t Index) {
			if(IsUncovered(Index))
			{
				++NumCovered;
				NumOpaque += Layer.Look(Pos).m_FilledAlpha > 0.9f;
			}
			ForEachNeighbor(Pos, [&](ivec2 Next, size_t NextIndex) {
				if(IsSolid(NextIndex) || IsCovered(Next, NextIndex))
					return;
				++NumEdges;
				NumFreezeEdges += IsFreeze(Index);
			});
		});
		if(NumCovered < NumUncovered * 0.5f)
			continue;
		const bool IsOpaque = NumOpaque > NumCovered * 0.5f; // maybe only a wall behind freeze
		const bool HasFreezeEdges = NumFreezeEdges >= 20 && NumFreezeEdges >= NumEdges * 0.35f;
		Layer.m_pInfo->m_CoversFreeze = !IsOpaque || HasFreezeEdges;
		if(IsOpaque || !HasFreezeEdges)
			continue;
		ForEachCovered([&](ivec2 Pos, size_t Index) {
			if(m_vFreezeColors[Index].a > 0.0f)
				return;
			m_vFreezeColors[Index] = Layer.Look(Pos).m_Color;
			m_pCells[Index].m_Flags |= Map3DFlag::FREEZE;
			++m_NumWideFreeze;
		});
		CFreezeArt Art;
		Art.m_LayerIndex = LayerIndex;
		Art.m_IsFreezeLayer = true;
		Art.m_ShowsFreeze.set();
		FindOutlines(Art);
		m_vFreezeArt.push_back(Art);
		break;
	}
}

uint8_t CMapAnalysis::FrontSideLayer(size_t Index, size_t Cover) const
{
	if(m_vLayers[Cover].m_pInfo->m_Place == EPlace::FRONT && m_vLayers[Cover].HasTiles())
	{
		// other layers in front of the tees can be seen through gaps in the art
		for(size_t i = Cover + 1; i > 0 && m_vLayers[i - 1].m_pInfo->m_Place == EPlace::FRONT; --i)
		{
			if(!m_vLayers[i - 1].HasTiles())
				continue;
			const CTileLook &Look = m_vLayers[i - 1].Look(CellPos(Index));
			if(Look.m_IsOpaque && Look.m_Opacity >= 0.5f)
				Cover = i - 1;
			if(Look.m_IsOpaque && Look.m_Opacity >= 0.99f)
				break;
		}
	}
	return m_vLayers[Cover].m_pInfo->m_Index;
}

void CMapAnalysis::FillHiddenPlaces()
{
	for(size_t i = 0; i < m_NumCells; ++i)
	{
		const uint16_t CoveredBy = m_vSurfaces[i].m_CoveredBy;
		C3DCell &Cell = m_pCells[i];
		if(CoveredBy == CSurface::NOT_COVERED || (IsFreeze(i) ? m_vFreezeColors[i].a > 0.0f : IsSolid(i) && Cell.m_TerrainLayer != NO_LAYER))
			continue;
		const CLayerInfo &Info = *m_vLayers[CoveredBy].m_pInfo;
		if(Info.m_Place != EPlace::FRONT || Info.m_Kind != EKind::WALL || Info.m_CoversFreeze)
			continue;
		m_NumFilled += !IsSolid(i);
		Cell.m_Flags = (Cell.m_Flags & ~Map3DFlag::FREEZE) | Map3DFlag::SOLID;
		Cell.m_TerrainLayer = FrontSideLayer(i, CoveredBy);
		m_vTerrainAlpha[i] = 1.0f;
	}

	const auto &&IsHidden = [&](size_t Index) { return !IsSolid(Index) && m_vHiddenBy[Index] != NO_LAYER; };
	const auto &&IsSameArea = [](size_t, size_t) { return true; };
	ForEachArea(IsHidden, IsSameArea, [&](const std::vector<ivec2> &vPositions) {
		size_t NumSolid = 0;
		size_t NumOpen = 0;
		for(const ivec2 &Pos : vPositions)
		{
			ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
				NumSolid += IsSolid(Index);
				NumOpen += !IsSolid(Index) && !IsHidden(Index);
			});
		}
		if(NumOpen > NumSolid)
			return;
		for(const ivec2 &Pos : vPositions)
		{
			C3DCell &Cell = m_pCells[CellIndex(Pos)];
			Cell.m_Flags |= Map3DFlag::SOLID;
			Cell.m_TerrainLayer = m_vHiddenBy[CellIndex(Pos)];
		}
		m_NumFilled += vPositions.size();
	});
}

bool CMapAnalysis::GoesOn(size_t Index, size_t Next) const
{
	if(!LooksTheSame(Index, Next))
		return false;
	if(m_vSurfaces[Index].HasSameContent(m_vSurfaces[Next]))
		return true;
	const auto &&HasOutline = [&](size_t Cell) { return !IsSolid(Cell) && m_vVisibleTiles[m_vVisibleTileIndices[Cell]].HasOutline(); };
	return !HasOutline(Index) && !HasOutline(Next);
}

CMapAnalysis::TEdges CMapAnalysis::CountEdges(const std::vector<ivec2> &vPositions) const
{
	TEdges aEdges;
	for(const ivec2 &Pos : vPositions)
	{
		const size_t Current = CellIndex(Pos);
		ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
			CEdges &Edges = aEdges[(size_t)CellKind(Index)];
			if(GoesOn(Current, Index))
			{
				++Edges.m_NumInvisible;
				Edges.m_Source = Index;
			}
			else
			{
				++Edges.m_NumVisible;
				Edges.m_NumVisibleReachable += m_vAccess[Current] != EAccess::UNKNOWN;
			}
		});
	}
	return aEdges;
}

std::vector<ivec2> CMapAnalysis::FreezeNextTo(const std::vector<ivec2> &vPositions, size_t MaxNum) const
{
	std::vector<ivec2> vFreeze;
	std::unordered_set<size_t> Visited;
	const auto &&Add = [&](ivec2 Pos, size_t Index) {
		if(CellKind(Index) == ECell::FREEZE && Visited.insert(Index).second)
			vFreeze.push_back(Pos);
	};
	for(const ivec2 &Pos : vPositions)
	{
		ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
			if(GoesOn(CellIndex(Pos), Index))
				Add(Next, Index);
		});
	}
	for(size_t i = 0; i < vFreeze.size() && vFreeze.size() < MaxNum; ++i)
	{
		const size_t Current = CellIndex(vFreeze[i]);
		ForEachNeighbor(ivec2(vFreeze[i]), [&](ivec2 Next, size_t Index) {
			if(LooksTheSame(Current, Index))
				Add(Next, Index);
		});
	}
	return vFreeze;
}

void CMapAnalysis::CopyCell(size_t Source, const std::vector<ivec2> &vPositions)
{
	for(const ivec2 &Pos : vPositions)
	{
		const size_t Index = CellIndex(Pos);
		m_pCells[Index].m_Flags = m_pCells[Source].m_Flags;
		m_pCells[Index].m_TerrainLayer = m_pCells[Source].m_TerrainLayer;
		m_vTopLayers[Index] = m_vTopLayers[Source];
		m_vTerrainAlpha[Index] = m_vTerrainAlpha[Source];
		m_vFreezeColors[Index] = m_vFreezeColors[Source];
		const uint16_t CoveredBy = m_vSurfaces[Index].m_CoveredBy;
		if(IsSolid(Source) && CoveredBy != CSurface::NOT_COVERED)
		{
			// another layer can show the same here
			const uint8_t Cover = FrontSideLayer(Index, CoveredBy);
			m_pCells[Index].m_TerrainLayer = std::min(m_pCells[Index].m_TerrainLayer, Cover);
			m_vTopLayers[Index].m_Layer = Cover;
			m_vTopLayers[Index].m_IsOpaque = true;
		}
	}
}

void CMapAnalysis::RemoveInvisibleEdges()
{
	const auto &&IsSameArea = [&](size_t IndexA, size_t IndexB) { return LooksTheSame(IndexA, IndexB); };
	for(const ECell Kind : {ECell::SOLID, ECell::OPEN, ECell::FREEZE})
	{
		const auto &&IsKind = [&](size_t Index) { return CellKind(Index) == Kind; };
		ForEachArea(IsKind, IsSameArea, [&](const std::vector<ivec2> &vPositions) {
			TEdges aEdges = CountEdges(vPositions);
			const size_t NumVisibleSame = aEdges[(size_t)Kind].m_NumVisible;
			const size_t NumVisibleSameReachable = aEdges[(size_t)Kind].m_NumVisibleReachable;
			aEdges[(size_t)Kind] = CEdges();
			CEdges Sum;
			for(const CEdges &Edges : aEdges)
			{
				Sum.m_NumVisible += Edges.m_NumVisible;
				Sum.m_NumVisibleReachable += Edges.m_NumVisibleReachable;
				Sum.m_NumInvisible += Edges.m_NumInvisible;
			}
			const CEdges &Best = *std::max_element(aEdges.begin(), aEdges.end(), [](const CEdges &A, const CEdges &B) { return A.m_NumInvisible < B.m_NumInvisible; });
			if(Sum.m_NumInvisible == 0)
				return;
			if(Kind == ECell::SOLID)
			{
				// a wall that can be seen from one side is still a wall
				if(Sum.m_NumInvisible <= Sum.m_NumVisible * 2 || Sum.m_NumInvisible * 2 <= NumVisibleSame)
					return;
				m_NumInvisibleSolid += vPositions.size();
			}
			else
			{
				// everything around places where nobody can get is less important
				const size_t NumReachable = Sum.m_NumVisibleReachable + NumVisibleSameReachable;
				const size_t NumOther = Sum.m_NumVisible + NumVisibleSame - NumReachable;
				if(Sum.m_NumInvisible < NumReachable * 0.8f + NumOther * 0.2f)
					return;
				const bool IsEnclosed = Sum.m_NumInvisible >= (Sum.m_NumVisible + NumVisibleSame) * 10;
				if(Kind == ECell::OPEN && IsFreeze(Best.m_Source) && !IsSolid(Best.m_Source) && !IsEnclosed)
				{
					// a bit of freeze does not make all of a large area look like it
					const size_t MaxFreeze = vPositions.size() / 3;
					const std::vector<ivec2> vFreeze = FreezeNextTo(vPositions, MaxFreeze);
					if(vFreeze.size() < MaxFreeze)
					{
						m_NumInvisibleOpen += vFreeze.size();
						CopyCell(CellIndex(vPositions[0]), vFreeze);
						return;
					}
				}
				m_NumInvisibleOpen += vPositions.size();
			}
			CopyCell(Best.m_Source, vPositions);
		});
	}
}

void CMapAnalysis::FinishCells()
{
	uint8_t LowestLayer = NO_LAYER;
	for(size_t i = 0; i < m_NumCells; ++i)
	{
		C3DCell &Cell = m_pCells[i];
		if(IsFreeze(i) && m_vFreezeColors[i].a <= 0.0f)
		{
			++m_NumHiddenFreeze;
			Cell.m_Flags &= ~Map3DFlag::FREEZE;
		}

		if(!IsSolid(i))
			continue;
		++m_NumSolid;
		const auto &&AddFlag = [&](uint8_t Flag) {
			Cell.m_Flags |= Flag;
			m_vBlockFlags[i / m_Width / BLOCK_SIZE * m_NumBlocksX + i % m_Width / BLOCK_SIZE] |= Flag;
		};
		const uint8_t TopLayer = m_vTopLayers[i].m_Layer;
		if(Cell.m_TerrainLayer == NO_LAYER && TopLayer == NO_LAYER)
		{
			++m_NumUnknown;
			continue;
		}
		if(m_vSurfaces[i].IsDark())
			AddFlag(Map3DFlag::DARK);
		const uint8_t FirstLayer = FrontSideLayer(i, std::min(Cell.m_TerrainLayer, TopLayer));
		if(Cell.m_TerrainLayer == NO_LAYER)
		{
			Cell.m_TerrainLayer = FirstLayer;
			++m_NumFallback;
		}
		else if(FirstLayer < Cell.m_TerrainLayer)
		{
			// the layers of the terrain are only an outline on top of another layer, or have gaps where it can be seen
			Cell.m_TerrainLayer = FirstLayer;
			++m_NumExtended;
		}
		else if(IsTranslucent(m_vTerrainAlpha[i]) && (TopLayer == NO_LAYER || m_vTerrainAlpha[i] >= 0.5f) && !IsFreeze(i))
		{
			const bool IsHalf = m_vTerrainAlpha[i] >= 0.5f;
			AddFlag(IsHalf ? Map3DFlag::HALF_TRANSLUCENT : Map3DFlag::TRANSLUCENT);
			++(IsHalf ? m_NumHalfTranslucent : m_NumTranslucent);
		}
		LowestLayer = std::min(LowestLayer, Cell.m_TerrainLayer);
	}

	for(const CWorldLayer &Layer : m_vLayers)
	{
		if(!Layer.HasTiles())
		{
			// quads above the terrain are also seen on its front side
			Layer.m_pInfo->m_HasTerrain = Layer.m_pLayer->m_Type == LAYERTYPE_QUADS && Layer.m_pInfo->m_Index >= LowestLayer;
			continue;
		}
		const auto &&ShowsTerrain = [&](int y) {
			const CTile *pRow = Layer.Row(y);
			const size_t RowIndex = CellIndex(ivec2(0, y));
			for(int x = 0; x < m_Width; ++x)
			{
				if(IsSolid(RowIndex + x) && Layer.m_pInfo->m_Index >= m_pCells[RowIndex + x].m_TerrainLayer && pRow[Layer.Column(x)].m_Index != TILE_AIR)
					return true;
			}
			return false;
		};
		Layer.m_pInfo->m_HasTerrain = false;
		for(int y = 0; y < m_Height && !Layer.m_pInfo->m_HasTerrain; ++y)
			Layer.m_pInfo->m_HasTerrain = ShowsTerrain(y);
	}
}

void CMapAnalysis::FindDepths()
{
	const bool SearchAreas = m_NumCells <= MAX_AREA_SEARCH_CELLS;
	if(SearchAreas)
	{
		m_vAreasAbove.resize(m_NumCells, EArea::NONE);
		m_vIsAtWallEdge.resize(m_NumCells, false);
		FindWallEdges();
	}
	std::vector<EArea> vAreas;
	int NumBits = 0;
	bool HasWallsAbove = false;
	// from the front to the back
	for(int LayerIndex = (int)m_vLayers.size() - 1; LayerIndex >= 0; --LayerIndex)
	{
		const CWorldLayer &Layer = m_vLayers[LayerIndex];
		CLayerInfo &Info = *Layer.m_pInfo;
		if(Info.m_Place != EPlace::BACK || Info.m_Kind == EKind::TERRAIN)
			continue;
		if(Info.m_Kind == EKind::TEXT)
		{
			Info.m_vParts.push_back({EArea::FLOATING, 0});
			continue;
		}
		if(Layer.m_pLayer->m_Type != LAYERTYPE_TILES || !SearchAreas)
		{
			HasWallsAbove |= Info.m_Kind == EKind::WALL;
			Info.m_vParts.push_back({HasWallsAbove || (SearchAreas && AreQuadsAtWall(Layer)) ? EArea::WALL : EArea::STANDING, 0});
			continue;
		}
		if(!Layer.HasTiles())
			continue;

		Info.m_HasThickness = true;
		FindAreas(Layer, vAreas);
		std::array<size_t, (size_t)EArea::NUM> aNumTiles = {};
		for(size_t i = 0; i < m_NumCells; ++i)
		{
			++aNumTiles[(size_t)vAreas[i]];
			m_vAreasAbove[i] = std::max(m_vAreasAbove[i], vAreas[i]);
		}

		// from the back to the front
		for(const EArea Area : {EArea::WALL, EArea::FREEZE, EArea::STANDING, EArea::FLOATING, EArea::FRINGE})
		{
			if(aNumTiles[(size_t)Area] > 0)
				Info.m_vParts.push_back({Area, 0});
		}
		if(Info.m_vParts.size() <= 1)
			continue;
		const int NumLayerBits = std::bit_width(Info.m_vParts.size() - 1);
		if(NumBits + NumLayerBits > MAX_AREA_BITS)
		{
			// too many layers with different areas
			const CLayerPart Largest = *std::max_element(Info.m_vParts.begin(), Info.m_vParts.end(), [&](const CLayerPart &A, const CLayerPart &B) { return aNumTiles[(size_t)A.m_Area] < aNumTiles[(size_t)B.m_Area]; });
			Info.m_vParts = {Largest};
			continue;
		}
		Info.m_AreaMask = ((1 << NumLayerBits) - 1) << NumBits;
		std::array<int, (size_t)EArea::NUM> aBits = {};
		for(size_t Part = 0; Part < Info.m_vParts.size(); ++Part)
		{
			Info.m_vParts[Part].m_AreaBits = Part << NumBits;
			aBits[(size_t)Info.m_vParts[Part].m_Area] = Info.m_vParts[Part].m_AreaBits;
		}
		for(size_t i = 0; i < m_NumCells; ++i)
		{
			const int Bits = aBits[(size_t)vAreas[i]];
			m_pCells[i].m_aAreaBits[0] |= Bits & 0xff;
			m_pCells[i].m_aAreaBits[1] |= Bits >> 8;
		}
		NumBits += NumLayerBits;
	}
}

template<typename TFunction>
void CMapAnalysis::ForEachFreezeTile(ivec2 Pos, TFunction &&Function) const
{
	const size_t Index = CellIndex(Pos);
	for(const CFreezeArt &Art : m_vFreezeArt)
	{
		const CWorldLayer &Layer = m_vLayers[Art.m_LayerIndex];
		const CTile &Tile = Layer.Tile(Pos);
		if(Tile.m_Index == TILE_AIR)
			continue;
		if(IsFreeze(Index) ? Art.m_ShowsFreeze[Tile.m_Index] : Art.m_IsFreezeLayer)
			Function(Art, Layer.m_aLooks[Tile.m_Index], Tile);
	}
}

uint8_t CMapAnalysis::FreezeShape(ivec2 Pos)
{
	// all tiles that belong to the shape are put together in one number
	static constexpr int MAX_TILES = 3;
	static constexpr int TILE_BITS = 64 / MAX_TILES;
	static constexpr int FLAG_BITS = 4;
	static constexpr uint64_t FLAGS = TILEFLAG_XFLIP | TILEFLAG_YFLIP | TILEFLAG_ROTATE;
	static constexpr uint64_t COVERS = 1 << 2; // the tile is in front of freeze
	static_assert((FLAGS & COVERS) == 0 && (FLAGS | COVERS) < 1 << FLAG_BITS);
	uint64_t Tiles = 0;
	int NumTiles = 0;
	const auto &&AddTile = [&](int Shape, uint64_t Flags) {
		Tiles = Tiles << TILE_BITS | (uint64_t)(Shape + 1) << FLAG_BITS | Flags;
		++NumTiles;
	};

	bool IsFilled = false;
	bool IsClear = true;
	size_t FirstLayer = m_vLayers.size();
	ForEachFreezeTile(Pos, [&](const CFreezeArt &Art, const CTileLook &Look, const CTile &Tile) {
		if(Art.m_HasOutline[Tile.m_Index])
			AddTile(Look.m_Shape, Tile.m_Flags & FLAGS);
		else if(Art.m_IsFilled[Tile.m_Index])
			IsFilled = true;
		else
			IsClear = false;
		FirstLayer = std::min(FirstLayer, Art.m_LayerIndex);
	});
	if(IsFreeze(CellIndex(Pos)))
	{
		if(IsFilled)
			return Freeze3DShape::FILLED;
	}
	else
	{
		for(size_t LayerIndex = FirstLayer + 1; LayerIndex < m_vLayers.size(); ++LayerIndex)
		{
			const CWorldLayer &Layer = m_vLayers[LayerIndex];
			if(!Layer.HasTiles())
				continue;
			const CTile &Tile = Layer.Tile(Pos);
			const CTileLook &Look = Layer.m_aLooks[Tile.m_Index];
			if(Tile.m_Index == TILE_AIR || Look.m_FilledAlpha < 0.85f)
				continue;
			if(std::any_of(m_vFreezeArt.begin(), m_vFreezeArt.end(), [&](const CFreezeArt &Art) { return Art.m_LayerIndex == LayerIndex && (Art.m_IsFreezeLayer || Art.m_ShowsFreeze[Tile.m_Index]); }))
				continue;
			if(Look.m_Shape == CTileLook::NO_SHAPE)
				return Freeze3DShape::FILLED; // no freeze can be seen
			if(m_vTileShapes[Look.m_Shape].FindOutline())
				AddTile(Look.m_Shape, (Tile.m_Flags & FLAGS) | COVERS);
		}
	}
	if(!IsClear || NumTiles == 0 || NumTiles > MAX_TILES)
		return Freeze3DShape::FILLED;
	static_assert(MAX_TILES * TILE_BITS == 63);
	const auto [Known, IsNew] = m_FreezeShapeIndices.try_emplace(Tiles | (uint64_t)IsFilled << 63, Freeze3DShape::FILLED);
	if(!IsNew)
		return Known->second;

	CTileShape Shape;
	CTileShape Cover;
	if(IsFilled)
		Shape.m_aPixels.fill(255);
	for(; Tiles != 0; Tiles >>= TILE_BITS)
	{
		const size_t Tile = Tiles & ((1 << TILE_BITS) - 1);
		(Tile & COVERS ? Cover : Shape).Add(m_vTileShapes[(Tile >> FLAG_BITS) - 1].Turned(Tile & FLAGS));
	}
	Shape.Remove(Cover);
	const size_t Index = std::find_if(m_vFreezeShapes.begin(), m_vFreezeShapes.end(), [&](const CTileShape &Other) { return Shape.m_aPixels == Other.m_aPixels; }) - m_vFreezeShapes.begin();
	// an open place only looks like a part of the freeze next to it if most of a whole tile is covered
	const bool IsUncovered = IsFilled && Shape.Filled() > 0.5f;
	if(Shape.IsFilled() || IsUncovered || Index >= Freeze3DShape::FILLED)
		return Freeze3DShape::FILLED;
	if(Index == m_vFreezeShapes.size())
		m_vFreezeShapes.push_back(Shape);
	Known->second = Index;
	return Index;
}

void CMapAnalysis::FindFreezeShapes()
{
	std::vector<ivec2> vPositions;
	for(size_t i = 0; i < m_NumCells; ++i)
	{
		if(!IsFreeze(i) || IsSolid(i))
			continue;
		m_pCells[i].m_TerrainLayer = FreezeShape(CellPos(i));
		vPositions.push_back(CellPos(i));
	}

	// the art often continues in open places next to freeze, for example with round corners
	const size_t NumFreeze = vPositions.size();
	CTileShape Filled;
	Filled.m_aPixels.fill(255);
	const auto &&Shape = [&](size_t Index) -> const CTileShape & { return m_pCells[Index].m_TerrainLayer == Freeze3DShape::FILLED ? Filled : m_vFreezeShapes[m_pCells[Index].m_TerrainLayer]; };
	for(size_t i = 0; i < vPositions.size(); ++i)
	{
		const size_t Index = CellIndex(vPositions[i]);
		ForEachNeighbor(ivec2(vPositions[i]), [&](ivec2 Next, size_t NextIndex) {
			if(IsSolid(NextIndex) || IsFreeze(NextIndex))
				return;
			const uint8_t NextShape = FreezeShape(Next);
			if(NextShape == Freeze3DShape::FILLED || !Shape(Index).IsConnected(SideTo(Index, NextIndex), m_vFreezeShapes[NextShape]))
				return;
			m_pCells[NextIndex].m_Flags |= Map3DFlag::FREEZE;
			m_pCells[NextIndex].m_TerrainLayer = NextShape;
			vPositions.push_back(Next);
		});
	}
	m_NumAddedFreeze = vPositions.size() - NumFreeze;

	for(const ivec2 &Pos : vPositions)
	{
		const size_t Index = CellIndex(Pos);
		if(m_pCells[Index].m_TerrainLayer == Freeze3DShape::FILLED)
			continue;
		// the average color of a whole tile is too transparent for the part that is filled
		m_vFreezeColors[Index] = ColorRGBA(0.0f, 0.0f, 0.0f, 0.0f);
		ForEachFreezeTile(Pos, [&](const CFreezeArt &Art, const CTileLook &Look, const CTile &Tile) { AddFreezeColor(Index, Look.m_Color.WithAlpha(Look.m_FilledAlpha)); });
	}
	for(size_t i = 0; i < m_NumCells; ++i)
	{
		const ColorRGBA &Color = m_vFreezeColors[i];
		m_pFreezeColors[i * 4 + 0] = round_to_int(Color.r * 255.0f);
		m_pFreezeColors[i * 4 + 1] = round_to_int(Color.g * 255.0f);
		m_pFreezeColors[i * 4 + 2] = round_to_int(Color.b * 255.0f);
		m_pFreezeColors[i * 4 + 3] = round_to_int(Color.a * 255.0f);
	}
	for(size_t i = 0; i < m_vFreezeShapes.size(); ++i)
	{
		const size_t Start = i / Freeze3DShape::NUM_COLUMNS * CTileShape::SIZE * Freeze3DShape::PICTURE_SIZE + i % Freeze3DShape::NUM_COLUMNS * CTileShape::SIZE;
		for(int y = 0; y < CTileShape::SIZE; ++y)
			std::copy_n(&m_vFreezeShapes[i].m_aPixels[y * CTileShape::SIZE], CTileShape::SIZE, &m_pFreezeShapes[Start + (size_t)y * Freeze3DShape::PICTURE_SIZE]);
	}
}

void CMapAnalysis::FindWallEdges()
{
	std::vector<bool> vIsWall(m_NumCells, false);
	bool HasWalls = false;
	std::vector<EArea> vAreas;
	for(const CWorldLayer &Layer : m_vLayers)
	{
		const CLayerInfo &Info = *Layer.m_pInfo;
		if(Info.m_Place != EPlace::BACK || Info.m_Kind == EKind::TERRAIN || Info.m_Kind == EKind::TEXT || !Layer.HasTiles() || Layer.m_NumInside < MIN_WALL_SIZE)
			continue;
		FindAreas(Layer, vAreas);
		for(size_t i = 0; i < m_NumCells; ++i)
		{
			if(vAreas[i] != EArea::WALL)
				continue;
			vIsWall[i] = true;
			HasWalls = true;
		}
	}
	if(!HasWalls)
		return;

	const auto &&IsOpen = [&](size_t Index) { return !IsSolid(Index) && !vIsWall[Index]; };
	const auto &&IsSameArea = [](size_t, size_t) { return true; };
	ForEachArea(IsOpen, IsSameArea, [&](const std::vector<ivec2> &vPositions) {
		size_t NumWall = 0;
		size_t NumSolid = 0;
		for(const ivec2 &Pos : vPositions)
		{
			ForEachNeighbor(Pos, [&](ivec2 Next, size_t Index) {
				if(IsSolid(Index))
				{
					++NumSolid;
				}
				else if(vIsWall[Index])
				{
					++NumWall;
					m_vIsAtWallEdge[Index] = true;
					m_vIsAtWallEdge[CellIndex(Pos)] = true;
				}
			});
		}
		// a hole in the wall
		if(NumWall > NumSolid)
		{
			for(const ivec2 &Pos : vPositions)
				m_vIsAtWallEdge[CellIndex(Pos)] = true;
		}
	});
}

bool CMapAnalysis::AreQuadsAtWall(const CWorldLayer &Layer) const
{
	size_t Num = 0;
	size_t NumAtWall = 0;
	for(const CQuad &Quad : Quads(Layer))
	{
		if(Quad.m_PosEnv >= 0)
			continue; // moves around
		ForEachCellOfQuad(Quad, Layer.m_pInfo->m_pGroup, [&](size_t Index) {
			if(IsSolid(Index))
				return;
			++Num;
			NumAtWall += m_vIsAtWallEdge[Index] || m_vAreasAbove[Index] == EArea::WALL;
		});
	}
	return NumAtWall > 0 && NumAtWall >= Num * 0.4f;
}

void CMapAnalysis::FindAreas(const CWorldLayer &Layer, std::vector<EArea> &vAreas) const
{
	vAreas.resize(m_NumCells);
	for(int y = 0; y < m_Height; ++y)
	{
		const CTile *pRow = Layer.Row(y);
		for(int x = 0; x < m_Width; ++x)
		{
			const size_t Index = CellIndex(ivec2(x, y));
			const CTile &Tile = pRow[Layer.Column(x)];
			const bool IsOnGround = y + 1 < m_Height && !IsSolid(Index) && IsSolid(Index + m_Width);
			if(Tile.m_Index == TILE_AIR)
				vAreas[Index] = EArea::NONE;
			else if(IsOnGround && Layer.m_pInfo->m_IsFringe[Tile.m_Index] && !(Tile.m_Flags & (TILEFLAG_YFLIP | TILEFLAG_ROTATE)))
				vAreas[Index] = EArea::UNKNOWN_FRINGE;
			else
				vAreas[Index] = EArea::UNKNOWN;
		}
	}

	const auto &&IsUsed = [&](int x, int y) { return x >= 0 && y >= 0 && x < m_Width && y < m_Height && vAreas[CellIndex(ivec2(x, y))] != EArea::NONE; };
	const auto &&IsUnknown = [&](size_t Index) { return vAreas[Index] == EArea::UNKNOWN || vAreas[Index] == EArea::UNKNOWN_FRINGE; };
	std::vector<ivec2> vPositions;
	for(int StartY = 0; StartY < m_Height; ++StartY)
	{
		for(int StartX = 0; StartX < m_Width; ++StartX)
		{
			const ivec2 Start = ivec2(StartX, StartY);
			if(!IsUnknown(CellIndex(Start)))
				continue;
			// collect everything that is connected
			vPositions.clear();
			size_t NumFringe = 0;
			const auto &&Collect = [&](ivec2 Pos, size_t Index) {
				if(!IsUnknown(Index))
					return;
				NumFringe += vAreas[Index] == EArea::UNKNOWN_FRINGE;
				vAreas[Index] = EArea::FLOATING;
				vPositions.push_back(Pos);
			};
			Collect(Start, CellIndex(Start));
			size_t NumChecked = 0;
			size_t NumInside = 0;
			size_t NumStanding = 0;
			size_t NumFreeze = 0;
			size_t NumBehindWall = 0;
			size_t NumBehindFreeze = 0;
			size_t NumBehindStanding = 0;
			size_t NumOpen = 0;
			size_t NumAtWallEdge = 0;
			while(NumChecked < vPositions.size())
			{
				const ivec2 Pos = vPositions[NumChecked];
				const size_t Index = CellIndex(Pos);
				++NumChecked;
				NumInside += IsUsed(Pos.x - 2, Pos.y) && IsUsed(Pos.x + 2, Pos.y) && IsUsed(Pos.x, Pos.y - 2) && IsUsed(Pos.x, Pos.y + 2);
				NumStanding += Pos.y + 1 < m_Height && !IsSolid(Index) && IsSolid(Index + m_Width);
				NumFreeze += IsFreeze(Index);
				NumBehindWall += m_vAreasAbove[Index] == EArea::WALL;
				NumBehindFreeze += m_vAreasAbove[Index] == EArea::FREEZE;
				NumBehindStanding += m_vAreasAbove[Index] == EArea::STANDING;
				NumOpen += !IsSolid(Index);
				NumAtWallEdge += !IsSolid(Index) && m_vIsAtWallEdge[Index];
				ForEachNeighbor(Pos, Collect);
			}

			// Large areas are walls. Nothing must be in front of something that covers it, except for grass.
			const size_t MinCovered = vPositions.size() / 10;
			const bool IsLarge = NumInside >= MIN_WALL_SIZE && NumInside >= vPositions.size() / 4;
			const bool ShowsFreeze = Layer.m_pInfo->m_CoversFreeze || NumFreeze > vPositions.size() / 2;
			EArea Area = EArea::FLOATING;
			if((IsLarge && !ShowsFreeze) || NumBehindWall > MinCovered)
				Area = EArea::WALL;
			else if(IsLarge || NumBehindFreeze > MinCovered)
				Area = EArea::FREEZE;
			else if(NumFringe >= vPositions.size() * 0.4f)
				Area = EArea::FRINGE;
			else if(NumAtWallEdge > 0 && NumAtWallEdge >= NumOpen * 0.4f)
				Area = EArea::WALL; // windows for example, there would be gaps around them otherwise
			else if(NumStanding > 0 || NumBehindStanding > MinCovered)
				Area = EArea::STANDING;
			for(const ivec2 &Pos : vPositions)
				vAreas[CellIndex(Pos)] = Area;
		}
	}
}

ColorRGBA CMapAnalysis::LayerColor(const CMapItemLayerTilemap *pLayer)
{
	const CColor &Color = pLayer->m_Color;
	const ColorRGBA Result(Color.r / 255.0f, Color.g / 255.0f, Color.b / 255.0f, Color.a / 255.0f);
	const std::vector<const CMapItemEnvelope *> &vpEnvelopes = m_EnvelopePoints.Envelopes();
	if(pLayer->m_ColorEnv < 0 || pLayer->m_ColorEnv >= (int)vpEnvelopes.size())
		return Result;
	const CMapItemEnvelope *pEnvelope = vpEnvelopes[pLayer->m_ColorEnv];
	if(pEnvelope->m_Channels <= 0)
		return Result;
	m_EnvelopePoints.SetPointsRange(pEnvelope->m_StartPoint, pEnvelope->m_NumPoints);
	if(m_EnvelopePoints.NumPoints() == 0)
		return Result;

	static constexpr int NUM_SAMPLES = 16;
	const int Duration = m_EnvelopePoints.GetPoint(m_EnvelopePoints.NumPoints() - 1)->m_Time.GetInternal();
	ColorRGBA Sum(0.0f, 0.0f, 0.0f, 0.0f);
	for(int i = 0; i < NUM_SAMPLES; ++i)
	{
		ColorRGBA Sample(1.0f, 1.0f, 1.0f, 1.0f);
		CRenderMap::RenderEvalEnvelope(&m_EnvelopePoints, std::chrono::milliseconds((int64_t)Duration * i / NUM_SAMPLES), Sample, std::min(pEnvelope->m_Channels, (int)CEnvPoint::MAX_CHANNELS));
		const float Alpha = std::clamp(Sample.a, 0.0f, 1.0f);
		Sum = ColorRGBA(Sum.r + std::clamp(Sample.r, 0.0f, 1.0f) * Alpha, Sum.g + std::clamp(Sample.g, 0.0f, 1.0f) * Alpha, Sum.b + std::clamp(Sample.b, 0.0f, 1.0f) * Alpha, Sum.a + Alpha);
	}
	if(Sum.a <= 0.0f)
		return Result.WithAlpha(0.0f);
	return ColorRGBA(Result.r * Sum.r / Sum.a, Result.g * Sum.g / Sum.a, Result.b * Sum.b / Sum.a, Result.a * Sum.a / NUM_SAMPLES);
}

TTileLooks CMapAnalysis::ImageLooks(int Image)
{
	int Start, Num;
	m_pMap->GetType(MAPITEMTYPE_IMAGE, &Start, &Num);
	if(Image < 0 || Image >= Num)
		return TTileLooks();

	const CMapItemImage_v2 *pImage = static_cast<const CMapItemImage_v2 *>(m_pMap->GetItem(Start + Image));
	TTileLooks aLooks;
	if(pImage->m_External)
	{
		const char *pName = m_pMap->GetDataString(pImage->m_ImageName);
		if(pName == nullptr || pName[0] == '\0')
			return aLooks;
		char aPath[IO_MAX_PATH_LENGTH];
		str_format(aPath, sizeof(aPath), "mapres/%s.png", pName);
		CImageInfo ImageInfo;
		if(m_pGraphics->LoadPng(ImageInfo, aPath, IStorage::TYPE_ALL))
		{
			if(ImageInfo.m_Format == CImageInfo::FORMAT_RGBA)
				aLooks = MeasureTiles(ImageInfo.m_pData, ImageInfo.m_Width, ImageInfo.m_Height, m_vTileShapes);
			ImageInfo.Free();
		}
		return aLooks;
	}

	const int Width = pImage->m_Width;
	const int Height = pImage->m_Height;
	if(Width <= 0 || Height <= 0)
		return aLooks;
	// the size of the data can be different before it is loaded
	const uint8_t *pData = static_cast<const uint8_t *>(m_pMap->GetData(pImage->m_ImageData));
	if(pData != nullptr && (uint64_t)m_pMap->GetDataSize(pImage->m_ImageData) >= (uint64_t)Width * Height * 4)
		aLooks = MeasureTiles(pData, Width, Height, m_vTileShapes);
	UnloadData(pImage->m_ImageData, 0);
	return aLooks;
}

void CMapAnalysis::CountDataUses()
{
	for(int Index = 0; Index < m_pLayers->NumLayers(); ++Index)
	{
		if(m_vLayerInfos[Index].m_pGroup == nullptr)
			continue; // the layer is not in a group, so nothing uses it
		const CMapItemLayer *pLayer = m_pLayers->GetLayer(Index);
		switch(pLayer->m_Type)
		{
		case LAYERTYPE_TILES:
		{
			const CMapItemLayerTilemap *pTilemap = reinterpret_cast<const CMapItemLayerTilemap *>(pLayer);
			++m_DataUses[pTilemap->m_Data];
			if(pTilemap->m_Flags & TILESLAYERFLAG_TELE)
				++m_DataUses[pTilemap->m_Tele];
			if(pTilemap->m_Flags & TILESLAYERFLAG_SPEEDUP)
				++m_DataUses[pTilemap->m_Speedup];
			if(pTilemap->m_Flags & TILESLAYERFLAG_FRONT)
				++m_DataUses[pTilemap->m_Front];
			if(pTilemap->m_Flags & TILESLAYERFLAG_SWITCH)
				++m_DataUses[pTilemap->m_Switch];
			if(pTilemap->m_Flags & TILESLAYERFLAG_TUNE)
				++m_DataUses[pTilemap->m_Tune];
			break;
		}
		case LAYERTYPE_QUADS:
			++m_DataUses[reinterpret_cast<const CMapItemLayerQuads *>(pLayer)->m_Data];
			break;
		case LAYERTYPE_SOUNDS:
			++m_DataUses[reinterpret_cast<const CMapItemLayerSounds *>(pLayer)->m_Data];
			break;
		}
	}
}

void CMapAnalysis::UnloadData(int DataIndex, int MaxUses)
{
	const auto Uses = m_DataUses.find(DataIndex);
	if(Uses == m_DataUses.end() || Uses->second <= MaxUses)
		m_pMap->UnloadData(DataIndex);
}

void CMapAnalysis::UnloadTiles()
{
	if(!m_pGraphics->IsTileBufferingEnabled())
		return;
	for(const CWorldLayer &Layer : m_vLayers)
	{
		if(Layer.m_pLayer->m_Type == LAYERTYPE_TILES)
			UnloadData(reinterpret_cast<const CMapItemLayerTilemap *>(Layer.m_pLayer)->m_Data, 1);
	}
}

const char *CMapAnalysis::ImageName(int Image) const
{
	int Start, Num;
	m_pMap->GetType(MAPITEMTYPE_IMAGE, &Start, &Num);
	if(Image < 0 || Image >= Num)
		return "";
	const char *pName = m_pMap->GetDataString(static_cast<const CMapItemImage_v2 *>(m_pMap->GetItem(Start + Image))->m_ImageName);
	return pName == nullptr ? "" : pName;
}

bool CMapAnalysis::IsText(int Image) const
{
	const char *pName = ImageName(Image);
	if(str_find_nocase(pName, "texture") || str_find_nocase(pName, "design"))
		return false;
	static constexpr const char *TEXT_NAMES[] = {"font", "schrift", "alphabet", "letter", "text", "arrow", "sign", "sgn"};
	return std::any_of(std::begin(TEXT_NAMES), std::end(TEXT_NAMES), [&](const char *pText) { return str_find_nocase(pName, pText) != nullptr; });
}

bool CMapAnalysis::IsGrass(int Image) const
{
	const char *pName = ImageName(Image);
	return str_find_nocase(pName, "grass") || (str_find_nocase(pName, "jungle") && !str_find_nocase(pName, "unhook"));
}

bool CMapAnalysis::HasLargeQuads(const CWorldLayer &Layer) const
{
	static constexpr float LARGE_SIZE = 10.0f * TILE_SIZE;
	float LargeArea = 0.0f;
	float SmallArea = 0.0f;
	for(const CQuad &Quad : Quads(Layer))
	{
		vec2 Min = vec2(fx2f(Quad.m_aPoints[0].x), fx2f(Quad.m_aPoints[0].y));
		vec2 Max = Min;
		for(int Point = 1; Point < 4; ++Point)
		{
			const vec2 Pos = vec2(fx2f(Quad.m_aPoints[Point].x), fx2f(Quad.m_aPoints[Point].y));
			Min = vec2(std::min(Min.x, Pos.x), std::min(Min.y, Pos.y));
			Max = vec2(std::max(Max.x, Pos.x), std::max(Max.y, Pos.y));
		}
		const vec2 Size = Max - Min;
		(Size.x >= LARGE_SIZE && Size.y >= LARGE_SIZE ? LargeArea : SmallArea) += Size.x * Size.y;
	}
	return LargeArea > SmallArea;
}

void CWorld3DMap::Clear()
{
	m_Prepared = false;
	m_Ready = false;
	m_vLayerInfos.clear();
	m_vBlockFlags.clear();
}

void CWorld3DMap::Prepare()
{
	Clear();
	const std::chrono::nanoseconds StartTime = time_get_nanoseconds();
	IMap *pMap = GameClient()->Map();
	const CMapItemLayerTilemap *pGameLayer = GameClient()->Layers()->GameLayer();
	if(!pMap->IsLoaded() || pGameLayer == nullptr || pMap->GetData(pGameLayer->m_Data) == nullptr)
		return;
	m_Prepared = true;
	if(pGameLayer->m_Width > MAX_3D_MAP_SIZE || pGameLayer->m_Height > MAX_3D_MAP_SIZE || (size_t)pGameLayer->m_Width * pGameLayer->m_Height > MAX_MAP_CELLS)
	{
		log_warn("world3d", "Map '%s' is too large to be drawn in 3D. Size=%dx%d", pMap->BaseName(), pGameLayer->m_Width, pGameLayer->m_Height);
		return;
	}

	CMapAnalysis Analysis(Graphics(), pMap, GameClient()->Layers());
	Analysis.Run();
	m_vLayerInfos = std::move(Analysis.m_vLayerInfos);
	m_vBlockFlags = std::move(Analysis.m_vBlockFlags);
	m_NumBlocksX = Analysis.m_NumBlocksX;
	m_NumBlocksY = Analysis.m_NumBlocksY;
	Graphics()->Set3DMap(Analysis.m_Width, Analysis.m_Height, Analysis.m_pCells, Analysis.m_pFreezeColors, Analysis.m_pFreezeShapes);
	m_Ready = true;
	Analysis.LogResult(time_get_nanoseconds() - StartTime);
}

const CWorld3DMap::CLayerInfo *CWorld3DMap::LayerInfo(int Index) const
{
	if(Index < 0 || Index >= (int)m_vLayerInfos.size())
		return nullptr;
	return &m_vLayerInfos[Index];
}

bool CWorld3DMap::CoversTees() const
{
	return std::any_of(m_vLayerInfos.begin(), m_vLayerInfos.end(), [](const CLayerInfo &Info) { return Info.m_Place == EPlace::FRONT && Info.m_HasTerrain; });
}

uint8_t CWorld3DMap::TerrainFlags(vec2 TopLeft, vec2 BottomRight) const
{
	const auto &&Block = [](float Pos, int Num) { return std::clamp((int)std::floor(Pos / (BLOCK_SIZE * TILE_SIZE)), 0, Num - 1); };
	const int Right = Block(BottomRight.x, m_NumBlocksX);
	const int Bottom = Block(BottomRight.y, m_NumBlocksY);
	uint8_t Result = 0;
	for(int y = Block(TopLeft.y, m_NumBlocksY); y <= Bottom; ++y)
	{
		for(int x = Block(TopLeft.x, m_NumBlocksX); x <= Right; ++x)
			Result |= m_vBlockFlags[(size_t)y * m_NumBlocksX + x];
	}
	return Result;
}
