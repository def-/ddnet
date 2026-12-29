#ifndef ENGINE_CLIENT_BACKEND_SOFTWARE_RASTERIZER_H
#define ENGINE_CLIENT_BACKEND_SOFTWARE_RASTERIZER_H

#include <base/color.h>
#include <base/vmath.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class CRasterTexture
{
public:
	static constexpr uint32_t TRANSPARENT_ALPHA = 32;
	static constexpr int LAYERS_PER_AXIS = 16;

	enum class EOpacity : uint8_t
	{
		EMPTY,
		SOLID,
		MIXED,
	};

	class CLevel
	{
	public:
		int m_Width;
		int m_Height;
		std::unique_ptr<uint32_t[]> m_pTexels;
	};

	CRasterTexture(uint8_t *pData, int Width, int Height, bool Layered, int MaxSize);

	CRasterTexture(const uint8_t *pData, int Width, int Height);

	void UpdateText(const uint8_t *pData, int X, int Y, int Width, int Height);

	bool IsText() const { return m_pText != nullptr; }
	const uint8_t *Text() const { return m_pText.get(); }
	int Width() const { return m_Width; }
	int Height() const { return m_Height; }
	int NumLevels() const { return m_vLevels.size(); }
	const CLevel &Level(int Index) const { return m_vLevels[Index]; }
	EOpacity Opacity(int Layer) const { return m_vLayers[Layer].m_Opacity; }
	const uint32_t *Texels(int Level, int Layer) const { return &m_vLevels[Level].m_pTexels[(size_t)m_vLayers[Layer].m_Slot * m_vLevels[Level].m_Width * m_vLevels[Level].m_Height]; }
	int NumLayers() const { return m_vLayers.size(); }
	size_t MemoryUsage() const;

private:
	class CLayer
	{
	public:
		EOpacity m_Opacity;
		uint8_t m_Slot;
	};

	int m_Width;
	int m_Height;
	std::vector<CLevel> m_vLevels;
	std::vector<CLayer> m_vLayers;
	std::unique_ptr<uint8_t[]> m_pText;
};

class CTileCache
{
public:
	static constexpr int MAX_TILE_SIZE = 64;
	static constexpr int NUM_ORIENTATIONS = 8;

	class CTileSet
	{
	public:
		static constexpr int NUM_SIZES = 3;

		const CRasterTexture *m_pTexture;
		uint32_t m_Color;
		int m_MinWidth;
		int m_MinHeight;
		uint16_t m_aaaTables[NUM_SIZES][NUM_SIZES][NUM_ORIENTATIONS];
	};

	class CSprite
	{
	public:
		enum class EType : uint8_t
		{
			EMPTY,
			UNIFORM,
			MIXED,
		};

		class CRow
		{
		public:
			uint8_t m_Begin;
			uint8_t m_End;
			uint8_t m_UniformBegin;
			uint8_t m_UniformEnd;
		};

		EType m_Type;
		uint8_t m_InvAlpha;
		uint16_t m_Stride;

		const uint16_t *Pixels() const { return reinterpret_cast<const uint16_t *>(this + 1); }
		const CRow *Rows(int Height) const { return reinterpret_cast<const CRow *>(Pixels() + m_Stride * Height); }
		const uint8_t *InvAlphas(int Height) const { return reinterpret_cast<const uint8_t *>(Rows(Height) + Height); }
	};

	explicit CTileCache(size_t Size);
	void Clear();
	CTileSet *TileSet(const CRasterTexture *pTexture, uint32_t Color, int MinWidth, int MinHeight);

	const CSprite *Sprite(CTileSet *&pTileSet, int Width, int Height, int Orientation, int Index)
	{
		const size_t Table = pTileSet->m_aaaTables[Height - pTileSet->m_MinHeight][Width - pTileSet->m_MinWidth][Orientation];
		if(Table != 0)
		{
			const size_t Position = reinterpret_cast<const uint16_t *>(Unit(Table))[Index];
			if(Position != 0)
				return reinterpret_cast<const CSprite *>(Unit(Position));
		}
		return AddSprite(pTileSet, Width, Height, Orientation, Index);
	}

private:
	static constexpr size_t MAX_TILE_SETS = 64;
	static constexpr size_t UNIT_SIZE = 32;

	std::unique_ptr<uint32_t[]> m_pData;
	size_t m_NumUnits;
	size_t m_NumUsedUnits;
	size_t m_NumTileSets;
	CTileSet m_aTileSets[MAX_TILE_SETS];

	uint32_t *Unit(size_t Position) const { return &m_pData[Position * (UNIT_SIZE / sizeof(uint32_t))]; }
	static size_t NumUnits(size_t Size) { return (Size + UNIT_SIZE - 1) / UNIT_SIZE; }
	const CSprite *AddSprite(CTileSet *&pTileSet, int Width, int Height, int Orientation, int Index);
};

class CTextTexels
{
	uint32_t m_Color = 0;
	uint32_t m_aTexels[CRasterTexture::TRANSPARENT_ALPHA + 1];

public:
	CTextTexels();
	void SetColor(uint32_t Color);
	const uint32_t *Texels() const { return m_aTexels; }
};

class CRasterizer
{
public:
	class CVertex
	{
	public:
		vec2 m_Pos;
		vec2 m_Tex;
		uint32_t m_Color;
	};

	enum class EBlend
	{
		NONE,
		ALPHA,
		ADDITIVE,
	};

	CRasterizer();

	void SetTarget(uint16_t *pPixels, int Stride, int Width, int Height);
	void SetClip(int X, int Y, int Width, int Height);
	void ResetClip();
	void SetBlend(EBlend Blend) { m_Blend = Blend; }

	void SetTexture(const CRasterTexture *pTexture, bool Clamp);

	void Finish();
	void Clear(ColorRGBA Color);
	void DrawQuad(const CVertex (&aVertices)[4], int Layer = 0);
	void DrawTriangle(const CVertex (&aVertices)[3], int Layer = 0);
	void DrawLine(const CVertex (&aVertices)[2]);

	bool BeginTiles(vec2 Offset, vec2 TileSize, uint32_t Color, ivec2 First, ivec2 Last);
	void DrawTile(int X, int Y, int Orientation, int Index);
	void DrawTiles(ivec2 First, ivec2 Last, int Orientation, int Index);

	static uint8_t TileOrientation(uint8_t TexCoords);

	void BeginGlyphs(const CRasterTexture &Text, const CRasterTexture &Outline);
	void SetGlyphColors(uint32_t TextColor, uint32_t OutlineColor);
	void DrawGlyph(ivec2 Pos, ivec2 TexPos, ivec2 Size);

	void ClearTiles() { m_TileCache.Clear(); }

private:
	static constexpr size_t TILE_CACHE_SIZE = 1024 * 1024;

	uint16_t *m_pPixels = nullptr;
	int m_Stride = 0;
	int m_Width = 0;
	int m_Height = 0;
	int m_ClipX0 = 0;
	int m_ClipY0 = 0;
	int m_ClipX1 = 0;
	int m_ClipY1 = 0;
	uint32_t m_ClearTexel = 0;
	std::vector<bool> m_vUnclearedRows;
	int m_NumUnclearedRows = 0;
	EBlend m_Blend = EBlend::ALPHA;
	const CRasterTexture *m_pTexture = nullptr;
	bool m_Clamp = false;

	CTextTexels m_TextTexels;
	CTextTexels m_OutlineTexels;
	const uint8_t *m_pGlyphs = nullptr;
	const uint8_t *m_pGlyphOutlines = nullptr;
	int m_GlyphStride = 0;

	CTileCache m_TileCache;
	CTileCache::CTileSet *m_pTileSet = nullptr;
	vec2 m_TileOffset;
	vec2 m_TileSize;
	uint32_t m_TileColor = 0;
	ivec2 m_FirstTile;
	std::vector<int> m_vTileColumns;
	std::vector<int> m_vTileRows;

	uint16_t *Row(int y) const { return &m_pPixels[(ptrdiff_t)y * m_Stride]; }
	uint16_t *BeginSpan(int X0, int X1, int Y, bool Opaque);
	bool Prepare(class CRasterShade &Shade, const CVertex &Vertex0, const CVertex &Vertex1, const CVertex &Vertex2, bool UniformColor, int Layer);
	void DrawRect(const CVertex (&aVertices)[4], int Layer);
	void DrawPolygon(const CVertex *pVertices, int NumVertices, bool UniformColor, int Layer);
};

#endif
