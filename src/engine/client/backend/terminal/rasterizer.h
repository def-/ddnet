#ifndef ENGINE_CLIENT_BACKEND_TERMINAL_RASTERIZER_H
#define ENGINE_CLIENT_BACKEND_TERMINAL_RASTERIZER_H

#include <base/color.h>
#include <base/vmath.h>

#include <cstddef>
#include <cstdint>
#include <vector>

// Colors are stored as R, G, B, A bytes in memory. Texels are premultiplied.
class CRasterTexture
{
public:
	static constexpr int LAYERS_PER_AXIS = 16;

	class CLevel
	{
	public:
		int m_Width;
		int m_Height;
		std::vector<uint32_t> m_vTexels;
	};

	CRasterTexture(const uint8_t *pData, int Width, int Height, bool Layered);
	// Creates a white texture that only has an alpha channel
	CRasterTexture(const uint8_t *pAlpha, int Width, int Height);

	void UpdateAlpha(const uint8_t *pAlpha, int X, int Y, int Width, int Height);

	int LevelIndex(float TexelsPerPixel) const;
	const CLevel &Level(int Index) const { return m_vLevels[Index]; }
	const uint32_t *Texels(int Index, int Layer) const;
	int NumLevels() const { return m_vLevels.size(); }
	int NumLayers() const { return m_vLayerFlags.size(); }
	bool IsOpaque(int Layer) const { return (m_vLayerFlags[Layer] & LAYER_OPAQUE) != 0; }
	bool IsEmpty(int Layer) const { return (m_vLayerFlags[Layer] & LAYER_EMPTY) != 0; }
	size_t MemoryUsage() const;

private:
	static constexpr uint8_t LAYER_OPAQUE = 1 << 0;
	static constexpr uint8_t LAYER_EMPTY = 1 << 1;

	std::vector<CLevel> m_vLevels;
	std::vector<uint8_t> m_vLayerFlags;

	void AddLevels();
	static void UpdateLevel(const CLevel &Source, CLevel &Target, int Layer, int X0, int Y0, int X1, int Y1);
};

class CRasterText
{
public:
	char32_t m_Char = 0;
	char32_t m_aCombining[2] = {0, 0};
	uint32_t m_Color = 0;
	uint8_t m_Alpha = 255; // the color is already blended with the background
	uint8_t m_Visibility = 0;
	uint8_t m_Attributes = 0;
};

class CRasterTarget
{
public:
	uint32_t *m_pPixels = nullptr;
	int m_Width = 0;
	int m_Height = 0;

	CRasterText *m_pTexts = nullptr;
	bool m_HasTexts = false;
	int m_Columns = 0;
	int m_Rows = 0;
	int m_CellWidth = 1;
	int m_CellHeight = 1;
};

class CRasterizer
{
public:
	static constexpr int MAX_ALIGNED_STEP = 2; // texels per pixel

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

	enum class EWrap
	{
		REPEAT,
		CLAMP,
		TILES, // repeated without a transition between the opposite edges
	};

	class CSpan
	{
	public:
		const uint32_t *m_pTexels = nullptr;
		int m_Width = 0;
		int m_Height = 0;
		int64_t m_U = 0;
		int64_t m_V = 0;
		int64_t m_StepU = 0;
		int64_t m_StepV = 0;
		uint32_t m_Color = 0;
		int64_t m_aChannels[4] = {0, 0, 0, 0};
		int64_t m_aChannelSteps[4] = {0, 0, 0, 0};
	};
	typedef void (*FSpanFunction)(uint32_t *pPixels, int NumPixels, CSpan Span);

	// Rows are only drawn if they are inside of the band. This way multiple
	// rasterizers can draw the same primitives to different bands in parallel.
	void SetTarget(const CRasterTarget &Target, int BandBegin, int BandEnd);
	void SetClip(int X0, int Y0, int X1, int Y1);
	void ResetClip();
	void SetBlend(EBlend Blend) { m_Blend = Blend; }
	void SetTexture(const CRasterTexture *pTexture) { m_pTexture = pTexture; }
	void SetWrap(EWrap Wrap) { m_Wrap = Wrap; }

	bool IsVisible(float Top, float Bottom) const { return Bottom > m_ClipY0 && Top < m_ClipY1; }

	void Clear(uint32_t Color);
	void DrawQuad(const CVertex (&aVertices)[4], int Layer);
	void DrawTriangle(const CVertex (&aVertices)[3], int Layer);
	void DrawLine(const CVertex (&aVertices)[2]);
	void DrawText(int Column, int Row, const CRasterText &Text);

	static uint32_t PackColor(const ColorRGBA &Color);

private:
	class CGradient
	{
	public:
		vec2 m_Origin;
		vec2 m_Tex;
		vec2 m_TexStepX;
		vec2 m_TexStepY;
		bool m_UniformColor;
		float m_aChannels[4];
		float m_aChannelStepsX[4];
		float m_aChannelStepsY[4];
	};

	CRasterTarget m_Target;
	int m_BandBegin = 0;
	int m_BandEnd = 0;
	int m_ClipX0 = 0;
	int m_ClipY0 = 0;
	int m_ClipX1 = 0;
	int m_ClipY1 = 0;
	EBlend m_Blend = EBlend::ALPHA;
	const CRasterTexture *m_pTexture = nullptr;
	EWrap m_Wrap = EWrap::REPEAT;

	std::vector<float> m_vLeft;
	std::vector<float> m_vRight;

	CSpan m_Span;
	CGradient m_Gradient;
	FSpanFunction m_pfnSpan = nullptr;

	bool PrepareSpans(const CVertex &Vertex0, const CVertex &Vertex1, const CVertex &Vertex2, int Layer);
	void DrawRect(float X0, float Y0, float X1, float Y1);
	void DrawPolygon(const CVertex *pVertices, int NumVertices);
	void DrawSpan(int X0, int X1, int Y);
	void CoverTexts(int X0, int X1, int Y);
	uint32_t AverageColor(int Column, int Row) const;
};

#endif
