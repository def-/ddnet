#include "rasterizer.h"

#include <base/dbg.h>
#include <base/math.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

static constexpr uint32_t CHANNEL_MASK = 0x00FF00FF;
static constexpr int FRACTION_BITS = 16;
static constexpr float FRACTION_ONE = 1 << FRACTION_BITS;
static constexpr float EPSILON = 1.0f / 128.0f;
static constexpr uint32_t MIN_VISIBILITY = 24;
// Text below panels disappears earlier, because it cannot be told apart from text on the panels
static constexpr uint32_t MIN_COVERED_VISIBILITY = 48;

static uint32_t Scale(uint32_t Color, uint32_t Factor)
{
	return (((Color & CHANNEL_MASK) * Factor >> 8) & CHANNEL_MASK) | ((((Color >> 8) & CHANNEL_MASK) * Factor) & ~CHANNEL_MASK);
}

static uint32_t ToFactor(uint32_t Channel)
{
	return Channel + (Channel >> 7);
}

static uint32_t Modulate(uint32_t Texel, uint32_t Color)
{
	return ((Texel & 255) * ToFactor(Color & 255) >> 8) |
	       (((Texel >> 8) & 255) * ToFactor((Color >> 8) & 255) & 0xFF00) |
	       ((((Texel >> 16) & 255) * ToFactor((Color >> 16) & 255) & 0xFF00) << 8) |
	       (((Texel >> 24) * ToFactor(Color >> 24) & 0xFF00) << 16);
}

// Every channel gets 16 bits, so all of them can be calculated at once
static uint64_t Spread(uint32_t Color)
{
	return (Color & CHANNEL_MASK) | ((uint64_t)(Color & ~CHANNEL_MASK) << 24);
}

static uint32_t Unspread(uint64_t Channels)
{
	Channels = (Channels >> 8) & 0x00FF00FF00FF00FFu;
	return (uint32_t)Channels | (uint32_t)(Channels >> 24);
}

static uint32_t AddSaturated(uint32_t Color1, uint32_t Color2)
{
	uint32_t Even = (Color1 & CHANNEL_MASK) + (Color2 & CHANNEL_MASK);
	uint32_t Odd = ((Color1 >> 8) & CHANNEL_MASK) + ((Color2 >> 8) & CHANNEL_MASK);
	Even = (Even | (0x01000100 - ((Even >> 8) & 0x00010001))) & CHANNEL_MASK;
	Odd = (Odd | (0x01000100 - ((Odd >> 8) & 0x00010001))) & CHANNEL_MASK;
	return Even | (Odd << 8);
}

static uint32_t Premultiply(uint32_t Color)
{
	const uint32_t Alpha = Color >> 24;
	if(Alpha == 255)
		return Color;
	return (Scale(Color, ToFactor(Alpha)) & 0x00FFFFFF) | (Alpha << 24);
}

static int CeilToInt(float Value, int Min, int Max)
{
	if(!(Value > Min))
		return Min;
	if(Value >= Max)
		return Max;
	return (int)std::ceil(Value);
}

// Maps can contain arbitrary coordinates, which must not cause overflows while drawing a span
static int64_t ToFixedPoint(double Value)
{
	static constexpr double MAX_VALUE = 1 << 28;
	return absolute(Value) < MAX_VALUE ? (int64_t)(Value * FRACTION_ONE) : 0;
}

CRasterTexture::CRasterTexture(const uint8_t *pData, int Width, int Height, bool Layered)
{
	const int LayersPerAxis = Layered ? LAYERS_PER_AXIS : 1;
	dbg_assert(Width >= LayersPerAxis && Height >= LayersPerAxis, "Invalid texture size: %dx%d", Width, Height);
	CLevel Level;
	Level.m_Width = Width / LayersPerAxis;
	Level.m_Height = Height / LayersPerAxis;
	const size_t LayerSize = (size_t)Level.m_Width * Level.m_Height;
	const int NumLayers = LayersPerAxis * LayersPerAxis;
	Level.m_vTexels.resize(LayerSize * NumLayers);
	m_vLayerFlags.resize(NumLayers);

	uint32_t *pTexel = Level.m_vTexels.data();
	for(int Layer = 0; Layer < NumLayers; Layer++)
	{
		bool Opaque = true;
		bool Empty = true;
		const uint8_t *pLayer = pData + ((size_t)(Layer / LayersPerAxis) * Level.m_Height * Width + (size_t)(Layer % LayersPerAxis) * Level.m_Width) * 4;
		for(int y = 0; y < Level.m_Height; y++)
		{
			const uint8_t *pSource = pLayer + (size_t)y * Width * 4;
			for(int x = 0; x < Level.m_Width; x++, pSource += 4)
			{
				Opaque &= pSource[3] == 255;
				Empty &= pSource[3] == 0;
				*pTexel++ = Premultiply(pSource[0] | (pSource[1] << 8) | (pSource[2] << 16) | ((uint32_t)pSource[3] << 24));
			}
		}
		m_vLayerFlags[Layer] = (Opaque ? LAYER_OPAQUE : 0) | (Empty ? LAYER_EMPTY : 0);
	}
	m_vLevels.push_back(std::move(Level));
	AddLevels();
}

CRasterTexture::CRasterTexture(const uint8_t *pAlpha, int Width, int Height)
{
	CLevel Level;
	Level.m_Width = Width;
	Level.m_Height = Height;
	Level.m_vTexels.resize((size_t)Width * Height);
	m_vLayerFlags.resize(1);
	std::transform(pAlpha, pAlpha + Level.m_vTexels.size(), Level.m_vTexels.begin(), [](uint8_t Alpha) { return Alpha * 0x01010101u; });
	m_vLevels.push_back(std::move(Level));
	AddLevels();
}

void CRasterTexture::UpdateAlpha(const uint8_t *pAlpha, int X, int Y, int Width, int Height)
{
	CLevel &Level = m_vLevels[0];
	for(int y = 0; y < Height; y++)
		std::transform(&pAlpha[(size_t)y * Width], &pAlpha[(size_t)(y + 1) * Width], &Level.m_vTexels[(size_t)(Y + y) * Level.m_Width + X], [](uint8_t Alpha) { return Alpha * 0x01010101u; });

	int X1 = X + Width - 1;
	int Y1 = Y + Height - 1;
	for(int i = 1; i < NumLevels(); i++)
	{
		X /= 2;
		Y /= 2;
		X1 /= 2;
		Y1 /= 2;
		UpdateLevel(m_vLevels[i - 1], m_vLevels[i], 0, X, Y, std::min(X1 + 1, m_vLevels[i].m_Width), std::min(Y1 + 1, m_vLevels[i].m_Height));
	}
}

void CRasterTexture::AddLevels()
{
	while(m_vLevels.back().m_Width > 1 || m_vLevels.back().m_Height > 1)
	{
		CLevel Level;
		Level.m_Width = std::max(m_vLevels.back().m_Width / 2, 1);
		Level.m_Height = std::max(m_vLevels.back().m_Height / 2, 1);
		Level.m_vTexels.resize((size_t)Level.m_Width * Level.m_Height * NumLayers());
		for(int Layer = 0; Layer < NumLayers(); Layer++)
			UpdateLevel(m_vLevels.back(), Level, Layer, 0, 0, Level.m_Width, Level.m_Height);
		m_vLevels.push_back(std::move(Level));
	}
}

void CRasterTexture::UpdateLevel(const CLevel &Source, CLevel &Target, int Layer, int X0, int Y0, int X1, int Y1)
{
	const int ScaleX = Source.m_Width > 1 ? 2 : 1;
	const int ScaleY = Source.m_Height > 1 ? 2 : 1;
	const int NextX = ScaleX - 1;
	const int NextY = (ScaleY - 1) * Source.m_Width;
	const uint32_t *pSourceLayer = &Source.m_vTexels[(size_t)Layer * Source.m_Width * Source.m_Height];
	uint32_t *pTargetLayer = &Target.m_vTexels[(size_t)Layer * Target.m_Width * Target.m_Height];
	for(int y = Y0; y < Y1; y++)
	{
		for(int x = X0; x < X1; x++)
		{
			const uint32_t *pSource = &pSourceLayer[(size_t)(y * ScaleY) * Source.m_Width + x * ScaleX];
			const uint32_t aTexels[] = {pSource[0], pSource[NextX], pSource[NextY], pSource[NextY + NextX]};
			uint32_t Even = 0x00020002;
			uint32_t Odd = 0x00020002;
			for(const uint32_t Texel : aTexels)
			{
				Even += Texel & CHANNEL_MASK;
				Odd += (Texel >> 8) & CHANNEL_MASK;
			}
			pTargetLayer[(size_t)y * Target.m_Width + x] = ((Even >> 2) & CHANNEL_MASK) | (((Odd >> 2) & CHANNEL_MASK) << 8);
		}
	}
}

int CRasterTexture::LevelIndex(float TexelsPerPixel) const
{
	int Index = 0;
	while(Index + 1 < NumLevels() && TexelsPerPixel > 1.41f)
	{
		TexelsPerPixel /= 2.0f;
		Index++;
	}
	return Index;
}

const uint32_t *CRasterTexture::Texels(int Index, int Layer) const
{
	const CLevel &Level = m_vLevels[Index];
	return &Level.m_vTexels[(size_t)Layer * Level.m_Width * Level.m_Height];
}

size_t CRasterTexture::MemoryUsage() const
{
	size_t Size = 0;
	for(const CLevel &Level : m_vLevels)
		Size += Level.m_vTexels.size() * sizeof(uint32_t);
	return Size;
}

// The texels on both sides of a position
class CTexelPair
{
public:
	int m_First;
	int m_Second;
};

class CWrapMask
{
public:
	static CTexelPair Wrap(int64_t Position, uint32_t Fraction, int Size) { return {(int)(Position & (Size - 1)), (int)((Position + 1) & (Size - 1))}; }
};

class CWrapModulo
{
public:
	static CTexelPair Wrap(int64_t Position, uint32_t Fraction, int Size)
	{
		const int Remainder = Position % Size;
		const int First = Remainder < 0 ? Remainder + Size : Remainder;
		return {First, First + 1 < Size ? First + 1 : 0};
	}
};

class CWrapClamp
{
public:
	static CTexelPair Wrap(int64_t Position, uint32_t Fraction, int Size) { return {(int)std::clamp<int64_t>(Position, 0, Size - 1), (int)std::clamp<int64_t>(Position + 1, 0, Size - 1)}; }
};

class CWrapTiles
{
public:
	static CTexelPair Wrap(int64_t Position, uint32_t Fraction, int Size)
	{
		const CTexelPair Texels = CWrapModulo::Wrap(Position, Fraction, Size);
		if(Texels.m_Second != 0)
			return Texels;
		const int Edge = Fraction < 8 ? Texels.m_First : Texels.m_Second;
		return {Edge, Edge};
	}
};

template<typename TWrap>
static uint32_t Sample(const CRasterizer::CSpan &Span)
{
	const uint32_t FractionX = (Span.m_U >> (FRACTION_BITS - 4)) & 15;
	const uint32_t FractionY = (Span.m_V >> (FRACTION_BITS - 4)) & 15;
	const CTexelPair X = TWrap::Wrap(Span.m_U >> FRACTION_BITS, FractionX, Span.m_Width);
	const CTexelPair Y = TWrap::Wrap(Span.m_V >> FRACTION_BITS, FractionY, Span.m_Height);
	const uint32_t *pRow0 = &Span.m_pTexels[(ptrdiff_t)Y.m_First * Span.m_Width];
	const uint32_t *pRow1 = &Span.m_pTexels[(ptrdiff_t)Y.m_Second * Span.m_Width];

	const uint32_t Weight11 = FractionX * FractionY;
	const uint32_t Weight10 = FractionX * 16 - Weight11;
	const uint32_t Weight01 = FractionY * 16 - Weight11;
	const uint32_t Weight00 = 256 - Weight10 - Weight01 - Weight11;
	return Unspread(Spread(pRow0[X.m_First]) * Weight00 + Spread(pRow0[X.m_Second]) * Weight10 + Spread(pRow1[X.m_First]) * Weight01 + Spread(pRow1[X.m_Second]) * Weight11);
}

template<CRasterizer::EBlend Blend>
static uint32_t BlendPixel(uint32_t Pixel, uint32_t Color)
{
	if constexpr(Blend == CRasterizer::EBlend::NONE)
		return Color;
	else if constexpr(Blend == CRasterizer::EBlend::ALPHA)
		return Color + Scale(Pixel, 256 - ToFactor(Color >> 24));
	else
		return AddSaturated(Pixel, Color);
}

enum class EShade
{
	TEXEL,
	TEXEL_ALPHA,
	TEXEL_COLOR,
	TEXEL_GRADIENT,
	COLOR,
	GRADIENT,
};

static uint32_t GradientColor(CRasterizer::CSpan &Span)
{
	uint32_t Color = 0;
	for(int Channel = 0; Channel < 4; Channel++)
	{
		Color |= (uint32_t)std::clamp<int64_t>(Span.m_aChannels[Channel] >> FRACTION_BITS, 0, 255) << (Channel * 8);
		Span.m_aChannels[Channel] += Span.m_aChannelSteps[Channel];
	}
	return Color;
}

template<EShade Shade, CRasterizer::EBlend Blend, typename TWrap>
static void ShadeSpan(uint32_t *pPixels, int NumPixels, CRasterizer::CSpan Span)
{
	const uint32_t AlphaFactor = ToFactor(Span.m_Color >> 24);
	for(uint32_t *pEnd = pPixels + NumPixels; pPixels != pEnd; ++pPixels)
	{
		uint32_t Color;
		if constexpr(Shade == EShade::COLOR)
		{
			Color = Span.m_Color;
		}
		else if constexpr(Shade == EShade::GRADIENT)
		{
			Color = GradientColor(Span);
		}
		else
		{
			Color = Sample<TWrap>(Span);
			Span.m_U += Span.m_StepU;
			Span.m_V += Span.m_StepV;
			if constexpr(Shade == EShade::TEXEL_ALPHA)
				Color = Scale(Color, AlphaFactor);
			else if constexpr(Shade == EShade::TEXEL_COLOR)
				Color = Modulate(Color, Span.m_Color);
			else if constexpr(Shade == EShade::TEXEL_GRADIENT)
				Color = Modulate(Color, GradientColor(Span));
		}
		*pPixels = BlendPixel<Blend>(*pPixels, Color);
	}
}

// The lines of texels on both sides of a span that is parallel to an axis of the texture
class CTexelLines
{
	const uint32_t *m_pLine0;
	const uint32_t *m_pLine1;
	int m_Stride;
	uint32_t m_aWeights0[4];
	uint32_t m_aWeights1[4];

public:
	CTexelLines(const uint32_t *pLine0, const uint32_t *pLine1, int Stride, uint32_t Fraction, uint32_t Color) :
		m_pLine0(pLine0), m_pLine1(pLine1), m_Stride(Stride)
	{
		for(int Channel = 0; Channel < 4; Channel++)
		{
			const uint32_t Factor = ToFactor((Color >> (Channel * 8)) & 255);
			m_aWeights0[Channel] = (16 - Fraction) * Factor;
			m_aWeights1[Channel] = Fraction * Factor;
		}
	}

	// Interpolates between the lines, every channel gets 16 bits
	uint64_t Texel(int Position) const
	{
		const uint32_t Texel0 = m_pLine0[(ptrdiff_t)Position * m_Stride];
		const uint32_t Texel1 = m_pLine1[(ptrdiff_t)Position * m_Stride];
		uint64_t Result = 0;
		for(int Channel = 0; Channel < 4; Channel++)
			Result |= (uint64_t)((((Texel0 >> (Channel * 8)) & 255) * m_aWeights0[Channel] + ((Texel1 >> (Channel * 8)) & 255) * m_aWeights1[Channel]) >> 8) << (Channel * 16);
		return Result;
	}
};

// Quads that are not rotated or only by 90 degrees are drawn faster, because
// the interpolation between the lines is the same for the whole span.
template<CRasterizer::EBlend Blend, typename TWrap>
static void ShadeAlignedSpan(uint32_t *pPixels, int NumPixels, CRasterizer::CSpan Span)
{
	const uint32_t FractionX = (Span.m_U >> (FRACTION_BITS - 4)) & 15;
	const uint32_t FractionY = (Span.m_V >> (FRACTION_BITS - 4)) & 15;
	const CTexelPair X = TWrap::Wrap(Span.m_U >> FRACTION_BITS, FractionX, Span.m_Width);
	const CTexelPair Y = TWrap::Wrap(Span.m_V >> FRACTION_BITS, FractionY, Span.m_Height);
	const bool Horizontal = Span.m_StepV == 0;
	const CTexelLines Lines = Horizontal ?
					  CTexelLines(&Span.m_pTexels[(ptrdiff_t)Y.m_First * Span.m_Width], &Span.m_pTexels[(ptrdiff_t)Y.m_Second * Span.m_Width], 1, FractionY, Span.m_Color) :
					  CTexelLines(&Span.m_pTexels[X.m_First], &Span.m_pTexels[X.m_Second], Span.m_Width, FractionX, Span.m_Color);
	const int Size = Horizontal ? Span.m_Width : Span.m_Height;
	const int64_t Step = Horizontal ? Span.m_StepU : Span.m_StepV;
	int64_t Start = Horizontal ? Span.m_U : Span.m_V;

	while(NumPixels > 0)
	{
		static constexpr int MAX_PIXELS = 128;
		const int Num = std::min(NumPixels, MAX_PIXELS);
		const int64_t Last = Start + Step * (Num - 1);
		const int64_t First = std::min(Start, Last) >> FRACTION_BITS;
		const int NumTexels = (std::max(Start, Last) >> FRACTION_BITS) - First + 2;

		uint64_t aTexels[MAX_PIXELS * CRasterizer::MAX_ALIGNED_STEP + 2];
		for(int i = 0; i < NumTexels; i++)
			aTexels[i] = Lines.Texel(TWrap::Wrap(First + i, 0, Size).m_First);

		uint32_t aColors[MAX_PIXELS];
		int Position = Start - (First << FRACTION_BITS);
		for(int i = 0; i < Num; i++, Position += Step)
		{
			const uint32_t Fraction = (Position >> (FRACTION_BITS - 4)) & 15;
			const uint64_t *pTexel = &aTexels[Position >> FRACTION_BITS];
			const uint64_t Channels = ((pTexel[0] * (16 - Fraction) + pTexel[1] * Fraction) >> 8) & 0x00FF00FF00FF00FFu;
			const uint64_t Pairs = (Channels | (Channels >> 8)) & 0x0000FFFF0000FFFFu;
			aColors[i] = (uint32_t)(Pairs | (Pairs >> 16));
		}
		for(int i = 0; i < Num; i++)
			pPixels[i] = BlendPixel<Blend>(pPixels[i], aColors[i]);

		pPixels += Num;
		NumPixels -= Num;
		Start += Step * Num;
	}
}

template<typename TWrap>
static CRasterizer::FSpanFunction SelectAlignedBlend(CRasterizer::EBlend Blend)
{
	switch(Blend)
	{
	case CRasterizer::EBlend::NONE: return ShadeAlignedSpan<CRasterizer::EBlend::NONE, TWrap>;
	case CRasterizer::EBlend::ALPHA: return ShadeAlignedSpan<CRasterizer::EBlend::ALPHA, TWrap>;
	case CRasterizer::EBlend::ADDITIVE: return ShadeAlignedSpan<CRasterizer::EBlend::ADDITIVE, TWrap>;
	}
	dbg_assert_failed("Invalid blend mode: %d", (int)Blend);
}

template<EShade Shade, typename TWrap>
static CRasterizer::FSpanFunction SelectBlend(CRasterizer::EBlend Blend)
{
	switch(Blend)
	{
	case CRasterizer::EBlend::NONE: return ShadeSpan<Shade, CRasterizer::EBlend::NONE, TWrap>;
	case CRasterizer::EBlend::ALPHA: return ShadeSpan<Shade, CRasterizer::EBlend::ALPHA, TWrap>;
	case CRasterizer::EBlend::ADDITIVE: return ShadeSpan<Shade, CRasterizer::EBlend::ADDITIVE, TWrap>;
	}
	dbg_assert_failed("Invalid blend mode: %d", (int)Blend);
}

template<EShade Shade>
static CRasterizer::FSpanFunction SelectWrap(CRasterizer::EBlend Blend, CRasterizer::EWrap Wrap, int Width, int Height)
{
	if(Wrap == CRasterizer::EWrap::CLAMP)
		return SelectBlend<Shade, CWrapClamp>(Blend);
	if(Wrap == CRasterizer::EWrap::TILES)
		return SelectBlend<Shade, CWrapTiles>(Blend);
	if((Width & (Width - 1)) == 0 && (Height & (Height - 1)) == 0)
		return SelectBlend<Shade, CWrapMask>(Blend);
	return SelectBlend<Shade, CWrapModulo>(Blend);
}

uint32_t CRasterizer::PackColor(const ColorRGBA &Color)
{
	const auto &&Channel = [](float Value) { return (uint32_t)round_to_int(std::clamp(Value, 0.0f, 1.0f) * 255.0f); };
	return Channel(Color.r) | (Channel(Color.g) << 8) | (Channel(Color.b) << 16) | (Channel(Color.a) << 24);
}

void CRasterizer::SetTarget(const CRasterTarget &Target, int BandBegin, int BandEnd)
{
	m_Target = Target;
	m_BandBegin = BandBegin;
	m_BandEnd = BandEnd;
	m_vLeft.resize(BandEnd - BandBegin);
	m_vRight.resize(BandEnd - BandBegin);
	ResetClip();
}

void CRasterizer::SetClip(int X0, int Y0, int X1, int Y1)
{
	m_ClipX0 = std::clamp(X0, 0, m_Target.m_Width);
	m_ClipX1 = std::clamp(X1, m_ClipX0, m_Target.m_Width);
	m_ClipY0 = std::clamp(Y0, m_BandBegin, m_BandEnd);
	m_ClipY1 = std::clamp(Y1, m_ClipY0, m_BandEnd);
}

void CRasterizer::ResetClip()
{
	SetClip(0, m_BandBegin, m_Target.m_Width, m_BandEnd);
}

void CRasterizer::Clear(uint32_t Color)
{
	std::fill(&m_Target.m_pPixels[(size_t)m_BandBegin * m_Target.m_Width], &m_Target.m_pPixels[(size_t)m_BandEnd * m_Target.m_Width], Color | 0xFF000000);
	if(m_Target.m_HasTexts)
	{
		const auto &&RowTexts = [&](int Y) { return &m_Target.m_pTexts[(size_t)std::min(Y / m_Target.m_CellHeight, m_Target.m_Rows) * m_Target.m_Columns]; };
		std::fill(RowTexts(m_BandBegin), RowTexts(m_BandEnd), CRasterText());
		m_Target.m_HasTexts = false;
	}
}

bool CRasterizer::PrepareSpans(const CVertex &Vertex0, const CVertex &Vertex1, const CVertex &Vertex2, int Layer)
{
	const vec2 Edge1 = Vertex1.m_Pos - Vertex0.m_Pos;
	const vec2 Edge2 = Vertex2.m_Pos - Vertex0.m_Pos;
	const float Determinant = Edge1.x * Edge2.y - Edge2.x * Edge1.y;
	if(Determinant == 0.0f || !std::isfinite(Determinant))
		return false;
	const auto &&StepX = [&](float Value1, float Value2) { return (Value1 * Edge2.y - Value2 * Edge1.y) / Determinant; };
	const auto &&StepY = [&](float Value1, float Value2) { return (Value2 * Edge1.x - Value1 * Edge2.x) / Determinant; };

	m_Gradient.m_Origin = Vertex0.m_Pos;
	m_Gradient.m_UniformColor = Vertex0.m_Color == Vertex1.m_Color && Vertex0.m_Color == Vertex2.m_Color;
	if(m_Gradient.m_UniformColor)
	{
		if((Vertex0.m_Color >> 24) == 0 && m_Blend != EBlend::NONE)
			return false;
		m_Span.m_Color = Premultiply(Vertex0.m_Color);
	}
	else
	{
		const uint32_t aColors[] = {Premultiply(Vertex0.m_Color), Premultiply(Vertex1.m_Color), Premultiply(Vertex2.m_Color)};
		m_Span.m_Color = 0;
		for(int Channel = 0; Channel < 4; Channel++)
		{
			const auto &&Value = [&](int Vertex) { return (float)((aColors[Vertex] >> (Channel * 8)) & 255); };
			m_Gradient.m_aChannels[Channel] = Value(0);
			m_Gradient.m_aChannelStepsX[Channel] = StepX(Value(1) - Value(0), Value(2) - Value(0));
			m_Gradient.m_aChannelStepsY[Channel] = StepY(Value(1) - Value(0), Value(2) - Value(0));
			m_Span.m_aChannelSteps[Channel] = ToFixedPoint(m_Gradient.m_aChannelStepsX[Channel]);
		}
	}

	if(m_pTexture == nullptr)
	{
		if(!m_Gradient.m_UniformColor)
			m_pfnSpan = SelectBlend<EShade::GRADIENT, CWrapClamp>(m_Blend);
		else if(m_Blend == EBlend::ALPHA && (m_Span.m_Color >> 24) == 255)
			m_pfnSpan = SelectBlend<EShade::COLOR, CWrapClamp>(EBlend::NONE);
		else
			m_pfnSpan = SelectBlend<EShade::COLOR, CWrapClamp>(m_Blend);
		return true;
	}

	Layer = std::clamp(Layer, 0, m_pTexture->NumLayers() - 1);
	if(m_pTexture->IsEmpty(Layer) && m_Blend != EBlend::NONE)
		return false;

	const vec2 Tex1 = Vertex1.m_Tex - Vertex0.m_Tex;
	const vec2 Tex2 = Vertex2.m_Tex - Vertex0.m_Tex;
	const vec2 TexStepX(StepX(Tex1.x, Tex2.x), StepX(Tex1.y, Tex2.y));
	const vec2 TexStepY(StepY(Tex1.x, Tex2.x), StepY(Tex1.y, Tex2.y));
	const float TexelArea = absolute(TexStepX.x * TexStepY.y - TexStepX.y * TexStepY.x) * m_pTexture->Level(0).m_Width * m_pTexture->Level(0).m_Height;
	const int LevelIndex = m_pTexture->LevelIndex(std::sqrt(TexelArea));
	const CRasterTexture::CLevel &Level = m_pTexture->Level(LevelIndex);
	const vec2 TexScale(Level.m_Width, Level.m_Height);
	m_Gradient.m_Tex = Vertex0.m_Tex * TexScale - vec2(0.5f, 0.5f);
	m_Gradient.m_TexStepX = TexStepX * TexScale;
	m_Gradient.m_TexStepY = TexStepY * TexScale;
	m_Span.m_pTexels = m_pTexture->Texels(LevelIndex, Layer);
	m_Span.m_Width = Level.m_Width;
	m_Span.m_Height = Level.m_Height;
	m_Span.m_StepU = ToFixedPoint(m_Gradient.m_TexStepX.x);
	m_Span.m_StepV = ToFixedPoint(m_Gradient.m_TexStepX.y);

	const bool Aligned = (m_Span.m_StepU == 0 || m_Span.m_StepV == 0) && std::abs(m_Span.m_StepU + m_Span.m_StepV) <= MAX_ALIGNED_STEP << FRACTION_BITS;
	if(Aligned && m_Gradient.m_UniformColor && m_Wrap != EWrap::TILES)
	{
		const EBlend Blend = m_Blend == EBlend::ALPHA && (m_Span.m_Color >> 24) == 255 && m_pTexture->IsOpaque(Layer) ? EBlend::NONE : m_Blend;
		m_pfnSpan = m_Wrap == EWrap::CLAMP ? SelectAlignedBlend<CWrapClamp>(Blend) : SelectAlignedBlend<CWrapModulo>(Blend);
	}
	else if(!m_Gradient.m_UniformColor)
	{
		m_pfnSpan = SelectWrap<EShade::TEXEL_GRADIENT>(m_Blend, m_Wrap, Level.m_Width, Level.m_Height);
	}
	else if(m_Span.m_Color == 0xFFFFFFFF)
	{
		const EBlend Blend = m_Blend == EBlend::ALPHA && m_pTexture->IsOpaque(Layer) ? EBlend::NONE : m_Blend;
		m_pfnSpan = SelectWrap<EShade::TEXEL>(Blend, m_Wrap, Level.m_Width, Level.m_Height);
	}
	else if(m_Span.m_Color == (m_Span.m_Color >> 24) * 0x01010101)
	{
		m_pfnSpan = SelectWrap<EShade::TEXEL_ALPHA>(m_Blend, m_Wrap, Level.m_Width, Level.m_Height);
	}
	else
	{
		m_pfnSpan = SelectWrap<EShade::TEXEL_COLOR>(m_Blend, m_Wrap, Level.m_Width, Level.m_Height);
	}
	return true;
}

void CRasterizer::DrawSpan(int X0, int X1, int Y)
{
	if(X0 >= X1)
		return;

	const double OffsetX = X0 + 0.5 - m_Gradient.m_Origin.x;
	const double OffsetY = Y + 0.5 - m_Gradient.m_Origin.y;
	if(m_pTexture != nullptr)
	{
		m_Span.m_U = ToFixedPoint(m_Gradient.m_Tex.x + OffsetX * m_Gradient.m_TexStepX.x + OffsetY * m_Gradient.m_TexStepY.x);
		m_Span.m_V = ToFixedPoint(m_Gradient.m_Tex.y + OffsetX * m_Gradient.m_TexStepX.y + OffsetY * m_Gradient.m_TexStepY.y);
	}
	if(!m_Gradient.m_UniformColor)
	{
		for(int Channel = 0; Channel < 4; Channel++)
			m_Span.m_aChannels[Channel] = ToFixedPoint(m_Gradient.m_aChannels[Channel] + OffsetX * m_Gradient.m_aChannelStepsX[Channel] + OffsetY * m_Gradient.m_aChannelStepsY[Channel]);
	}
	m_pfnSpan(&m_Target.m_pPixels[(size_t)Y * m_Target.m_Width + X0], X1 - X0, m_Span);

	if(m_Target.m_HasTexts && Y % m_Target.m_CellHeight == m_Target.m_CellHeight / 2)
		CoverTexts(X0, X1, Y);
}

void CRasterizer::CoverTexts(int X0, int X1, int Y)
{
	const int Row = Y / m_Target.m_CellHeight;
	if(Row >= m_Target.m_Rows)
		return;
	const int Center = m_Target.m_CellWidth / 2;
	const int FirstColumn = (X0 - Center + m_Target.m_CellWidth - 1) / m_Target.m_CellWidth;
	const int EndColumn = std::min((X1 - 1 - Center + m_Target.m_CellWidth) / m_Target.m_CellWidth, m_Target.m_Columns);
	CRasterText *pTexts = &m_Target.m_pTexts[(size_t)Row * m_Target.m_Columns];
	for(int Column = std::max(FirstColumn, 0); Column < EndColumn; Column++)
	{
		CRasterText &Text = pTexts[Column];
		if(Text.m_Visibility == 0)
			continue;

		CSpan Span = m_Span;
		const int Offset = Column * m_Target.m_CellWidth + Center - X0;
		Span.m_U += Span.m_StepU * Offset;
		Span.m_V += Span.m_StepV * Offset;
		for(int Channel = 0; Channel < 4; Channel++)
			Span.m_aChannels[Channel] += Span.m_aChannelSteps[Channel] * Offset;

		m_pfnSpan(&Text.m_Color, 1, Span);
		if(m_Blend == EBlend::ADDITIVE)
			continue;
		uint32_t aCovered[] = {0, 0xFFFFFFFF};
		m_pfnSpan(&aCovered[0], 1, Span);
		m_pfnSpan(&aCovered[1], 1, Span);
		Text.m_Visibility = Text.m_Visibility * (((aCovered[1] >> 8) & 255) - ((aCovered[0] >> 8) & 255)) / 255;
		if(Text.m_Visibility < MIN_COVERED_VISIBILITY)
			Text = CRasterText();
	}
}

void CRasterizer::DrawRect(float X0, float Y0, float X1, float Y1)
{
	const int Left = CeilToInt(X0 - 0.5f, m_ClipX0, m_ClipX1);
	const int Right = CeilToInt(X1 - 0.5f, m_ClipX0, m_ClipX1);
	const int Top = CeilToInt(Y0 - 0.5f, m_ClipY0, m_ClipY1);
	const int Bottom = CeilToInt(Y1 - 0.5f, m_ClipY0, m_ClipY1);
	for(int y = Top; y < Bottom; y++)
		DrawSpan(Left, Right, y);
}

void CRasterizer::DrawPolygon(const CVertex *pVertices, int NumVertices)
{
	float MinY = pVertices[0].m_Pos.y;
	float MaxY = MinY;
	for(int i = 1; i < NumVertices; i++)
	{
		MinY = std::min(MinY, pVertices[i].m_Pos.y);
		MaxY = std::max(MaxY, pVertices[i].m_Pos.y);
	}
	const int Top = CeilToInt(MinY - 0.5f, m_ClipY0, m_ClipY1);
	const int Bottom = CeilToInt(MaxY - 0.5f, m_ClipY0, m_ClipY1);
	if(Top >= Bottom)
		return;

	float *pLeft = &m_vLeft[Top - m_BandBegin];
	float *pRight = &m_vRight[Top - m_BandBegin];
	std::fill(pLeft, pLeft + (Bottom - Top), std::numeric_limits<float>::max());
	std::fill(pRight, pRight + (Bottom - Top), std::numeric_limits<float>::lowest());
	for(int i = 0; i < NumVertices; i++)
	{
		vec2 Begin = pVertices[i].m_Pos;
		vec2 End = pVertices[(i + 1) % NumVertices].m_Pos;
		if(Begin.y > End.y)
			std::swap(Begin, End);
		const int EdgeTop = CeilToInt(Begin.y - 0.5f, Top, Bottom);
		const int EdgeBottom = CeilToInt(End.y - 0.5f, Top, Bottom);
		if(EdgeTop >= EdgeBottom)
			continue;
		const float Step = (End.x - Begin.x) / (End.y - Begin.y);
		for(int y = EdgeTop; y < EdgeBottom; y++)
		{
			const float X = Begin.x + (y + 0.5f - Begin.y) * Step;
			pLeft[y - Top] = std::min(pLeft[y - Top], X);
			pRight[y - Top] = std::max(pRight[y - Top], X);
		}
	}
	for(int y = Top; y < Bottom; y++)
		DrawSpan(CeilToInt(pLeft[y - Top] - 0.5f, m_ClipX0, m_ClipX1), CeilToInt(pRight[y - Top] - 0.5f, m_ClipX0, m_ClipX1), y);
}

static bool IsNear(float Value1, float Value2)
{
	return absolute(Value1 - Value2) < EPSILON;
}

static uint32_t ScaleAlpha(uint32_t Color, float Factor)
{
	return (Color & 0x00FFFFFF) | ((uint32_t)((Color >> 24) * Factor) << 24);
}

void CRasterizer::DrawQuad(const CVertex (&aVertices)[4], int Layer)
{
	const auto &[Vertex0, Vertex1, Vertex2, Vertex3] = aVertices;
	const auto &&IsParallelogram = [](const vec2 &Pos0, const vec2 &Pos1, const vec2 &Pos2, const vec2 &Pos3, float Tolerance) {
		return absolute(Pos0.x + Pos2.x - Pos1.x - Pos3.x) < Tolerance && absolute(Pos0.y + Pos2.y - Pos1.y - Pos3.y) < Tolerance;
	};
	const auto &&IsColorGradient = [&]() {
		if(Vertex0.m_Color == Vertex1.m_Color && Vertex2.m_Color == Vertex3.m_Color)
			return true;
		if(Vertex0.m_Color == Vertex3.m_Color && Vertex1.m_Color == Vertex2.m_Color)
			return true;
		for(int Shift = 0; Shift < 32; Shift += 8)
		{
			const auto &&Value = [Shift](const CVertex &Vertex) { return (int)((Vertex.m_Color >> Shift) & 255); };
			if(absolute(Value(Vertex0) + Value(Vertex2) - Value(Vertex1) - Value(Vertex3)) > 2)
				return false;
		}
		return true;
	};
	if(!IsParallelogram(Vertex0.m_Pos, Vertex1.m_Pos, Vertex2.m_Pos, Vertex3.m_Pos, 2 * EPSILON) ||
		(m_pTexture != nullptr && !IsParallelogram(Vertex0.m_Tex, Vertex1.m_Tex, Vertex2.m_Tex, Vertex3.m_Tex, 1.0f / 4096)) ||
		!IsColorGradient())
	{
		DrawTriangle({Vertex0, Vertex1, Vertex2}, Layer);
		DrawTriangle({Vertex0, Vertex2, Vertex3}, Layer);
		return;
	}

	const bool Straight = IsNear(Vertex0.m_Pos.y, Vertex1.m_Pos.y) && IsNear(Vertex1.m_Pos.x, Vertex2.m_Pos.x);
	const bool Turned = IsNear(Vertex0.m_Pos.x, Vertex1.m_Pos.x) && IsNear(Vertex1.m_Pos.y, Vertex2.m_Pos.y);
	if(!Straight && !Turned)
	{
		if(PrepareSpans(Vertex0, Vertex1, Vertex2, Layer))
			DrawPolygon(aVertices, 4);
		return;
	}

	vec2 Begin(std::min(Vertex0.m_Pos.x, Vertex2.m_Pos.x), std::min(Vertex0.m_Pos.y, Vertex2.m_Pos.y));
	vec2 End(std::max(Vertex0.m_Pos.x, Vertex2.m_Pos.x), std::max(Vertex0.m_Pos.y, Vertex2.m_Pos.y));
	if(Begin.x >= m_ClipX1 || End.x <= m_ClipX0 || Begin.y >= m_ClipY1 + 1 || End.y <= m_ClipY0 - 1)
		return;

	// Primitives that are thinner than a pixel would randomly appear and disappear
	const vec2 Size = End - Begin;
	if(Size.x >= 1.0f && Size.y >= 1.0f)
	{
		if(PrepareSpans(Vertex0, Vertex1, Vertex2, Layer))
			DrawRect(Begin.x, Begin.y, End.x, End.y);
		return;
	}
	float Coverage = 1.0f;
	if(Size.x < 1.0f)
	{
		Coverage *= Size.x;
		Begin.x = std::floor((Begin.x + End.x) / 2.0f);
		End.x = Begin.x + 1.0f;
	}
	if(Size.y < 1.0f)
	{
		Coverage *= Size.y;
		Begin.y = std::floor((Begin.y + End.y) / 2.0f);
		End.y = Begin.y + 1.0f;
	}
	CVertex aThin[] = {Vertex0, Vertex1, Vertex2};
	for(int i = 0; i < 3; i++)
	{
		const bool AtEndX = Straight ? i != 0 : i == 2;
		const bool AtEndY = Straight ? i == 2 : i != 0;
		const bool FlipX = Vertex0.m_Pos.x > Vertex2.m_Pos.x;
		const bool FlipY = Vertex0.m_Pos.y > Vertex2.m_Pos.y;
		aThin[i].m_Pos = vec2(AtEndX != FlipX ? End.x : Begin.x, AtEndY != FlipY ? End.y : Begin.y);
		aThin[i].m_Color = ScaleAlpha(aThin[i].m_Color, Coverage);
	}
	if(PrepareSpans(aThin[0], aThin[1], aThin[2], Layer))
		DrawRect(Begin.x, Begin.y, End.x, End.y);
}

void CRasterizer::DrawTriangle(const CVertex (&aVertices)[3], int Layer)
{
	if(PrepareSpans(aVertices[0], aVertices[1], aVertices[2], Layer))
		DrawPolygon(aVertices, 3);
}

void CRasterizer::DrawLine(const CVertex (&aVertices)[2])
{
	const vec2 Begin = aVertices[0].m_Pos;
	const vec2 End = aVertices[1].m_Pos;
	const vec2 Offset = absolute(End.x - Begin.x) > absolute(End.y - Begin.y) ? vec2(0.0f, 0.5f) : vec2(0.5f, 0.0f);
	const CVertex aQuad[] = {
		{Begin - Offset, vec2(0.0f, 0.0f), aVertices[0].m_Color},
		{End - Offset, vec2(0.0f, 0.0f), aVertices[1].m_Color},
		{End + Offset, vec2(0.0f, 0.0f), aVertices[1].m_Color},
		{Begin + Offset, vec2(0.0f, 0.0f), aVertices[0].m_Color}};
	const CRasterTexture *pTexture = m_pTexture;
	m_pTexture = nullptr;
	if(PrepareSpans(aQuad[0], aQuad[1], aQuad[2], 0))
		DrawPolygon(aQuad, 4);
	m_pTexture = pTexture;
}

uint32_t CRasterizer::AverageColor(int Column, int Row) const
{
	uint32_t aSums[3] = {0, 0, 0};
	for(int y = Row * m_Target.m_CellHeight; y < (Row + 1) * m_Target.m_CellHeight; y++)
	{
		const uint32_t *pPixels = &m_Target.m_pPixels[(size_t)y * m_Target.m_Width + Column * m_Target.m_CellWidth];
		for(int x = 0; x < m_Target.m_CellWidth; x++)
		{
			aSums[0] += pPixels[x] & 255;
			aSums[1] += (pPixels[x] >> 8) & 255;
			aSums[2] += (pPixels[x] >> 16) & 255;
		}
	}
	const uint32_t NumPixels = m_Target.m_CellWidth * m_Target.m_CellHeight;
	return (aSums[0] / NumPixels) | ((aSums[1] / NumPixels) << 8) | ((aSums[2] / NumPixels) << 16) | 0xFF000000;
}

void CRasterizer::DrawText(int Column, int Row, const CRasterText &Text)
{
	const int X = Column * m_Target.m_CellWidth + m_Target.m_CellWidth / 2;
	const int Y = Row * m_Target.m_CellHeight + m_Target.m_CellHeight / 2;
	if(X < m_ClipX0 || X >= m_ClipX1 || Y < m_ClipY0 || Y >= m_ClipY1)
		return;
	const uint32_t Alpha = Text.m_Color >> 24;
	if(Alpha < MIN_VISIBILITY)
		return;

	CRasterText &Target = m_Target.m_pTexts[(size_t)Row * m_Target.m_Columns + Column];
	Target = Text;
	Target.m_Alpha = Alpha;
	if(Alpha < 255)
		Target.m_Color = BlendPixel<EBlend::ALPHA>(AverageColor(Column, Row), Premultiply(Text.m_Color)) | 0xFF000000;
	m_Target.m_HasTexts = true;
}
