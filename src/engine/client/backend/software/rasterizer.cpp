#include "rasterizer.h"

#include <base/dbg.h>
#include <base/math.h>

#include <engine/gfx/image_manipulation.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

static constexpr int SUBPIXELS = 256;
static constexpr int FIXED_BITS = 16;
static constexpr int FIXED_ONE = 1 << FIXED_BITS;
static constexpr float MAX_POSITION = 4e6f;

static constexpr uint32_t OPAQUE_ALPHA = CRasterTexture::TRANSPARENT_ALPHA;
static constexpr uint32_t WHITE = 0xFFFFFFFF;

static constexpr uint32_t MAX_FACTOR = 64;

static constexpr uint32_t PackColor(uint32_t Red, uint32_t Green, uint32_t Blue)
{
	return (Red << 11) | (Green << 5) | Blue;
}

static constexpr uint32_t Multiply(uint32_t Value, uint32_t Numerator, uint32_t Denominator)
{
	return (Value * Numerator + Denominator / 2) / Denominator;
}

static constexpr uint32_t MaxTexelChannel(uint32_t Alpha, uint32_t MaxValue)
{
	return MaxValue - Multiply(MaxValue, OPAQUE_ALPHA - Alpha, OPAQUE_ALPHA);
}

static constexpr uint32_t PackTexel(uint32_t Red, uint32_t Green, uint32_t Blue, uint32_t Alpha)
{
	const uint32_t MaxRedBlue = MaxTexelChannel(Alpha, 31);
	const uint32_t MaxGreen = MaxTexelChannel(Alpha, 63);
	return ((OPAQUE_ALPHA - Alpha) << 16) | PackColor(std::min(Red, MaxRedBlue), std::min(Green, MaxGreen), std::min(Blue, MaxRedBlue));
}

static constexpr uint32_t QuantizeAlpha(uint32_t Alpha)
{
	return Multiply(OPAQUE_ALPHA, Alpha, 255);
}

static constexpr uint32_t ColorChannel(uint32_t Color, int Channel)
{
	return (Color >> (Channel * 8)) & 255;
}

static constexpr uint32_t MakeTexel(uint32_t Color, uint32_t Alpha)
{
	constexpr uint32_t MAX = 255 * OPAQUE_ALPHA;
	return PackTexel(
		Multiply(31, ColorChannel(Color, 0) * Alpha, MAX),
		Multiply(63, ColorChannel(Color, 1) * Alpha, MAX),
		Multiply(31, ColorChannel(Color, 2) * Alpha, MAX),
		Alpha);
}

class CFactorTables
{
public:
	uint16_t m_aaRed[MAX_FACTOR + 1][32];
	uint16_t m_aaGreen[MAX_FACTOR + 1][64];
	uint16_t m_aaBlue[MAX_FACTOR + 1][32];
	uint8_t m_aaInvAlpha[MAX_FACTOR + 1][OPAQUE_ALPHA + 1];

	constexpr CFactorTables() :
		m_aaRed{}, m_aaGreen{}, m_aaBlue{}, m_aaInvAlpha{}
	{
		for(uint32_t Factor = 0; Factor <= MAX_FACTOR; Factor++)
		{
			for(uint32_t Value = 0; Value < 32; Value++)
			{
				m_aaRed[Factor][Value] = PackColor(Multiply(Value, Factor, MAX_FACTOR), 0, 0);
				m_aaBlue[Factor][Value] = PackColor(0, 0, Multiply(Value, Factor, MAX_FACTOR));
			}
			for(uint32_t Value = 0; Value < 64; Value++)
				m_aaGreen[Factor][Value] = PackColor(0, Multiply(Value, Factor, MAX_FACTOR), 0);
			for(uint32_t Alpha = 0; Alpha <= OPAQUE_ALPHA; Alpha++)
			{
				uint32_t Result = Multiply(Alpha, Factor, MAX_FACTOR);
				while(MaxTexelChannel(Result, 31) < Multiply(MaxTexelChannel(Alpha, 31), Factor, MAX_FACTOR) ||
					MaxTexelChannel(Result, 63) < Multiply(MaxTexelChannel(Alpha, 63), Factor, MAX_FACTOR))
					++Result;
				m_aaInvAlpha[Factor][OPAQUE_ALPHA - Alpha] = OPAQUE_ALPHA - Result;
			}
		}
	}
};

static constexpr CFactorTables FACTOR_TABLES;

static constexpr uint32_t COLOR_MASK = 0x07E0F81F;
static constexpr uint32_t COLOR_ROUNDING = (1 << 25) | (1 << 15) | (1 << 4);

static inline uint32_t SpreadColor(uint32_t Pixel)
{
	return ((Pixel << 16) | Pixel) & COLOR_MASK;
}

static inline uint32_t CompactColor(uint32_t Color)
{
	Color &= COLOR_MASK;
	return Color | (Color >> 16);
}

static inline uint16_t BlendPixel(uint32_t Dst, uint32_t Texel, uint32_t InvAlpha)
{
	return Texel + CompactColor((SpreadColor(Dst) * InvAlpha + COLOR_ROUNDING) >> 5);
}

static inline uint16_t AddPixel(uint32_t Dst, uint32_t Texel)
{
	const uint32_t Red = std::min<uint32_t>((Dst >> 11) + ((Texel >> 11) & 31), 31);
	const uint32_t Green = std::min<uint32_t>(((Dst >> 5) & 63) + ((Texel >> 5) & 63), 63);
	const uint32_t Blue = std::min<uint32_t>((Dst & 31) + (Texel & 31), 31);
	return PackColor(Red, Green, Blue);
}

static inline int RoundToInt(float Value)
{
	return std::lrintf(Value);
}

static inline float LimitRange(float Value, float Limit)
{
	return std::max(-Limit, std::min(Limit, Value));
}

static inline int ToFixed(float Value)
{
	return RoundToInt(LimitRange(Value * FIXED_ONE, 2e9f));
}

static inline int ToSubpixels(float Position)
{
	return RoundToInt(LimitRange(Position, MAX_POSITION) * SUBPIXELS);
}

static inline int FirstPixel(int Subpixels)
{
	return (Subpixels + SUBPIXELS / 2 - 1) >> 8;
}

static inline uint32_t LoadTwoPixels(const uint16_t *pPixels)
{
	uint32_t TwoPixels;
	std::memcpy(&TwoPixels, pPixels, sizeof(TwoPixels));
	return TwoPixels;
}

static inline void StoreTwoPixels(uint16_t *pPixels, uint32_t TwoPixels)
{
	std::memcpy(pPixels, &TwoPixels, sizeof(TwoPixels));
}

static inline bool IsAlignedForTwoPixels(const uint16_t *pPixels)
{
	return (reinterpret_cast<uintptr_t>(pPixels) & 2) == 0;
}

static inline uint32_t BlendTwoPixels(uint32_t Dst, uint32_t TwoColors, uint32_t InvAlpha)
{
	static constexpr uint32_t OTHER_ROUNDING = (1 << 26) | (1 << 15) | (1 << 4);
	const uint32_t Color1 = ((Dst & COLOR_MASK) * InvAlpha + COLOR_ROUNDING) >> 5 & COLOR_MASK;
	const uint32_t Color2 = (((Dst & ~COLOR_MASK) >> 5) * InvAlpha + OTHER_ROUNDING) & ~COLOR_MASK;
	return (Color1 | Color2) + TwoColors;
}

static void FillRow(uint16_t *pDst, int Count, uint32_t Texel)
{
	const uint32_t InvAlpha = Texel >> 16;
	const uint32_t Color = Texel & 0xFFFF;
	const uint32_t TwoColors = (Color << 16) | Color;
	if(Count > 0 && !IsAlignedForTwoPixels(pDst))
	{
		*pDst = BlendPixel(*pDst, Color, InvAlpha);
		++pDst;
		--Count;
	}
	if(InvAlpha == 0)
	{
		for(; Count >= 2; Count -= 2, pDst += 2)
			StoreTwoPixels(pDst, TwoColors);
	}
	else
	{
		uint32_t LastTwoPixels = 0;
		uint32_t LastResult = TwoColors;
		for(; Count >= 2; Count -= 2, pDst += 2)
		{
			const uint32_t TwoPixels = LoadTwoPixels(pDst);
			if(TwoPixels != LastTwoPixels)
			{
				LastTwoPixels = TwoPixels;
				LastResult = BlendTwoPixels(TwoPixels, TwoColors, InvAlpha);
			}
			StoreTwoPixels(pDst, LastResult);
		}
	}
	if(Count > 0)
		*pDst = BlendPixel(*pDst, Color, InvAlpha);
}

static void DrawPixels(uint16_t *pDst, const uint16_t *pSrc, int Count, uint32_t InvAlpha)
{
	if(Count > 0 && !IsAlignedForTwoPixels(pDst))
	{
		*pDst = BlendPixel(*pDst, *pSrc, InvAlpha);
		++pDst;
		++pSrc;
		--Count;
	}
	if(InvAlpha == 0)
	{
		for(; Count >= 2; Count -= 2, pDst += 2, pSrc += 2)
			StoreTwoPixels(pDst, LoadTwoPixels(pSrc));
	}
	else
	{
		for(; Count >= 2; Count -= 2, pDst += 2, pSrc += 2)
			StoreTwoPixels(pDst, BlendTwoPixels(LoadTwoPixels(pDst), LoadTwoPixels(pSrc), InvAlpha));
	}
	if(Count > 0)
		*pDst = BlendPixel(*pDst, *pSrc, InvAlpha);
}

static void DrawMixedPixels(uint16_t *pDst, const uint16_t *pSrc, const uint8_t *pInvAlphas, int Begin, int End)
{
	for(int x = Begin; x < End; x++)
	{
		const uint32_t InvAlpha = pInvAlphas[x];
		if(InvAlpha != CRasterTexture::TRANSPARENT_ALPHA)
			pDst[x] = BlendPixel(pDst[x], pSrc[x], InvAlpha);
	}
}

CRasterTexture::CRasterTexture(uint8_t *pData, int Width, int Height, bool Layered, int MaxSize)
{
	const int LayerAxis = Layered ? LAYERS_PER_AXIS : 1;
	std::unique_ptr<uint8_t, decltype(&free)> pResizedData(nullptr, free);
	if(Width % LayerAxis != 0 || Height % LayerAxis != 0)
	{
		const int NewWidth = std::max(HighestBit(Width), LayerAxis);
		const int NewHeight = std::max(HighestBit(Height), LayerAxis);
		pResizedData.reset(ResizeImage(pData, Width, Height, NewWidth, NewHeight, 4));
		pData = pResizedData.get();
		Width = NewWidth;
		Height = NewHeight;
	}
	uint8_t *pDataEnd = pData + (size_t)Width * Height * 4;
	for(uint8_t *pPixel = pData; pPixel != pDataEnd; pPixel += 4)
	{
		if(pPixel[3] == 0)
			std::fill_n(pPixel, 3, 0);
		else if(pPixel[3] != 255)
		{
			for(int Channel = 0; Channel < 3; Channel++)
				pPixel[Channel] = Multiply(pPixel[Channel], pPixel[3], 255);
		}
	}

	const auto &&Shrink = [pData, LayerAxis, &Width, &Height]() {
		const int LayerWidth = Width / LayerAxis;
		const int LayerHeight = Height / LayerAxis;
		const int NewLayerWidth = std::max(LayerWidth / 2, 1);
		const int NewLayerHeight = std::max(LayerHeight / 2, 1);
		const int NewWidth = NewLayerWidth * LayerAxis;
		const int NewHeight = NewLayerHeight * LayerAxis;
		uint8_t *pDst = pData;
		if((LayerWidth > 1 && LayerWidth % 2 != 0) || (LayerHeight > 1 && LayerHeight % 2 != 0))
		{
			const auto &&Source = [](int Position, int LayerSize, int NewLayerSize) {
				return Position / NewLayerSize * LayerSize + Position % NewLayerSize * LayerSize / NewLayerSize;
			};
			for(int y = 0; y < NewHeight; y++)
			{
				const int Top = Source(y, LayerHeight, NewLayerHeight);
				const int Bottom = Source(y + 1, LayerHeight, NewLayerHeight);
				for(int x = 0; x < NewWidth; x++, pDst += 4)
				{
					const int Left = Source(x, LayerWidth, NewLayerWidth);
					const int Right = Source(x + 1, LayerWidth, NewLayerWidth);
					const uint32_t Count = (Right - Left) * (Bottom - Top);
					uint32_t aSums[4];
					std::fill(std::begin(aSums), std::end(aSums), Count / 2);
					for(int SourceY = Top; SourceY < Bottom; SourceY++)
					{
						const uint8_t *pSrc = &pData[((size_t)SourceY * Width + Left) * 4];
						for(int i = 0; i < (Right - Left) * 4; i++)
							aSums[i % 4] += *pSrc++;
					}
					for(int Channel = 0; Channel < 4; Channel++)
						pDst[Channel] = aSums[Channel] / Count;
				}
			}
		}
		else
		{
			const int StepX = LayerWidth / NewLayerWidth;
			const int StepY = LayerHeight / NewLayerHeight;
			const size_t NextX = (StepX - 1) * 4;
			const size_t NextY = (StepY - 1) * (size_t)Width * 4;
			for(int y = 0; y < NewHeight; y++)
			{
				const uint8_t *pSrc = &pData[(size_t)y * StepY * Width * 4];
				for(int x = 0; x < NewWidth; x++, pSrc += StepX * 4, pDst += 4)
				{
					uint32_t RedBlue = 0x00020002;
					uint32_t GreenAlpha = 0x00020002;
					for(const size_t Offset : {(size_t)0, NextX, NextY, NextX + NextY})
					{
						uint32_t Pixel;
						std::memcpy(&Pixel, &pSrc[Offset], sizeof(Pixel));
						RedBlue += Pixel & 0x00FF00FF;
						GreenAlpha += (Pixel >> 8) & 0x00FF00FF;
					}
					const uint32_t Average = ((RedBlue >> 2) & 0x00FF00FF) | ((GreenAlpha << 6) & 0xFF00FF00);
					std::memcpy(pDst, &Average, sizeof(Average));
				}
			}
		}
		Width = NewWidth;
		Height = NewHeight;
	};
	while(std::max(Width, Height) > MaxSize)
		Shrink();
	m_Width = Width / LayerAxis;
	m_Height = Height / LayerAxis;
	m_vLayers.resize((size_t)LayerAxis * LayerAxis);

	int NumSlots = 0;
	while(true)
	{
		CLevel &Level = m_vLevels.emplace_back();
		Level.m_Width = Width / LayerAxis;
		Level.m_Height = Height / LayerAxis;
		const auto &&PixelRow = [&](size_t Layer, int y) {
			return &pData[((Layer / LayerAxis * Level.m_Height + y) * Width + Layer % LayerAxis * Level.m_Width) * 4];
		};

		if(m_vLevels.size() == 1)
		{
			for(size_t Layer = 0; Layer < m_vLayers.size(); Layer++)
			{
				uint32_t MinAlpha = OPAQUE_ALPHA;
				uint32_t MaxAlpha = 0;
				for(int y = 0; y < m_Height; y++)
				{
					const uint8_t *pPixel = PixelRow(Layer, y);
					for(int x = 0; x < m_Width; x++, pPixel += 4)
					{
						const uint32_t Alpha = QuantizeAlpha(pPixel[3]);
						MinAlpha = std::min(MinAlpha, Alpha);
						MaxAlpha = std::max(MaxAlpha, Alpha);
					}
				}
				if(MaxAlpha == 0)
					m_vLayers[Layer] = {EOpacity::EMPTY, 0};
				else
					m_vLayers[Layer] = {MinAlpha == OPAQUE_ALPHA ? EOpacity::SOLID : EOpacity::MIXED, (uint8_t)NumSlots++};
			}
		}

		const size_t LayerSize = (size_t)Level.m_Width * Level.m_Height;
		Level.m_pTexels = std::make_unique<uint32_t[]>(NumSlots * LayerSize);
		for(size_t Layer = 0; Layer < m_vLayers.size(); Layer++)
		{
			if(m_vLayers[Layer].m_Opacity == EOpacity::EMPTY)
				continue;
			uint32_t *pTexel = &Level.m_pTexels[m_vLayers[Layer].m_Slot * LayerSize];
			for(int y = 0; y < Level.m_Height; y++)
			{
				const uint8_t *pPixel = PixelRow(Layer, y);
				for(int x = 0; x < Level.m_Width; x++, pPixel += 4)
				{
					const uint32_t Alpha = QuantizeAlpha(pPixel[3]);
					*pTexel++ = PackTexel(Multiply(31, pPixel[0], 255), Multiply(63, pPixel[1], 255), Multiply(31, pPixel[2], 255), Alpha);
				}
			}
		}

		if(LayerSize == 1)
			break;
		Shrink();
	}
}

CRasterTexture::CRasterTexture(const uint8_t *pData, int Width, int Height) :
	m_Width(Width), m_Height(Height)
{
	m_vLayers.push_back({EOpacity::MIXED, 0});
	m_pText = std::make_unique<uint8_t[]>((size_t)Width * Height);
	UpdateText(pData, 0, 0, Width, Height);
}

void CRasterTexture::UpdateText(const uint8_t *pData, int X, int Y, int Width, int Height)
{
	dbg_assert(X >= 0 && Y >= 0 && X + Width <= m_Width && Y + Height <= m_Height, "Invalid part of text texture");
	for(int y = Y; y < Y + Height; y++)
	{
		uint8_t *pTexel = &m_pText[(size_t)y * m_Width + X];
		for(int x = 0; x < Width; x++)
			*pTexel++ = QuantizeAlpha(*pData++);
	}
}

size_t CRasterTexture::MemoryUsage() const
{
	if(IsText())
		return (size_t)m_Width * m_Height;
	const size_t NumLayers = std::count_if(m_vLayers.begin(), m_vLayers.end(), [](const CLayer &Layer) { return Layer.m_Opacity != EOpacity::EMPTY; });
	size_t NumTexels = 0;
	for(const CLevel &Level : m_vLevels)
		NumTexels += NumLayers * Level.m_Width * Level.m_Height;
	return NumTexels * sizeof(uint32_t);
}

namespace
{

	enum class ESource
	{
		NONE,
		COLOR_TEXTURE,
		TEXT_TEXTURE,
	};

	enum class EFactor
	{
		NONE,
		UNIFORM,
		GRADIENT,
	};

	class CSpan
	{
	public:
		int m_U = 0;
		int m_V = 0;
		int m_StepU = 0;
		int m_StepV = 0;

		const void *m_pTexels = nullptr;
		int m_TextureWidth = 0;
		int m_TextureHeight = 0;
		const uint32_t *m_pTextTexels = nullptr;

		int m_aColor[4] = {};
		int m_aStepColor[4] = {};

		const uint16_t *m_pRed = nullptr;
		const uint16_t *m_pGreen = nullptr;
		const uint16_t *m_pBlue = nullptr;
		const uint8_t *m_pInvAlpha = nullptr;

		void SetFactors(uint32_t Red, uint32_t Green, uint32_t Blue, uint32_t Alpha)
		{
			const auto &&To256 = [](uint32_t Value) { return Value + (Value >> 7); };
			const uint32_t Scale = To256(Alpha);
			m_pRed = FACTOR_TABLES.m_aaRed[(To256(Red) * Scale + 512) >> 10];
			m_pGreen = FACTOR_TABLES.m_aaGreen[(To256(Green) * Scale + 512) >> 10];
			m_pBlue = FACTOR_TABLES.m_aaBlue[(To256(Blue) * Scale + 512) >> 10];
			m_pInvAlpha = FACTOR_TABLES.m_aaInvAlpha[(Scale + 2) >> 2];
		}

		void SetFactors(uint32_t Color)
		{
			SetFactors(ColorChannel(Color, 0), ColorChannel(Color, 1), ColorChannel(Color, 2), ColorChannel(Color, 3));
		}

		uint32_t ApplyColorFactors(uint32_t Texel) const
		{
			return m_pRed[(Texel >> 11) & 31] | m_pGreen[(Texel >> 5) & 63] | m_pBlue[Texel & 31];
		}
	};

}

template<ESource Source, EFactor Factor, CRasterizer::EBlend Blend, bool VerticalSteps>
static void DrawSpan(uint16_t *pDst, int Count, const CSpan &SpanConst)
{
	std::conditional_t<Factor == EFactor::GRADIENT, CSpan, const CSpan &> Span = SpanConst;
	uint32_t U = Span.m_U;
	uint32_t V = Span.m_V;
	const uint32_t StepU = Span.m_StepU;
	const uint32_t StepV = Span.m_StepV;
	for(; Count > 0; --Count, ++pDst)
	{
		uint32_t Texel;
		if constexpr(Source == ESource::NONE)
		{
			Texel = 0xFFFF;
		}
		else
		{
			uint32_t Index = U >> FIXED_BITS;
			U += StepU;
			if constexpr(VerticalSteps)
			{
				Index += (V >> FIXED_BITS) * Span.m_TextureWidth;
				V += StepV;
			}
			if constexpr(Source == ESource::COLOR_TEXTURE)
				Texel = static_cast<const uint32_t *>(Span.m_pTexels)[Index];
			else
				Texel = Span.m_pTextTexels[static_cast<const uint8_t *>(Span.m_pTexels)[Index]];
		}

		if constexpr(Factor == EFactor::GRADIENT)
		{
			Span.SetFactors(Span.m_aColor[0] >> FIXED_BITS, Span.m_aColor[1] >> FIXED_BITS, Span.m_aColor[2] >> FIXED_BITS, Span.m_aColor[3] >> FIXED_BITS);
			for(int Channel = 0; Channel < 4; Channel++)
				Span.m_aColor[Channel] += Span.m_aStepColor[Channel];
		}

		uint32_t InvAlpha = Texel >> 16;
		if constexpr(Blend != CRasterizer::EBlend::NONE)
		{
			if(InvAlpha == CRasterTexture::TRANSPARENT_ALPHA)
				continue;
		}
		if constexpr(Factor != EFactor::NONE)
		{
			InvAlpha = Span.m_pInvAlpha[InvAlpha];
			Texel = Span.ApplyColorFactors(Texel);
		}
		if constexpr(Blend == CRasterizer::EBlend::NONE)
			*pDst = Texel;
		else if constexpr(Blend == CRasterizer::EBlend::ADDITIVE)
			*pDst = AddPixel(*pDst, Texel);
		else
			*pDst = InvAlpha == 0 ? Texel : BlendPixel(*pDst, Texel, InvAlpha);
	}
}

using FDrawSpan = void (*)(uint16_t *pDst, int Count, const CSpan &Span);

template<ESource Source, EFactor Factor>
static FDrawSpan SelectDrawSpan(CRasterizer::EBlend Blend, bool VerticalSteps)
{
	switch(Blend)
	{
	case CRasterizer::EBlend::NONE:
		return VerticalSteps ? DrawSpan<Source, Factor, CRasterizer::EBlend::NONE, true> : DrawSpan<Source, Factor, CRasterizer::EBlend::NONE, false>;
	case CRasterizer::EBlend::ALPHA:
		return VerticalSteps ? DrawSpan<Source, Factor, CRasterizer::EBlend::ALPHA, true> : DrawSpan<Source, Factor, CRasterizer::EBlend::ALPHA, false>;
	case CRasterizer::EBlend::ADDITIVE:
		return VerticalSteps ? DrawSpan<Source, Factor, CRasterizer::EBlend::ADDITIVE, true> : DrawSpan<Source, Factor, CRasterizer::EBlend::ADDITIVE, false>;
	}
	dbg_assert_failed("Invalid blend mode");
}

static bool FitTexture(int &Position, int &Step, int Count, int Size)
{
	static constexpr int TOLERANCE = FIXED_ONE / 16;
	const int64_t Limit = (int64_t)Size << FIXED_BITS;
	int64_t Last = Position + (int64_t)Step * (Count - 1);
	if(Position >= 0 && Position < Limit && Last >= 0 && Last < Limit)
		return true;
	if(std::min<int64_t>(Position, Last) < -TOLERANCE || std::max<int64_t>(Position, Last) >= Limit + TOLERANCE)
		return false;
	if(std::abs(Last - Position) >= Limit)
	{
		Step += Step > 0 ? -1 : 1;
		Last = Position + (int64_t)Step * (Count - 1);
		if(std::abs(Last - Position) >= Limit)
			return false;
	}
	if(std::max<int64_t>(Position, Last) >= Limit)
		Position -= std::max<int64_t>(Position, Last) - (Limit - 1);
	else if(std::min<int64_t>(Position, Last) < 0)
		Position -= std::min<int64_t>(Position, Last);
	return true;
}

static int RepeatTexture(int Position, int Size)
{
	const int Limit = Size << FIXED_BITS;
	if(Position >= 0 && Position < Limit)
		return Position;
	const int Remainder = Position % Limit;
	return Remainder < 0 ? Remainder + Limit : Remainder;
}

static int ToTexturePosition(float Position, int Size, bool Clamp)
{
	if(!Clamp && std::abs(Position) > 2.0f * Size)
		Position -= std::floor(Position / Size) * Size;
	return ToFixed(Position);
}

static int NumPixelsInTexture(int Position, int Step, int Size)
{
	if(Step > 0)
		return ((Size << FIXED_BITS) - 1 - Position) / Step + 1;
	if(Step < 0)
		return Position / -Step + 1;
	return std::numeric_limits<int>::max();
}

static void DrawSplitSpan(uint16_t *pDst, int Count, CSpan Span, FDrawSpan pfnDrawSpan, bool Clamp)
{
	const int LimitU = Span.m_TextureWidth << FIXED_BITS;
	const int LimitV = Span.m_TextureHeight << FIXED_BITS;
	while(Count > 0)
	{
		int U = Span.m_U;
		int V = Span.m_V;
		int Length = 1;
		if(Clamp)
		{
			Span.m_U = std::clamp(U, 0, LimitU - 1);
			Span.m_V = std::clamp(V, 0, LimitV - 1);
		}
		else
		{
			U = Span.m_U = RepeatTexture(U, Span.m_TextureWidth);
			V = Span.m_V = RepeatTexture(V, Span.m_TextureHeight);
		}
		if(Span.m_U == U && Span.m_V == V)
			Length = std::min({Count, NumPixelsInTexture(U, Span.m_StepU, Span.m_TextureWidth), NumPixelsInTexture(V, Span.m_StepV, Span.m_TextureHeight)});
		pfnDrawSpan(pDst, Length, Span);
		pDst += Length;
		Count -= Length;
		Span.m_U = U + (unsigned)Length * Span.m_StepU;
		Span.m_V = V + (unsigned)Length * Span.m_StepV;
		for(int Channel = 0; Channel < 4; Channel++)
			Span.m_aColor[Channel] += Length * Span.m_aStepColor[Channel];
	}
}

static constexpr uint8_t BAYER_MATRIX[4][4] = {
	{0, 8, 2, 10},
	{12, 4, 14, 6},
	{3, 11, 1, 9},
	{15, 7, 13, 5}};

static void FillGradientRow(uint16_t *pDst, int X, int Y, int Count, const CSpan &Span)
{
	const uint8_t *pThresholds = BAYER_MATRIX[Y & 3];
	int Red = Span.m_aColor[0];
	int Green = Span.m_aColor[1];
	int Blue = Span.m_aColor[2];
	const auto &&Pixel = [&]() -> uint16_t {
		const int Threshold = pThresholds[X & 3] * (FIXED_ONE / 16);
		++X;
		return PackColor((Red + Threshold) >> FIXED_BITS, (Green + Threshold) >> FIXED_BITS, (Blue + Threshold) >> FIXED_BITS);
	};
	if(Span.m_aStepColor[0] == 0 && Span.m_aStepColor[1] == 0 && Span.m_aStepColor[2] == 0)
	{
		if(Count > 0 && !IsAlignedForTwoPixels(pDst))
		{
			*pDst++ = Pixel();
			--Count;
		}
		const uint16_t aPattern[4] = {Pixel(), Pixel(), Pixel(), Pixel()};
		const uint32_t aTwoPixels[2] = {LoadTwoPixels(&aPattern[0]), LoadTwoPixels(&aPattern[2])};
		for(; Count >= 4; Count -= 4, pDst += 4)
		{
			StoreTwoPixels(&pDst[0], aTwoPixels[0]);
			StoreTwoPixels(&pDst[2], aTwoPixels[1]);
		}
		std::copy_n(aPattern, std::max(Count, 0), pDst);
		return;
	}
	for(; Count > 0; --Count)
	{
		*pDst++ = Pixel();
		Red += Span.m_aStepColor[0];
		Green += Span.m_aStepColor[1];
		Blue += Span.m_aStepColor[2];
	}
}

static void BlendGradientRow(uint16_t *pDst, int X, int Y, int Count, const CSpan &Span)
{
	const uint8_t *pThresholds = BAYER_MATRIX[Y & 3];
	int Red = Span.m_aColor[0] + FIXED_ONE / 2;
	int Green = Span.m_aColor[1] + FIXED_ONE / 2;
	int Blue = Span.m_aColor[2] + FIXED_ONE / 2;
	int Alpha = Span.m_aColor[3] + FIXED_ONE / 2;
	for(; Count > 0; --Count, ++X, ++pDst)
	{
		const uint32_t Src = PackColor(Red >> FIXED_BITS, Green >> FIXED_BITS, Blue >> FIXED_BITS);
		const uint32_t SrcAlpha = Alpha >> FIXED_BITS;
		const uint32_t Threshold = (pThresholds[X & 3] * 2 + 1) * ((1 << 21) | (1 << 11) | 1);
		*pDst = CompactColor((SpreadColor(Src) * SrcAlpha + SpreadColor(*pDst) * (OPAQUE_ALPHA - SrcAlpha) + Threshold) >> 5);
		Red += Span.m_aStepColor[0];
		Green += Span.m_aStepColor[1];
		Blue += Span.m_aStepColor[2];
		Alpha += Span.m_aStepColor[3];
	}
}

class CPlane
{
public:
	float m_Value = 0.0f;
	float m_StepX = 0.0f;
	float m_StepY = 0.0f;

	float At(int X, int Y) const
	{
		return m_Value + X * m_StepX + Y * m_StepY;
	}
};

class CRasterShade
{
public:
	enum class EMode
	{
		UNIFORM,
		OPAQUE_GRADIENT,
		TRANSLUCENT_GRADIENT,
		SPAN,
	};
	EMode m_Mode;
	bool m_Opaque;
	uint32_t m_Texel;
	CSpan m_Span;
	bool m_UniformColor;
	bool m_Textured;
	bool m_Clamp;
	CPlane m_U;
	CPlane m_V;
	CPlane m_aColor[4];
	int m_aMaxColor[4];
	FDrawSpan m_pfnDrawRow;
	FDrawSpan m_pfnDrawSpan;

	template<EFactor Factor>
	void SelectDrawSpan(ESource Source, CRasterizer::EBlend Blend)
	{
		for(const bool VerticalSteps : {false, true})
		{
			FDrawSpan pfnDrawSpan;
			if(Source == ESource::NONE)
				pfnDrawSpan = ::SelectDrawSpan<ESource::NONE, Factor>(Blend, VerticalSteps);
			else if(Source == ESource::COLOR_TEXTURE)
				pfnDrawSpan = ::SelectDrawSpan<ESource::COLOR_TEXTURE, Factor>(Blend, VerticalSteps);
			else
				pfnDrawSpan = ::SelectDrawSpan<ESource::TEXT_TEXTURE, Factor>(Blend, VerticalSteps);
			(VerticalSteps ? m_pfnDrawSpan : m_pfnDrawRow) = pfnDrawSpan;
		}
	}

	const void *TextureRow(int Row) const
	{
		const size_t Offset = (size_t)Row * m_Span.m_TextureWidth;
		if(m_Span.m_pTextTexels != nullptr)
			return static_cast<const uint8_t *>(m_Span.m_pTexels) + Offset;
		return static_cast<const uint32_t *>(m_Span.m_pTexels) + Offset;
	}

	void Draw(uint16_t *pDst, int X, int Y, int Count) const
	{
		if(m_Mode == EMode::UNIFORM)
		{
			FillRow(pDst, Count, m_Texel);
			return;
		}

		CSpan Span = m_Span;
		if(!m_UniformColor)
		{
			for(int Channel = 0; Channel < 4; Channel++)
			{
				const int MaxColor = m_aMaxColor[Channel];
				const int Color = std::clamp(ToFixed(m_aColor[Channel].At(X, Y)), 0, MaxColor);
				const int64_t LastColor = Color + (int64_t)Span.m_aStepColor[Channel] * (Count - 1);
				if(LastColor < 0 || LastColor > MaxColor)
					Span.m_aStepColor[Channel] = ((LastColor < 0 ? 0 : MaxColor) - Color) / (Count - 1);
				Span.m_aColor[Channel] = Color;
			}
			if(m_Mode == EMode::OPAQUE_GRADIENT)
			{
				FillGradientRow(pDst, X, Y, Count, Span);
				return;
			}
			if(m_Mode == EMode::TRANSLUCENT_GRADIENT)
			{
				BlendGradientRow(pDst, X, Y, Count, Span);
				return;
			}
		}
		if(!m_Textured)
		{
			m_pfnDrawRow(pDst, Count, Span);
			return;
		}

		Span.m_U = ToTexturePosition(m_U.At(X, Y), Span.m_TextureWidth, m_Clamp);
		Span.m_V = ToTexturePosition(m_V.At(X, Y), Span.m_TextureHeight, m_Clamp);
		const bool FitsU = FitTexture(Span.m_U, Span.m_StepU, Count, Span.m_TextureWidth);
		const bool FitsV = FitTexture(Span.m_V, Span.m_StepV, Count, Span.m_TextureHeight);
		if(FitsU && FitsV)
			m_pfnDrawSpan(pDst, Count, Span);
		else
			DrawSplitSpan(pDst, Count, Span, m_pfnDrawSpan, m_Clamp);
	}
};

CTileCache::CTileCache(size_t Size) :
	m_pData(new uint32_t[Size / sizeof(uint32_t)]),
	m_NumUnits(Size / UNIT_SIZE)
{
	dbg_assert(m_NumUnits <= std::numeric_limits<uint16_t>::max(), "Tile cache is too large");
	Clear();
}

void CTileCache::Clear()
{
	m_NumUsedUnits = 1;
	m_NumTileSets = 0;
}

CTileCache::CTileSet *CTileCache::TileSet(const CRasterTexture *pTexture, uint32_t Color, int MinWidth, int MinHeight)
{
	for(size_t i = 0; i < m_NumTileSets; i++)
	{
		CTileSet &TileSet = m_aTileSets[i];
		if(TileSet.m_pTexture == pTexture && TileSet.m_Color == Color && TileSet.m_MinWidth == MinWidth && TileSet.m_MinHeight == MinHeight)
			return &TileSet;
	}
	if(m_NumTileSets == MAX_TILE_SETS)
		Clear();
	CTileSet &TileSet = m_aTileSets[m_NumTileSets++];
	TileSet = {pTexture, Color, MinWidth, MinHeight, {}};
	return &TileSet;
}

const CTileCache::CSprite *CTileCache::AddSprite(CTileSet *&pTileSet, int Width, int Height, int Orientation, int Index)
{
	static constexpr size_t TABLE_UNITS = 256 * sizeof(uint16_t) / UNIT_SIZE;
	const int Stride = (Width + 1) / 2 * 2;
	const size_t NumPixels = Stride * Height;
	const size_t UniformSize = sizeof(CSprite) + NumPixels * sizeof(uint16_t);
	const size_t MixedSize = UniformSize + Height * sizeof(CSprite::CRow) + NumPixels;
	if(m_NumUsedUnits + TABLE_UNITS + NumUnits(MixedSize) > m_NumUnits)
	{
		const CTileSet OldTileSet = *pTileSet;
		Clear();
		pTileSet = TileSet(OldTileSet.m_pTexture, OldTileSet.m_Color, OldTileSet.m_MinWidth, OldTileSet.m_MinHeight);
	}

	uint16_t &Table = pTileSet->m_aaaTables[Height - pTileSet->m_MinHeight][Width - pTileSet->m_MinWidth][Orientation];
	if(Table == 0)
	{
		Table = m_NumUsedUnits;
		std::memset(Unit(Table), 0, TABLE_UNITS * UNIT_SIZE);
		m_NumUsedUnits += TABLE_UNITS;
	}
	reinterpret_cast<uint16_t *>(Unit(Table))[Index] = m_NumUsedUnits;
	CSprite *pSprite = reinterpret_cast<CSprite *>(Unit(m_NumUsedUnits));
	pSprite->m_Type = CSprite::EType::EMPTY;
	pSprite->m_InvAlpha = CRasterTexture::TRANSPARENT_ALPHA;
	pSprite->m_Stride = Stride;

	const CRasterTexture &Texture = *pTileSet->m_pTexture;
	if(Texture.Opacity(Index) == CRasterTexture::EOpacity::EMPTY)
	{
		m_NumUsedUnits += NumUnits(sizeof(CSprite));
		return pSprite;
	}

	int Level = 0;
	while(Level + 1 < Texture.NumLevels() && Texture.Level(Level).m_Width > 2 * std::min(Width, Height))
		++Level;
	const uint32_t *pTexels = Texture.Texels(Level, Index);
	const int TextureWidth = Texture.Level(Level).m_Width;
	const int TextureHeight = Texture.Level(Level).m_Height;

	class CSample
	{
	public:
		int m_aTexels[2];
		uint32_t m_Weight;
	};
	CSample aSamplesX[MAX_TILE_SIZE];
	CSample aSamplesY[MAX_TILE_SIZE];
	const auto &&InitSamples = [](CSample *pSamples, int Count, int Size, int Step, bool Flip) {
		for(int i = 0; i < Count; i++)
		{
			const int Center = (2 * (Flip ? Count - 1 - i : i) + 1) * Size * (int)(OPAQUE_ALPHA / 2) / Count - (int)(OPAQUE_ALPHA / 2);
			const int Position = std::clamp(Center, 0, (Size - 1) * (int)OPAQUE_ALPHA);
			const int Texel = Position / OPAQUE_ALPHA;
			pSamples[i] = {{Texel * Step, std::min(Texel + 1, Size - 1) * Step}, Position % OPAQUE_ALPHA};
		}
	};
	const bool FlipU = (Orientation & 1) != 0;
	const bool FlipV = (Orientation & 2) != 0;
	if((Orientation & 4) != 0)
	{
		InitSamples(aSamplesX, Width, TextureHeight, TextureWidth, FlipV);
		InitSamples(aSamplesY, Height, TextureWidth, 1, FlipU);
	}
	else
	{
		InitSamples(aSamplesX, Width, TextureWidth, 1, FlipU);
		InitSamples(aSamplesY, Height, TextureHeight, TextureWidth, FlipV);
	}

	uint8_t aAlpha[OPAQUE_ALPHA + 1];
	uint8_t aaChannels[3][64];
	const uint32_t TileAlpha = ColorChannel(pTileSet->m_Color, 3);
	for(uint32_t Alpha = 0; Alpha <= OPAQUE_ALPHA; Alpha++)
		aAlpha[Alpha] = Multiply(Alpha, TileAlpha, 255);
	for(int Channel = 0; Channel < 3; Channel++)
	{
		for(uint32_t Value = 0; Value < 64; Value++)
			aaChannels[Channel][Value] = Multiply(Value, ColorChannel(pTileSet->m_Color, Channel) * TileAlpha, 255 * 255);
	}

	uint16_t *pPixels = const_cast<uint16_t *>(pSprite->Pixels());
	uint8_t *pInvAlphas = const_cast<uint8_t *>(pSprite->InvAlphas(Height));
	uint32_t MaxInvAlpha = 0;
	for(int y = 0; y < Height; y++)
	{
		for(int x = 0; x < Width; x++)
		{
			const CSample &SampleX = aSamplesX[x];
			const CSample &SampleY = aSamplesY[y];
			const uint32_t WeightXY = Multiply(SampleX.m_Weight, SampleY.m_Weight, OPAQUE_ALPHA);
			const uint32_t aWeights[4] = {
				OPAQUE_ALPHA - SampleX.m_Weight - SampleY.m_Weight + WeightXY,
				SampleX.m_Weight - WeightXY,
				SampleY.m_Weight - WeightXY,
				WeightXY};
			uint32_t Color = COLOR_ROUNDING;
			uint32_t WeightedInvAlpha = OPAQUE_ALPHA / 2;
			for(int i = 0; i < 4; i++)
			{
				const uint32_t Texel = pTexels[SampleX.m_aTexels[i & 1] + SampleY.m_aTexels[i >> 1]];
				Color += SpreadColor(Texel & 0xFFFF) * aWeights[i];
				WeightedInvAlpha += (Texel >> 16) * aWeights[i];
			}
			Color = CompactColor(Color >> 5);
			const uint32_t Texel = PackTexel(
				aaChannels[0][(Color >> 11) & 31],
				aaChannels[1][(Color >> 5) & 63],
				aaChannels[2][Color & 31],
				aAlpha[OPAQUE_ALPHA - WeightedInvAlpha / OPAQUE_ALPHA]);
			const uint32_t InvAlpha = Texel >> 16;
			pPixels[x] = Texel;
			pInvAlphas[x] = InvAlpha;
			pSprite->m_InvAlpha = std::min<uint32_t>(pSprite->m_InvAlpha, InvAlpha);
			MaxInvAlpha = std::max(MaxInvAlpha, InvAlpha);
		}
		pPixels += Stride;
		pInvAlphas += Stride;
	}

	if(pSprite->m_InvAlpha == MaxInvAlpha)
	{
		pSprite->m_Type = MaxInvAlpha == CRasterTexture::TRANSPARENT_ALPHA ? CSprite::EType::EMPTY : CSprite::EType::UNIFORM;
		m_NumUsedUnits += NumUnits(pSprite->m_Type == CSprite::EType::EMPTY ? sizeof(CSprite) : UniformSize);
		return pSprite;
	}

	pSprite->m_Type = CSprite::EType::MIXED;
	m_NumUsedUnits += NumUnits(MixedSize);
	CSprite::CRow *pRow = const_cast<CSprite::CRow *>(pSprite->Rows(Height));
	const uint8_t *pRowInvAlphas = pSprite->InvAlphas(Height);
	for(int y = 0; y < Height; y++, pRow++, pRowInvAlphas += Stride)
	{
		*pRow = {(uint8_t)Width, 0, 0, 0};
		int UniformBegin = 0;
		for(int x = 0; x < Width; x++)
		{
			if(pRowInvAlphas[x] != CRasterTexture::TRANSPARENT_ALPHA)
			{
				pRow->m_Begin = std::min<int>(pRow->m_Begin, x);
				pRow->m_End = x + 1;
			}
			if(pRowInvAlphas[x] != pSprite->m_InvAlpha)
			{
				UniformBegin = x + 1;
			}
			else if(x + 1 - UniformBegin > pRow->m_UniformEnd - pRow->m_UniformBegin)
			{
				pRow->m_UniformBegin = UniformBegin;
				pRow->m_UniformEnd = x + 1;
			}
		}
	}
	return pSprite;
}

CTextTexels::CTextTexels()
{
	std::fill(std::begin(m_aTexels), std::end(m_aTexels), CRasterTexture::TRANSPARENT_ALPHA << 16);
}

void CTextTexels::SetColor(uint32_t Color)
{
	if(QuantizeAlpha(ColorChannel(Color, 3)) == 0)
		Color = 0;
	if(m_Color == Color)
		return;
	m_Color = Color;
	CSpan Span;
	Span.SetFactors(Color);
	for(uint32_t Alpha = 0; Alpha <= OPAQUE_ALPHA; Alpha++)
		m_aTexels[Alpha] = (Span.m_pInvAlpha[OPAQUE_ALPHA - Alpha] << 16) | Span.ApplyColorFactors(MakeTexel(WHITE, Alpha));
}

CRasterizer::CRasterizer() :
	m_TileCache(TILE_CACHE_SIZE)
{
}

void CRasterizer::SetTarget(uint16_t *pPixels, int Stride, int Width, int Height)
{
	m_pPixels = pPixels;
	m_Stride = Stride;
	m_Width = Width;
	m_Height = Height;
	m_vUnclearedRows.assign(Height, false);
	m_NumUnclearedRows = 0;
	ResetClip();
}

void CRasterizer::SetClip(int X, int Y, int Width, int Height)
{
	m_ClipX0 = std::clamp(X, 0, m_Width);
	m_ClipY0 = std::clamp(Y, 0, m_Height);
	m_ClipX1 = std::clamp(X + Width, m_ClipX0, m_Width);
	m_ClipY1 = std::clamp(Y + Height, m_ClipY0, m_Height);
}

void CRasterizer::ResetClip()
{
	SetClip(0, 0, m_Width, m_Height);
}

void CRasterizer::SetTexture(const CRasterTexture *pTexture, bool Clamp)
{
	m_pTexture = pTexture;
	m_Clamp = Clamp;
}

void CRasterizer::Clear(ColorRGBA Color)
{
	const auto &&Channel = [](float Value) { return (uint32_t)RoundToInt(std::clamp(Value, 0.0f, 1.0f) * 255.0f); };
	m_ClearTexel = MakeTexel(Channel(Color.r) | (Channel(Color.g) << 8) | (Channel(Color.b) << 16), OPAQUE_ALPHA);
	m_vUnclearedRows.assign(m_Height, true);
	m_NumUnclearedRows = m_Height;
}

void CRasterizer::Finish()
{
	if(m_NumUnclearedRows == 0)
		return;
	for(int Y = 0; Y < m_Height; Y++)
	{
		if(m_vUnclearedRows[Y])
			FillRow(Row(Y), m_Width, m_ClearTexel);
	}
	m_vUnclearedRows.assign(m_Height, false);
	m_NumUnclearedRows = 0;
}

uint16_t *CRasterizer::BeginSpan(int X0, int X1, int Y, bool Opaque)
{
	uint16_t *pRow = Row(Y);
	if(m_NumUnclearedRows > 0 && m_vUnclearedRows[Y])
	{
		if(!Opaque || X0 > 0 || X1 < m_Width)
			FillRow(pRow, m_Width, m_ClearTexel);
		m_vUnclearedRows[Y] = false;
		m_NumUnclearedRows--;
	}
	return &pRow[X0];
}

bool CRasterizer::Prepare(CRasterShade &Shade, const CVertex &Vertex0, const CVertex &Vertex1, const CVertex &Vertex2, bool UniformColor, int Layer)
{
	EBlend Blend = m_Blend;
	ESource Source = ESource::NONE;
	const uint32_t Color = Vertex0.m_Color;
	const uint32_t ColorAlpha = ColorChannel(Color, 3);
	bool Opaque = Blend == EBlend::NONE || ColorChannel(Vertex0.m_Color & Vertex1.m_Color & Vertex2.m_Color, 3) == 255;
	if(Blend != EBlend::NONE && UniformColor && QuantizeAlpha(ColorAlpha) == 0)
		return false;

	Shade.m_UniformColor = UniformColor;
	Shade.m_Textured = m_pTexture != nullptr;
	Shade.m_Clamp = m_Clamp;
	if(m_pTexture == nullptr && UniformColor && Blend != EBlend::ADDITIVE)
	{
		Shade.m_Mode = CRasterShade::EMode::UNIFORM;
		Shade.m_Opaque = Opaque;
		Shade.m_Texel = MakeTexel(Color, Opaque ? OPAQUE_ALPHA : QuantizeAlpha(ColorAlpha));
		return true;
	}

	const vec2 Edge1 = Vertex1.m_Pos - Vertex0.m_Pos;
	const vec2 Edge2 = Vertex2.m_Pos - Vertex0.m_Pos;
	const float Area = Edge1.x * Edge2.y - Edge1.y * Edge2.x;
	if(Area == 0.0f)
		return false;
	const float InvArea = 1.0f / Area;
	const auto &&Plane = [&](float Value0, float Value1, float Value2) {
		CPlane Result;
		Result.m_StepX = ((Value1 - Value0) * Edge2.y - (Value2 - Value0) * Edge1.y) * InvArea;
		Result.m_StepY = ((Value2 - Value0) * Edge1.x - (Value1 - Value0) * Edge2.x) * InvArea;
		Result.m_Value = Value0 + (0.5f - Vertex0.m_Pos.x) * Result.m_StepX + (0.5f - Vertex0.m_Pos.y) * Result.m_StepY;
		return Result;
	};

	CSpan &Span = Shade.m_Span;
	if(m_pTexture != nullptr)
	{
		if(Layer < 0 || Layer >= m_pTexture->NumLayers() || m_pTexture->Opacity(Layer) == CRasterTexture::EOpacity::EMPTY)
			return false;
		if(m_pTexture->IsText())
		{
			Source = ESource::TEXT_TEXTURE;
			Opaque = Blend == EBlend::NONE;
			Span.m_pTexels = m_pTexture->Text();
			Span.m_TextureWidth = m_pTexture->Width();
			Span.m_TextureHeight = m_pTexture->Height();
			m_TextTexels.SetColor(Color);
			Span.m_pTextTexels = m_TextTexels.Texels();
		}
		else
		{
			static constexpr float MAX_TEXELS_PER_PIXEL = 1.5f * 1.5f;
			const vec2 TexEdge1 = Vertex1.m_Tex - Vertex0.m_Tex;
			const vec2 TexEdge2 = Vertex2.m_Tex - Vertex0.m_Tex;
			float TexelsPerPixel = std::abs((TexEdge1.x * TexEdge2.y - TexEdge1.y * TexEdge2.x) * m_pTexture->Width() * m_pTexture->Height() * InvArea);
			int Level = 0;
			while(TexelsPerPixel > MAX_TEXELS_PER_PIXEL && Level + 1 < m_pTexture->NumLevels())
			{
				TexelsPerPixel /= 4.0f;
				++Level;
			}
			Source = ESource::COLOR_TEXTURE;
			Opaque = Opaque && (Blend == EBlend::NONE || m_pTexture->Opacity(Layer) == CRasterTexture::EOpacity::SOLID);
			Span.m_pTexels = m_pTexture->Texels(Level, Layer);
			Span.m_TextureWidth = m_pTexture->Level(Level).m_Width;
			Span.m_TextureHeight = m_pTexture->Level(Level).m_Height;
		}
		Shade.m_U = Plane(Vertex0.m_Tex.x * Span.m_TextureWidth, Vertex1.m_Tex.x * Span.m_TextureWidth, Vertex2.m_Tex.x * Span.m_TextureWidth);
		Shade.m_V = Plane(Vertex0.m_Tex.y * Span.m_TextureHeight, Vertex1.m_Tex.y * Span.m_TextureHeight, Vertex2.m_Tex.y * Span.m_TextureHeight);
		Span.m_StepU = ToFixed(Shade.m_U.m_StepX);
		Span.m_StepV = ToFixed(Shade.m_V.m_StepX);
	}
	if(Opaque && Blend == EBlend::ALPHA)
		Blend = EBlend::NONE;
	Shade.m_Opaque = Blend == EBlend::NONE;

	Shade.m_Mode = CRasterShade::EMode::SPAN;
	if(!UniformColor)
	{
		if(Source == ESource::NONE && Blend != EBlend::ADDITIVE)
			Shade.m_Mode = Blend == EBlend::NONE ? CRasterShade::EMode::OPAQUE_GRADIENT : CRasterShade::EMode::TRANSLUCENT_GRADIENT;
		for(int Channel = 0; Channel < 4; Channel++)
		{
			static constexpr float GRADIENT_SCALES[4] = {31.0f / 255.0f, 63.0f / 255.0f, 31.0f / 255.0f, OPAQUE_ALPHA / 255.0f};
			const float Scale = Shade.m_Mode == CRasterShade::EMode::SPAN ? 1.0f : GRADIENT_SCALES[Channel];
			Shade.m_aColor[Channel] = Plane(ColorChannel(Vertex0.m_Color, Channel) * Scale, ColorChannel(Vertex1.m_Color, Channel) * Scale, ColorChannel(Vertex2.m_Color, Channel) * Scale);
			Shade.m_aMaxColor[Channel] = ToFixed(255.0f * Scale);
			Span.m_aStepColor[Channel] = ToFixed(Shade.m_aColor[Channel].m_StepX);
		}
		Shade.SelectDrawSpan<EFactor::GRADIENT>(Source, Blend);
	}
	else if(Source == ESource::TEXT_TEXTURE || Color == WHITE)
	{
		Shade.SelectDrawSpan<EFactor::NONE>(Source, Blend);
	}
	else
	{
		Span.SetFactors(Blend == EBlend::NONE ? Color | 0xFF000000 : Color);
		Shade.SelectDrawSpan<EFactor::UNIFORM>(Source, Blend);
	}
	return true;
}

void CRasterizer::DrawRect(const CVertex (&aVertices)[4], int Layer)
{
	const auto [Left, Right] = std::minmax(aVertices[0].m_Pos.x, aVertices[2].m_Pos.x);
	const auto [Top, Bottom] = std::minmax(aVertices[0].m_Pos.y, aVertices[2].m_Pos.y);
	const int X0 = std::max(FirstPixel(ToSubpixels(Left)), m_ClipX0);
	const int Y0 = std::max(FirstPixel(ToSubpixels(Top)), m_ClipY0);
	const int X1 = std::min(FirstPixel(ToSubpixels(Right)), m_ClipX1);
	const int Y1 = std::min(FirstPixel(ToSubpixels(Bottom)), m_ClipY1);
	if(X0 >= X1 || Y0 >= Y1)
		return;

	CRasterShade Shade;
	if(!Prepare(Shade, aVertices[0], aVertices[1], aVertices[3], true, Layer))
		return;
	const int Count = X1 - X0;
	if(!Shade.m_Textured)
	{
		for(int Y = Y0; Y < Y1; Y++)
			Shade.Draw(BeginSpan(X0, X1, Y, Shade.m_Opaque), X0, Y, Count);
		return;
	}

	CSpan &Span = Shade.m_Span;
	Span.m_U = ToTexturePosition(Shade.m_U.At(X0, Y0), Span.m_TextureWidth, m_Clamp);
	Span.m_V = ToTexturePosition(Shade.m_V.At(X0, Y0), Span.m_TextureHeight, m_Clamp);
	int RowStepU = ToFixed(Shade.m_U.m_StepY);
	int RowStepV = ToFixed(Shade.m_V.m_StepY);
	if(Span.m_StepV == 0 && RowStepU == 0)
	{
		const void *pTexels = Span.m_pTexels;
		int V = Span.m_V;
		if(FitTexture(Span.m_U, Span.m_StepU, Count, Span.m_TextureWidth) && FitTexture(V, RowStepV, Y1 - Y0, Span.m_TextureHeight))
		{
			for(int Y = Y0; Y < Y1; Y++)
			{
				Span.m_pTexels = pTexels;
				Span.m_pTexels = Shade.TextureRow(V >> FIXED_BITS);
				Shade.m_pfnDrawRow(BeginSpan(X0, X1, Y, Shade.m_Opaque), Count, Span);
				V += RowStepV;
			}
			return;
		}
	}
	else if(Span.m_StepU == 0 && RowStepV == 0)
	{
		if(FitTexture(Span.m_U, RowStepU, Y1 - Y0, Span.m_TextureWidth) && FitTexture(Span.m_V, Span.m_StepV, Count, Span.m_TextureHeight))
		{
			for(int Y = Y0; Y < Y1; Y++)
			{
				Shade.m_pfnDrawSpan(BeginSpan(X0, X1, Y, Shade.m_Opaque), Count, Span);
				Span.m_U += RowStepU;
			}
			return;
		}
	}
	for(int Y = Y0; Y < Y1; Y++)
		Shade.Draw(BeginSpan(X0, X1, Y, Shade.m_Opaque), X0, Y, Count);
}

void CRasterizer::DrawPolygon(const CVertex *pVertices, int NumVertices, bool UniformColor, int Layer)
{
	dbg_assert(NumVertices == 3 || NumVertices == 4, "Invalid number of vertices");
	ivec2 aPositions[4] = {};
	int Top = 0;
	int Bottom = 0;
	for(int i = 0; i < NumVertices; i++)
	{
		aPositions[i] = ivec2(ToSubpixels(pVertices[i].m_Pos.x), ToSubpixels(pVertices[i].m_Pos.y));
		if(aPositions[i].y < aPositions[Top].y)
			Top = i;
		if(aPositions[i].y > aPositions[Bottom].y)
			Bottom = i;
	}
	const int Y0 = std::max(FirstPixel(aPositions[Top].y), m_ClipY0);
	const int Y1 = std::min(FirstPixel(aPositions[Bottom].y), m_ClipY1);
	if(Y0 >= Y1)
		return;

	CRasterShade Shade;
	if(!Prepare(Shade, pVertices[0], pVertices[1], pVertices[NumVertices - 1], UniformColor, Layer))
		return;

	class CEdge
	{
	public:
		int m_Vertex;
		int m_Direction;
		int m_EndY;
		int64_t m_X = 0;
		int64_t m_StepX = 0;
	};
	CEdge aEdges[2] = {{Top, 1, Y0}, {Top, NumVertices - 1, Y0}};
	for(int Y = Y0; Y < Y1; Y++)
	{
		for(CEdge &Edge : aEdges)
		{
			while(Y >= Edge.m_EndY)
			{
				const ivec2 Begin = aPositions[Edge.m_Vertex];
				Edge.m_Vertex = (Edge.m_Vertex + Edge.m_Direction) % NumVertices;
				const ivec2 End = aPositions[Edge.m_Vertex];
				Edge.m_EndY = FirstPixel(End.y);
				if(Y < Edge.m_EndY)
				{
					const double Slope = (double)(End.x - Begin.x) / (End.y - Begin.y);
					const double X = Begin.x + (Y * SUBPIXELS + SUBPIXELS / 2 - Begin.y) * Slope;
					Edge.m_X = std::llrint(X * (FIXED_ONE / SUBPIXELS));
					Edge.m_StepX = std::llrint(Slope * FIXED_ONE);
				}
			}
		}
		const auto [Left, Right] = std::minmax(aEdges[0].m_X, aEdges[1].m_X);
		const int X0 = std::max<int64_t>((Left + FIXED_ONE / 2 - 1) >> FIXED_BITS, m_ClipX0);
		const int X1 = std::min<int64_t>((Right + FIXED_ONE / 2 - 1) >> FIXED_BITS, m_ClipX1);
		if(X0 < X1)
			Shade.Draw(BeginSpan(X0, X1, Y, Shade.m_Opaque), X0, Y, X1 - X0);
		for(CEdge &Edge : aEdges)
			Edge.m_X += Edge.m_StepX;
	}
}

void CRasterizer::DrawQuad(const CVertex (&aVertices)[4], int Layer)
{
	const auto &[Vertex0, Vertex1, Vertex2, Vertex3] = aVertices;
	const bool UniformColor = Vertex0.m_Color == Vertex1.m_Color && Vertex0.m_Color == Vertex2.m_Color && Vertex0.m_Color == Vertex3.m_Color;

	const auto &&IsParallelogram = [](const vec2 &Point0, const vec2 &Point1, const vec2 &Point2, const vec2 &Point3, float Tolerance) {
		return std::abs(Point0.x + Point2.x - Point1.x - Point3.x) <= Tolerance && std::abs(Point0.y + Point2.y - Point1.y - Point3.y) <= Tolerance;
	};
	bool Linear = m_pTexture == nullptr || IsParallelogram(Vertex0.m_Tex, Vertex1.m_Tex, Vertex2.m_Tex, Vertex3.m_Tex, 1.0f / 65536);
	for(int Channel = 0; Channel < 4 && !UniformColor; Channel++)
		Linear = Linear && ColorChannel(Vertex0.m_Color, Channel) + ColorChannel(Vertex2.m_Color, Channel) == ColorChannel(Vertex1.m_Color, Channel) + ColorChannel(Vertex3.m_Color, Channel);

	if(Linear && UniformColor && Vertex0.m_Pos.x == Vertex3.m_Pos.x && Vertex1.m_Pos.x == Vertex2.m_Pos.x && Vertex0.m_Pos.y == Vertex1.m_Pos.y && Vertex2.m_Pos.y == Vertex3.m_Pos.y)
	{
		DrawRect(aVertices, Layer);
	}
	else if(Linear && IsParallelogram(Vertex0.m_Pos, Vertex1.m_Pos, Vertex2.m_Pos, Vertex3.m_Pos, 1.0f / 16))
	{
		DrawPolygon(aVertices, 4, UniformColor, Layer);
	}
	else
	{
		DrawPolygon(aVertices, 3, UniformColor, Layer);
		const CVertex aSecond[3] = {Vertex0, Vertex2, Vertex3};
		DrawPolygon(aSecond, 3, UniformColor, Layer);
	}
}

void CRasterizer::DrawTriangle(const CVertex (&aVertices)[3], int Layer)
{
	const bool UniformColor = aVertices[0].m_Color == aVertices[1].m_Color && aVertices[0].m_Color == aVertices[2].m_Color;
	DrawPolygon(aVertices, 3, UniformColor, Layer);
}

void CRasterizer::DrawLine(const CVertex (&aVertices)[2])
{
	const auto &&LimitPosition = [](const vec2 &Position) { return vec2(LimitRange(Position.x, MAX_POSITION), LimitRange(Position.y, MAX_POSITION)); };
	const vec2 Begin = LimitPosition(aVertices[0].m_Pos);
	const vec2 Delta = LimitPosition(aVertices[1].m_Pos) - Begin;
	const float Length = std::max(std::abs(Delta.x), std::abs(Delta.y));
	if(Length == 0.0f)
		return;

	float First = 0.0f;
	float Last = Length;
	const auto &&Clip = [&](float Position, float Step, int Min, int Max) {
		if(Step == 0.0f)
		{
			if(Position < Min || Position >= Max)
				Last = -1.0f;
			return;
		}
		const float AtMin = (Min - Position) / Step;
		const float AtMax = (Max - Position) / Step;
		First = std::max(First, std::min(AtMin, AtMax));
		Last = std::min(Last, std::max(AtMin, AtMax));
	};
	const vec2 Step = Delta / Length;
	Clip(Begin.x, Step.x, m_ClipX0, m_ClipX1);
	Clip(Begin.y, Step.y, m_ClipY0, m_ClipY1);
	if(First >= Last)
		return;

	uint32_t Color = aVertices[0].m_Color;
	const bool UniformColor = Color == aVertices[1].m_Color;
	uint32_t Texel = MakeTexel(Color, QuantizeAlpha(ColorChannel(Color, 3)));
	for(int i = std::ceil(First); i < Last; i++)
	{
		const int X = std::floor(Begin.x + i * Step.x);
		const int Y = std::floor(Begin.y + i * Step.y);
		if(X < m_ClipX0 || X >= m_ClipX1 || Y < m_ClipY0 || Y >= m_ClipY1)
			continue;
		if(!UniformColor)
		{
			Color = 0;
			for(int Channel = 0; Channel < 4; Channel++)
				Color |= (uint32_t)RoundToInt(mix<float>(ColorChannel(aVertices[0].m_Color, Channel), ColorChannel(aVertices[1].m_Color, Channel), i / Length)) << (Channel * 8);
			Texel = MakeTexel(Color, QuantizeAlpha(ColorChannel(Color, 3)));
		}
		FillRow(BeginSpan(X, X + 1, Y, false), 1, Texel);
	}
}

uint8_t CRasterizer::TileOrientation(uint8_t TexCoords)
{
	const bool Rotated = (TexCoords & 1) == ((TexCoords >> 2) & 1);
	return (TexCoords & 3) | (Rotated ? 4 : 0);
}

bool CRasterizer::BeginTiles(vec2 Offset, vec2 TileSize, uint32_t Color, ivec2 First, ivec2 Last)
{
	if(m_Blend != EBlend::NONE && QuantizeAlpha(ColorChannel(Color, 3)) == 0)
		return false;
	Finish();
	m_TileOffset = Offset;
	m_TileSize = TileSize;
	m_TileColor = Color;
	m_FirstTile = First;
	m_vTileColumns.clear();
	for(int X = First.x; X <= Last.x + 1; X++)
		m_vTileColumns.push_back(FirstPixel(ToSubpixels((X - Offset.x) * TileSize.x)));
	m_vTileRows.clear();
	for(int Y = First.y; Y <= Last.y + 1; Y++)
		m_vTileRows.push_back(FirstPixel(ToSubpixels((Y - Offset.y) * TileSize.y)));

	m_pTileSet = nullptr;
	const int MinWidth = RoundToInt(std::min(1000.0f, TileSize.x)) - 1;
	const int MinHeight = RoundToInt(std::min(1000.0f, TileSize.y)) - 1;
	const auto &&SupportsSizes = [](const std::vector<int> &vPositions, int MinSize) {
		const int MaxSize = MinSize + CTileCache::CTileSet::NUM_SIZES - 1;
		return MaxSize <= CTileCache::MAX_TILE_SIZE &&
		       std::adjacent_find(vPositions.begin(), vPositions.end(), [&](int Begin, int End) { return End - Begin < MinSize || End - Begin > MaxSize; }) == vPositions.end();
	};
	if(m_pTexture != nullptr && !m_pTexture->IsText() && m_Blend == EBlend::ALPHA && SupportsSizes(m_vTileColumns, MinWidth) && SupportsSizes(m_vTileRows, MinHeight))
		m_pTileSet = m_TileCache.TileSet(m_pTexture, Color, MinWidth, MinHeight);
	return true;
}

void CRasterizer::DrawTiles(ivec2 First, ivec2 Last, int Orientation, int Index)
{
	const auto &&Next = [](const std::vector<int> &vPositions, int Tile) {
		return (int)(std::upper_bound(vPositions.begin() + Tile + 1, vPositions.end(), vPositions[Tile + 1]) - vPositions.begin()) - 1;
	};
	for(int Y = First.y; Y <= Last.y; Y = Next(m_vTileRows, Y - m_FirstTile.y) + m_FirstTile.y)
	{
		for(int X = First.x; X <= Last.x; X = Next(m_vTileColumns, X - m_FirstTile.x) + m_FirstTile.x)
			DrawTile(X, Y, Orientation, Index);
	}
}

void CRasterizer::DrawTile(int X, int Y, int Orientation, int Index)
{
	if(m_pTileSet == nullptr)
	{
		const bool Rotated = (Orientation & 4) != 0;
		const int U = Orientation & 1;
		const int V = (Orientation >> 1) & 1;
		const auto &&Vertex = [&](int CornerX, int CornerY) -> CVertex {
			return {
				vec2((X + CornerX - m_TileOffset.x) * m_TileSize.x, (Y + CornerY - m_TileOffset.y) * m_TileSize.y),
				vec2(U ^ (Rotated ? CornerY : CornerX), V ^ (Rotated ? CornerX : CornerY)),
				m_TileColor};
		};
		DrawQuad({Vertex(0, 0), Vertex(1, 0), Vertex(1, 1), Vertex(0, 1)}, Index);
		return;
	}

	const int *pColumn = &m_vTileColumns[X - m_FirstTile.x];
	const int *pRow = &m_vTileRows[Y - m_FirstTile.y];
	const int Left = pColumn[0];
	const int Top = pRow[0];
	const int Width = pColumn[1] - Left;
	const int Height = pRow[1] - Top;
	const int BeginX = std::max(m_ClipX0 - Left, 0);
	const int BeginY = std::max(m_ClipY0 - Top, 0);
	const int EndX = std::min(m_ClipX1 - Left, Width);
	const int EndY = std::min(m_ClipY1 - Top, Height);
	if(BeginX >= EndX || BeginY >= EndY)
		return;

	const CTileCache::CSprite *pSprite = m_TileCache.Sprite(m_pTileSet, Width, Height, Orientation, Index);
	const int Stride = pSprite->m_Stride;
	const uint32_t InvAlpha = pSprite->m_InvAlpha;
	const uint16_t *pSrc = pSprite->Pixels() + BeginY * Stride;
	uint16_t *pDst = Row(Top + BeginY) + Left;
	if(pSprite->m_Type == CTileCache::CSprite::EType::UNIFORM)
	{
		for(int y = BeginY; y < EndY; y++, pSrc += Stride, pDst += m_Stride)
			DrawPixels(&pDst[BeginX], &pSrc[BeginX], EndX - BeginX, InvAlpha);
	}
	else if(pSprite->m_Type == CTileCache::CSprite::EType::MIXED)
	{
		const uint8_t *pInvAlphas = pSprite->InvAlphas(Height) + BeginY * Stride;
		const CTileCache::CSprite::CRow *pSpriteRow = pSprite->Rows(Height) + BeginY;
		for(int y = BeginY; y < EndY; y++, pSrc += Stride, pInvAlphas += Stride, pDst += m_Stride, pSpriteRow++)
		{
			const int Begin = std::max<int>(pSpriteRow->m_Begin, BeginX);
			const int End = std::min<int>(pSpriteRow->m_End, EndX);
			if(Begin >= End)
				continue;
			const int UniformBegin = std::clamp<int>(pSpriteRow->m_UniformBegin, Begin, End);
			const int UniformEnd = std::clamp<int>(pSpriteRow->m_UniformEnd, Begin, End);
			DrawMixedPixels(pDst, pSrc, pInvAlphas, Begin, UniformBegin);
			DrawPixels(&pDst[UniformBegin], &pSrc[UniformBegin], UniformEnd - UniformBegin, InvAlpha);
			DrawMixedPixels(pDst, pSrc, pInvAlphas, UniformEnd, End);
		}
	}
}

void CRasterizer::BeginGlyphs(const CRasterTexture &Text, const CRasterTexture &Outline)
{
	dbg_assert(Text.Width() == Outline.Width() && Text.Height() == Outline.Height(), "Text textures must have the same size");
	m_pGlyphs = Text.Text();
	m_pGlyphOutlines = Outline.Text();
	m_GlyphStride = Text.Width();
}

void CRasterizer::SetGlyphColors(uint32_t TextColor, uint32_t OutlineColor)
{
	m_TextTexels.SetColor(TextColor);
	m_OutlineTexels.SetColor(OutlineColor);
}

void CRasterizer::DrawGlyph(ivec2 Pos, ivec2 TexPos, ivec2 Size)
{
	const int X0 = std::max(Pos.x, m_ClipX0);
	const int Y0 = std::max(Pos.y, m_ClipY0);
	const int X1 = std::min(Pos.x + Size.x, m_ClipX1);
	const int Y1 = std::min(Pos.y + Size.y, m_ClipY1);
	if(X0 >= X1)
		return;
	const uint32_t *pTextTexels = m_TextTexels.Texels();
	const uint32_t *pOutlineTexels = m_OutlineTexels.Texels();
	for(int Y = Y0; Y < Y1; Y++)
	{
		const size_t Offset = (size_t)(TexPos.y + Y - Pos.y) * m_GlyphStride + TexPos.x + X0 - Pos.x;
		const uint8_t *pText = m_pGlyphs + Offset;
		const uint8_t *pOutline = m_pGlyphOutlines + Offset;
		uint16_t *pDst = BeginSpan(X0, X1, Y, false);
		for(int Count = X1 - X0; Count > 0; --Count, ++pDst)
		{
			const uint32_t TextAlpha = *pText++;
			const uint32_t OutlineAlpha = *pOutline++;
			if((TextAlpha | OutlineAlpha) == 0)
				continue;
			const uint32_t TextTexel = pTextTexels[TextAlpha];
			const uint32_t InvAlpha = TextTexel >> 16;
			if(InvAlpha == 0)
			{
				*pDst = TextTexel;
				continue;
			}
			const uint32_t OutlineTexel = pOutlineTexels[OutlineAlpha];
			uint32_t Pixel = BlendPixel(*pDst, OutlineTexel, OutlineTexel >> 16);
			if(TextAlpha != 0)
				Pixel = BlendPixel(Pixel, TextTexel, InvAlpha);
			*pDst = Pixel;
		}
	}
}
