#include "world3d_shape.h"

#include <base/vmath.h>

#include <game/mapitems.h>

#include <algorithm>
#include <bit>
#include <numeric>

namespace
{
	/**
	 * Leftmost and rightmost position in each row of a part of a shape.
	 */
	class COutline
	{
	public:
		void Add(ivec2 Pixel)
		{
			// the corners of the pixel
			for(const int Row : {Pixel.y, Pixel.y + 1})
			{
				m_aLeft[Row] = std::min(m_aLeft[Row], Pixel.x);
				m_aRight[Row] = std::max(m_aRight[Row], Pixel.x + 1);
			}
			m_Top = std::min(m_Top, Pixel.y);
			m_Bottom = std::max(m_Bottom, Pixel.y + 1);
		}

		/**
		 * @return Area of the convex hull in pixels.
		 */
		float HullArea() const
		{
			return AreaInside([&](int Row) { return m_aRight[Row]; }) + AreaInside([&](int Row) { return -m_aLeft[Row]; });
		}

		COutline()
		{
			m_aLeft.fill(CTileShape::SIZE);
			m_aRight.fill(0);
		}

	private:
		template<typename TFunction>
		float AreaInside(TFunction &&Position) const
		{
			float Area = 0.0f;
			int Row = m_Top;
			while(Row < m_Bottom)
			{
				// the next corner of the hull is the one in the outermost direction
				int Next = Row + 1;
				for(int Other = Row + 2; Other <= m_Bottom; ++Other)
				{
					if((Position(Other) - Position(Row)) * (Next - Row) >= (Position(Next) - Position(Row)) * (Other - Row))
						Next = Other;
				}
				Area += (Position(Row) + Position(Next)) * 0.5f * (Next - Row);
				Row = Next;
			}
			return Area;
		}

		std::array<int, CTileShape::SIZE + 1> m_aLeft;
		std::array<int, CTileShape::SIZE + 1> m_aRight;
		int m_Top = CTileShape::SIZE;
		int m_Bottom = 0;
	};
}

void CTileShape::Measure(const uint8_t *pPixels, int Width, int Height, int PictureWidth)
{
	const auto &&FirstPixel = [](int Pos, int Size) { return Pos * Size / SIZE; };
	const auto &&EndPixel = [](int Pos, int Size) { return std::max((Pos + 1) * Size / SIZE, Pos * Size / SIZE + 1); };
	for(int y = 0; y < SIZE; ++y)
	{
		for(int x = 0; x < SIZE; ++x)
		{
			int Sum = 0;
			int Num = 0;
			for(int PixelY = FirstPixel(y, Height); PixelY < EndPixel(y, Height); ++PixelY)
			{
				for(int PixelX = FirstPixel(x, Width); PixelX < EndPixel(x, Width); ++PixelX)
				{
					Sum += pPixels[((size_t)PixelY * PictureWidth + PixelX) * 4 + 3];
					++Num;
				}
			}
			m_aPixels[y * SIZE + x] = Sum / Num;
		}
	}
}

bool CTileShape::FindOutline()
{
	if(!m_IsSimplified)
	{
		m_IsSimplified = true;
		m_HasOutline = RemoveSoftEdges() && SimplifyParts();
	}
	return m_HasOutline;
}

bool CTileShape::RemoveSoftEdges()
{
	std::array<int, 256> aNumPixels = {};
	for(const uint8_t Pixel : m_aPixels)
		++aNumPixels[Pixel];
	const int NumVisible = std::accumulate(aNumPixels.begin() + 13, aNumPixels.end(), 0);
	if(NumVisible == 0)
		return false;
	// the most opaque pixels can be a thin line around the ones that are inside
	int Opacity = 255;
	for(int NumAbove = aNumPixels[Opacity]; NumAbove < NumVisible * 0.15f; NumAbove += aNumPixels[Opacity])
		--Opacity;
	int NumSoft = 0;
	for(uint8_t &Pixel : m_aPixels)
	{
		Pixel = std::min(Pixel * 255 / Opacity, 255);
		NumSoft += Pixel > 50 && Pixel < 205;
	}
	return NumSoft < NUM_PIXELS * 0.3f;
}

bool CTileShape::SimplifyParts()
{
	static constexpr int MAX_DIRT = 12;
	static constexpr int MAX_HOLE = 64;
	static constexpr int MAX_FILLED_PARTS = 4;
	static constexpr int MAX_EMPTY_PARTS = 8;
	int NumFilledParts = 0;
	int NumEmptyParts = 0;
	bool IsConvex = true;
	bool IsCutOut = true; // only convex parts are missing
	std::array<bool, NUM_PIXELS> aVisited = {};
	std::array<int, NUM_PIXELS> aPart;
	for(int Start = 0; Start < NUM_PIXELS; ++Start)
	{
		if(aVisited[Start])
			continue;
		// collect all connected pixels that are also filled or also empty
		const bool IsFilled = m_aPixels[Start] > 127;
		bool IsAtBorder = false;
		COutline Outline;
		aPart[0] = Start;
		aVisited[Start] = true;
		int Num = 1;
		for(int i = 0; i < Num; ++i)
		{
			const ivec2 Pos = ivec2(aPart[i] % SIZE, aPart[i] / SIZE);
			Outline.Add(Pos);
			for(const ivec2 &Way : {ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1)})
			{
				const ivec2 Next = Pos + Way;
				if(Next.x < 0 || Next.y < 0 || Next.x >= SIZE || Next.y >= SIZE)
				{
					IsAtBorder = true;
					continue;
				}
				const int Index = Next.y * SIZE + Next.x;
				if(aVisited[Index] || (m_aPixels[Index] > 127) != IsFilled)
					continue;
				aVisited[Index] = true;
				aPart[Num] = Index;
				++Num;
			}
		}

		if(IsFilled ? Num <= MAX_DIRT : !IsAtBorder)
		{
			if(!IsFilled && Num > MAX_HOLE)
				return false;
			for(int i = 0; i < Num; ++i)
				m_aPixels[aPart[i]] = IsFilled ? 0 : 255;
			continue;
		}
		const bool IsPartConvex = Num < 40 || Num >= Outline.HullArea() * 0.85f;
		if(IsFilled)
		{
			++NumFilledParts;
			IsConvex &= IsPartConvex;
		}
		else
		{
			++NumEmptyParts;
			IsCutOut &= IsPartConvex;
		}
	}
	return NumFilledParts > 0 && NumFilledParts <= MAX_FILLED_PARTS && NumEmptyParts <= MAX_EMPTY_PARTS && (IsConvex || IsCutOut);
}

CTileShape CTileShape::Turned(int TileFlags) const
{
	CTileShape Result = *this;
	for(int y = 0; y < SIZE; ++y)
	{
		for(int x = 0; x < SIZE; ++x)
		{
			ivec2 Pos = TileFlags & TILEFLAG_ROTATE ? ivec2(y, SIZE - 1 - x) : ivec2(x, y);
			if(TileFlags & TILEFLAG_XFLIP)
				Pos.x = SIZE - 1 - Pos.x;
			if(TileFlags & TILEFLAG_YFLIP)
				Pos.y = SIZE - 1 - Pos.y;
			Result.m_aPixels[y * SIZE + x] = m_aPixels[Pos.y * SIZE + Pos.x];
		}
	}
	return Result;
}

void CTileShape::Add(const CTileShape &Other)
{
	for(int i = 0; i < NUM_PIXELS; ++i)
		m_aPixels[i] = std::max(m_aPixels[i], Other.m_aPixels[i]);
}

void CTileShape::Remove(const CTileShape &Other)
{
	for(int i = 0; i < NUM_PIXELS; ++i)
		m_aPixels[i] = std::min<int>(m_aPixels[i], 255 - Other.m_aPixels[i]);
}

float CTileShape::Filled() const
{
	return std::accumulate(m_aPixels.begin(), m_aPixels.end(), 0) / (NUM_PIXELS * 255.0f);
}

bool CTileShape::IsCornerPiece() const
{
	static constexpr float RADIUS = SIZE * 0.95f;
	int Sum = 0;
	std::array<int, 4> aSumAtCorner = {};
	for(int y = 0; y < SIZE; ++y)
	{
		for(int x = 0; x < SIZE; ++x)
		{
			const int Pixel = m_aPixels[y * SIZE + x];
			Sum += Pixel;
			for(int Corner = 0; Corner < 4; ++Corner)
			{
				const vec2 FromOpposite = vec2(Corner % 2 ? x + 0.5f : SIZE - x - 0.5f, Corner / 2 ? y + 0.5f : SIZE - y - 0.5f);
				if(length_squared(FromOpposite) > RADIUS * RADIUS)
					aSumAtCorner[Corner] += Pixel;
			}
		}
	}
	return Sum > 0 && *std::max_element(aSumAtCorner.begin(), aSumAtCorner.end()) > Sum * 0.9f;
}

bool CTileShape::IsConnected(ESide Side, const CTileShape &Other) const
{
	return std::popcount(FilledAtSide(Side) & Other.FilledAtSide(OppositeSide(Side))) >= SIZE / 10;
}

uint32_t CTileShape::FilledAtSide(ESide Side) const
{
	static_assert(SIZE == 32);
	uint32_t Result = 0;
	for(int i = 0; i < SIZE; ++i)
	{
		const bool IsVertical = Side == ESide::LEFT || Side == ESide::RIGHT;
		const int Line = Side == ESide::RIGHT || Side == ESide::BOTTOM ? SIZE - 1 : 0;
		if(m_aPixels[IsVertical ? i * SIZE + Line : Line * SIZE + i] > 127)
			Result |= 1u << i;
	}
	return Result;
}
