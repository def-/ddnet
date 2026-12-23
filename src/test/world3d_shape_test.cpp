#include <base/math.h>
#include <base/vmath.h>

#include <game/client/components/world3d_shape.h>
#include <game/mapitems.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static constexpr int SIZE = CTileShape::SIZE;

/**
 * @param Opacity Function that returns the opacity at a position from -1 to 1 in both directions.
 */
template<typename TFunction>
static CTileShape CreateShape(TFunction &&Opacity)
{
	CTileShape Shape;
	for(int y = 0; y < SIZE; ++y)
	{
		for(int x = 0; x < SIZE; ++x)
			Shape.m_aPixels[y * SIZE + x] = Opacity(vec2(x + 0.5f, y + 0.5f) * 2.0f / SIZE - vec2(1.0f, 1.0f));
	}
	return Shape;
}

static uint8_t PixelAt(const CTileShape &Shape, int x, int y)
{
	return Shape.m_aPixels[y * SIZE + x];
}

TEST(World3DShape, Filled)
{
	CTileShape Shape = CreateShape([](vec2 Pos) { return 255; });
	EXPECT_TRUE(Shape.FindOutline());
	EXPECT_TRUE(Shape.IsFilled());
	EXPECT_FLOAT_EQ(Shape.Filled(), 1.0f);
	EXPECT_FALSE(Shape.IsCornerPiece());
}

TEST(World3DShape, Empty)
{
	CTileShape Shape;
	EXPECT_FALSE(Shape.IsCornerPiece());
	EXPECT_FALSE(Shape.FindOutline());
	EXPECT_FALSE(Shape.IsFilled());
	EXPECT_FLOAT_EQ(Shape.Filled(), 0.0f);
}

TEST(World3DShape, Translucent)
{
	CTileShape Shape = CreateShape([](vec2 Pos) { return Pos.x < 0.0f ? 60 : 0; });
	ASSERT_TRUE(Shape.FindOutline());
	EXPECT_FLOAT_EQ(Shape.Filled(), 0.5f);
	EXPECT_EQ(PixelAt(Shape, 0, 0), 255);
	EXPECT_EQ(PixelAt(Shape, SIZE - 1, 0), 0);
}

TEST(World3DShape, Outlines)
{
	CTileShape Half = CreateShape([](vec2 Pos) { return Pos.x + Pos.y < 0.0f ? 255 : 0; });
	EXPECT_TRUE(Half.FindOutline());
	CTileShape Circle = CreateShape([](vec2 Pos) { return length(Pos) < 1.0f ? 255 : 0; });
	EXPECT_TRUE(Circle.FindOutline());
	CTileShape CutCorner = CreateShape([](vec2 Pos) { return Pos.x + Pos.y < 1.0f ? 255 : 0; });
	EXPECT_TRUE(CutCorner.FindOutline());
	EXPECT_FALSE(CutCorner.IsFilled());
	CTileShape Wave = CreateShape([](vec2 Pos) { return Pos.y > std::sin(Pos.x * pi * 2.0f) * 0.1f ? 255 : 0; });
	EXPECT_TRUE(Wave.FindOutline());
}

TEST(World3DShape, CornerPiece)
{
	CTileShape Shape = CreateShape([](vec2 Pos) { return distance(Pos, vec2(1.0f, 1.0f)) > 2.0f ? 255 : 0; });
	EXPECT_TRUE(Shape.IsCornerPiece());
	EXPECT_TRUE(Shape.FindOutline());
}

TEST(World3DShape, NoOutline)
{
	CTileShape Frame = CreateShape([](vec2 Pos) { return std::max(absolute(Pos.x), absolute(Pos.y)) > 0.7f ? 255 : 0; });
	EXPECT_FALSE(Frame.FindOutline());
	CTileShape SoftEdge = CreateShape([](vec2 Pos) { return (Pos.x + 1.0f) * 127.0f; });
	EXPECT_FALSE(SoftEdge.FindOutline());
	CTileShape Symbol = CreateShape([](vec2 Pos) { return length(Pos) < 0.8f && std::min(absolute(Pos.x), absolute(Pos.y)) < 0.15f ? 255 : 0; });
	EXPECT_FALSE(Symbol.FindOutline());
	CTileShape Stripes = CreateShape([](vec2 Pos) { return std::fmod(Pos.x + 1.0f, 0.25f) < 0.125f ? 255 : 0; });
	EXPECT_FALSE(Stripes.FindOutline());
}

TEST(World3DShape, Simplify)
{
	// a line around it, dirt outside of it and a small hole
	CTileShape Shape = CreateShape([](vec2 Pos) { return Pos.x < -0.9f ? 200 : (Pos.x < 0.0f ? 100 : 0); });
	Shape.m_aPixels[10 * SIZE + 28] = 255;
	Shape.m_aPixels[20 * SIZE + 8] = 0;
	ASSERT_TRUE(Shape.FindOutline());
	EXPECT_EQ(PixelAt(Shape, 28, 10), 0);
	EXPECT_EQ(PixelAt(Shape, 8, 20), 255);
	EXPECT_FLOAT_EQ(Shape.Filled(), 0.5f);

	const CTileShape Copy = Shape;
	EXPECT_TRUE(Shape.FindOutline());
	EXPECT_EQ(Shape.m_aPixels, Copy.m_aPixels);
}

TEST(World3DShape, Turned)
{
	// only the top left corner is filled
	const CTileShape Shape = CreateShape([](vec2 Pos) { return Pos.x < -0.5f && Pos.y < 0.0f ? 255 : 0; });
	const int LAST = SIZE - 1;
	EXPECT_EQ(Shape.Turned(0).m_aPixels, Shape.m_aPixels);
	EXPECT_EQ(PixelAt(Shape.Turned(TILEFLAG_XFLIP), LAST, 0), 255);
	EXPECT_EQ(PixelAt(Shape.Turned(TILEFLAG_YFLIP), 0, LAST), 255);
	// clockwise
	const CTileShape Rotated = Shape.Turned(TILEFLAG_ROTATE);
	EXPECT_EQ(PixelAt(Rotated, LAST, 0), 255);
	EXPECT_EQ(PixelAt(Rotated, SIZE / 2, 0), 255);
	EXPECT_EQ(PixelAt(Rotated, LAST, SIZE / 2), 0);
	EXPECT_EQ(PixelAt(Rotated, 0, 0), 0);
	// the tile is flipped before it is rotated
	EXPECT_EQ(PixelAt(Shape.Turned(TILEFLAG_ROTATE | TILEFLAG_XFLIP), LAST, LAST), 255);
	EXPECT_EQ(PixelAt(Shape.Turned(TILEFLAG_ROTATE | TILEFLAG_YFLIP), 0, 0), 255);
	EXPECT_EQ(Shape.Turned(TILEFLAG_XFLIP | TILEFLAG_YFLIP).m_aPixels, Rotated.Turned(TILEFLAG_ROTATE).m_aPixels);
}

TEST(World3DShape, AddAndRemove)
{
	const CTileShape Left = CreateShape([](vec2 Pos) { return Pos.x < 0.0f ? 255 : 0; });
	const CTileShape Top = CreateShape([](vec2 Pos) { return Pos.y < 0.0f ? 255 : 0; });
	CTileShape Shape = Left;
	Shape.Add(Top);
	EXPECT_FLOAT_EQ(Shape.Filled(), 0.75f);
	Shape.Remove(Left);
	EXPECT_FLOAT_EQ(Shape.Filled(), 0.25f);
	EXPECT_EQ(PixelAt(Shape, SIZE - 1, 0), 255);
}

TEST(World3DShape, Connected)
{
	const CTileShape Left = CreateShape([](vec2 Pos) { return Pos.x < 0.0f ? 255 : 0; });
	const CTileShape Right = CreateShape([](vec2 Pos) { return Pos.x > 0.0f ? 255 : 0; });
	EXPECT_TRUE(Left.IsConnected(ESide::LEFT, Right));
	EXPECT_FALSE(Left.IsConnected(ESide::RIGHT, Right));
	EXPECT_TRUE(Left.IsConnected(ESide::BOTTOM, Left));
	EXPECT_FALSE(Left.IsConnected(ESide::TOP, Right));
}

TEST(World3DShape, Measure)
{
	// two tiles next to each other in a picture, only half of the second one is filled
	for(const int TileSize : {8, 50, 64})
	{
		std::vector<uint8_t> vPicture((size_t)TileSize * 2 * TileSize * 4, 0);
		for(int y = 0; y < TileSize / 2; ++y)
		{
			for(int x = TileSize; x < TileSize * 2; ++x)
				vPicture[((size_t)y * TileSize * 2 + x) * 4 + 3] = 80;
		}
		CTileShape Shape;
		Shape.Measure(&vPicture[(size_t)TileSize * 4], TileSize, TileSize, TileSize * 2);
		EXPECT_EQ(PixelAt(Shape, 0, 0), 80);
		EXPECT_EQ(PixelAt(Shape, SIZE - 1, SIZE / 2 - 1), 80);
		EXPECT_EQ(PixelAt(Shape, 0, SIZE / 2 + 1), 0);
		EXPECT_EQ(PixelAt(Shape, SIZE - 1, SIZE - 1), 0);
		Shape.Measure(vPicture.data(), TileSize, TileSize, TileSize * 2);
		EXPECT_FLOAT_EQ(Shape.Filled(), 0.0f);
	}
}
