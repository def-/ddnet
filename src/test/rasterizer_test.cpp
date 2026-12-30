#include <engine/client/backend/terminal/rasterizer.h>
#include <engine/client/backend/terminal/task_pool.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <vector>

static constexpr uint32_t WHITE = 0xFFFFFFFF;
static constexpr uint32_t BLACK = 0xFF000000;
static constexpr uint32_t RED = 0xFF0000FF;

class CRasterizerTest : public ::testing::Test
{
protected:
	static constexpr int WIDTH = 32;
	static constexpr int HEIGHT = 16;
	static constexpr int CELL_WIDTH = 4;
	static constexpr int CELL_HEIGHT = 8;
	static constexpr int COLUMNS = WIDTH / CELL_WIDTH;
	static constexpr int ROWS = HEIGHT / CELL_HEIGHT;

	std::vector<uint32_t> m_vPixels = std::vector<uint32_t>(WIDTH * HEIGHT, BLACK);
	std::vector<CRasterText> m_vTexts = std::vector<CRasterText>(COLUMNS * ROWS);
	std::unique_ptr<CRasterTexture> m_pTexture;
	CRasterizer m_Rasterizer;

	CRasterTarget Target()
	{
		CRasterTarget Target;
		Target.m_pPixels = m_vPixels.data();
		Target.m_Width = WIDTH;
		Target.m_Height = HEIGHT;
		Target.m_pTexts = m_vTexts.data();
		Target.m_Columns = COLUMNS;
		Target.m_Rows = ROWS;
		Target.m_CellWidth = CELL_WIDTH;
		Target.m_CellHeight = CELL_HEIGHT;
		return Target;
	}

	void SetUp() override { m_Rasterizer.SetTarget(Target(), 0, HEIGHT); }

	uint32_t Pixel(int X, int Y) const { return m_vPixels[Y * WIDTH + X]; }

	void SetTexture(const std::vector<uint8_t> &vData, int Width, int Height, bool Layers)
	{
		m_pTexture = std::make_unique<CRasterTexture>(vData.data(), Width, Height, Layers);
		m_Rasterizer.SetTexture(m_pTexture.get());
	}

	void DrawRect(float X, float Y, float W, float H, uint32_t Color)
	{
		DrawTexRect(X, Y, W, H, Color, 0);
	}

	void DrawTexRect(float X, float Y, float W, float H, uint32_t Color, int Layer)
	{
		m_Rasterizer.DrawQuad({
					      {vec2(X, Y), vec2(0.0f, 0.0f), Color},
					      {vec2(X + W, Y), vec2(1.0f, 0.0f), Color},
					      {vec2(X + W, Y + H), vec2(1.0f, 1.0f), Color},
					      {vec2(X, Y + H), vec2(0.0f, 1.0f), Color},
				      },
			Layer);
	}

	void DrawText(int Column, int Row, uint32_t Color)
	{
		CRasterText Text;
		Text.m_Char = 'x';
		Text.m_Color = Color;
		Text.m_Visibility = 255;
		m_Rasterizer.DrawText(Column, Row, Text);
	}
};

TEST_F(CRasterizerTest, RectCoversPixelCenters)
{
	DrawRect(2.0f, 3.0f, 4.0f, 5.0f, WHITE);
	for(int y = 0; y < HEIGHT; y++)
	{
		for(int x = 0; x < WIDTH; x++)
			EXPECT_EQ(Pixel(x, y), x >= 2 && x < 6 && y >= 3 && y < 8 ? WHITE : BLACK) << x << " " << y;
	}
}

TEST_F(CRasterizerTest, AdjacentQuadsDoNotOverlapOrLeaveGaps)
{
	m_Rasterizer.SetBlend(CRasterizer::EBlend::ADDITIVE);
	const uint32_t Color = 0xFF101010;
	for(int i = 0; i < 7; i++)
		DrawRect(i * 4.57f, 0.0f, 4.57f, 16.0f, Color);
	for(int x = 0; x < WIDTH; x++)
		EXPECT_EQ(Pixel(x, 5), Color) << x;
}

TEST_F(CRasterizerTest, RotatedQuad)
{
	m_Rasterizer.DrawQuad({
				      {vec2(16.0f, 0.0f), vec2(0.0f, 0.0f), WHITE},
				      {vec2(24.0f, 8.0f), vec2(0.0f, 0.0f), WHITE},
				      {vec2(16.0f, 16.0f), vec2(0.0f, 0.0f), WHITE},
				      {vec2(8.0f, 8.0f), vec2(0.0f, 0.0f), WHITE},
			      },
		0);
	EXPECT_EQ(Pixel(16, 8), WHITE);
	EXPECT_EQ(Pixel(9, 8), WHITE);
	EXPECT_EQ(Pixel(8, 0), BLACK);
	EXPECT_EQ(Pixel(23, 15), BLACK);
	const int Area = std::count(m_vPixels.begin(), m_vPixels.end(), WHITE);
	EXPECT_NEAR(Area, 128, 8);
}

TEST_F(CRasterizerTest, AlphaBlending)
{
	DrawRect(0.0f, 0.0f, 32.0f, 16.0f, WHITE);
	DrawRect(0.0f, 0.0f, 32.0f, 16.0f, 0x800000FF);
	const uint32_t Color = Pixel(4, 4);
	EXPECT_NEAR(Color & 255, 255, 2);
	EXPECT_NEAR((Color >> 8) & 255, 127, 2);
	EXPECT_NEAR((Color >> 16) & 255, 127, 2);
	EXPECT_GE(Color >> 24, 254u);

	DrawRect(0.0f, 0.0f, 32.0f, 16.0f, 0x00FF00FF);
	EXPECT_EQ(Pixel(4, 4), Color);
}

TEST_F(CRasterizerTest, Clip)
{
	m_Rasterizer.SetClip(4, 4, 8, 8);
	DrawRect(0.0f, 0.0f, 32.0f, 16.0f, WHITE);
	EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), 16);
	m_Rasterizer.ResetClip();
	DrawRect(0.0f, 0.0f, 32.0f, 16.0f, WHITE);
	EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), WIDTH * HEIGHT);
}

TEST_F(CRasterizerTest, HugeAndInvalidCoordinates)
{
	DrawRect(-1.0e9f, -1.0e9f, 2.0e9f, 2.0e9f, WHITE);
	EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), WIDTH * HEIGHT);
	DrawRect(std::numeric_limits<float>::quiet_NaN(), 0.0f, 10.0f, 10.0f, RED);
	DrawRect(std::numeric_limits<float>::infinity(), 0.0f, 10.0f, 10.0f, RED);
	EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), WIDTH * HEIGHT);
}

TEST_F(CRasterizerTest, HugeTextureCoordinates)
{
	SetTexture(std::vector<uint8_t>(4 * 4 * 4, 255), 4, 4, false);
	for(const CRasterizer::EWrap Wrap : {CRasterizer::EWrap::REPEAT, CRasterizer::EWrap::CLAMP, CRasterizer::EWrap::TILES})
	{
		m_Rasterizer.SetWrap(Wrap);
		for(const float Offset : {1.0e12f, -1.0e12f, 1.0e20f, -1.0e20f, 1.0e38f, -1.0e38f, std::numeric_limits<float>::infinity()})
		{
			std::fill(m_vPixels.begin(), m_vPixels.end(), BLACK);
			m_Rasterizer.DrawQuad({
						      {vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), WHITE},
						      {vec2(WIDTH, 0.0f), vec2(8.0f, 0.0f), WHITE},
						      {vec2(WIDTH, HEIGHT), vec2(8.0f + Offset, 0.0f), WHITE},
						      {vec2(0.0f, HEIGHT), vec2(Offset, 0.0f), WHITE},
					      },
				0);
			EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), WIDTH * HEIGHT);
		}
	}
}

TEST_F(CRasterizerTest, ThinRectsStayVisible)
{
	for(int i = 0; i < 10; i++)
	{
		std::fill(m_vPixels.begin(), m_vPixels.end(), BLACK);
		DrawRect(4.0f + i * 0.1f, 0.0f, 0.5f, 16.0f, WHITE);
		int Sum = 0;
		for(int x = 0; x < WIDTH; x++)
			Sum += Pixel(x, 5) & 255;
		EXPECT_NEAR(Sum, 127, 2) << i;
	}
}

TEST_F(CRasterizerTest, Texture)
{
	const std::vector<uint8_t> vData = {
		255, 0, 0, 255, 0, 255, 0, 255,
		0, 0, 255, 255, 255, 255, 255, 0};
	SetTexture(vData, 2, 2, false);
	m_Rasterizer.SetWrap(CRasterizer::EWrap::CLAMP);
	DrawTexRect(0.0f, 0.0f, 16.0f, 16.0f, WHITE, 0);
	EXPECT_EQ(Pixel(0, 0), RED);
	EXPECT_EQ(Pixel(15, 0), 0xFF00FF00);
	EXPECT_EQ(Pixel(0, 15), 0xFFFF0000);
	EXPECT_EQ(Pixel(15, 15), BLACK);
}

TEST_F(CRasterizerTest, RepeatedTexture)
{
	std::vector<uint8_t> vData;
	for(int i = 0; i < 4 * 4; i++)
		vData.insert(vData.end(), {(uint8_t)(i % 4 < 2 ? 255 : 0), 0, 0, 255});
	SetTexture(vData, 4, 4, false);
	const auto &&Draw = [this](CRasterizer::EWrap Wrap) {
		m_Rasterizer.SetWrap(Wrap);
		m_Rasterizer.DrawQuad({
					      {vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), WHITE},
					      {vec2(32.0f, 0.0f), vec2(4.0f, 0.0f), WHITE},
					      {vec2(32.0f, 16.0f), vec2(4.0f, 2.0f), WHITE},
					      {vec2(0.0f, 16.0f), vec2(0.0f, 2.0f), WHITE},
				      },
			0);
	};

	Draw(CRasterizer::EWrap::REPEAT);
	EXPECT_NEAR(Pixel(7, 8) & 255, 64, 2);
	EXPECT_NEAR(Pixel(8, 8) & 255, 191, 2);

	Draw(CRasterizer::EWrap::TILES);
	for(int Tile = 0; Tile < 4; Tile++)
	{
		EXPECT_EQ(Pixel(Tile * 8, 8), RED);
		EXPECT_EQ(Pixel(Tile * 8 + 7, 8), BLACK);
	}
}

TEST_F(CRasterizerTest, TextureMipLevel)
{
	std::vector<uint8_t> vData;
	for(int i = 0; i < 64 * 64; i++)
	{
		const uint8_t Value = (i + i / 64) % 2 == 0 ? 255 : 0;
		vData.insert(vData.end(), {Value, Value, Value, 255});
	}
	SetTexture(vData, 64, 64, false);
	m_Rasterizer.SetWrap(CRasterizer::EWrap::CLAMP);
	DrawTexRect(0.0f, 0.0f, 16.0f, 16.0f, WHITE, 0);
	EXPECT_NEAR(Pixel(7, 7) & 255, 128, 2);
	EXPECT_NEAR(Pixel(8, 7) & 255, 128, 2);
}

TEST_F(CRasterizerTest, LayeredTextureDoesNotBleed)
{
	constexpr int SIZE = 16 * 4;
	std::vector<uint8_t> vData(SIZE * SIZE * 4);
	for(int y = 0; y < SIZE; y++)
	{
		for(int x = 0; x < SIZE; x++)
		{
			const int Layer = y / 4 * 16 + x / 4;
			uint8_t *pPixel = &vData[(y * SIZE + x) * 4];
			pPixel[0] = Layer == 17 ? 255 : 0;
			pPixel[1] = Layer == 17 ? 0 : 255;
			pPixel[3] = Layer == 18 ? 0 : 255;
		}
	}
	SetTexture(vData, SIZE, SIZE, true);
	EXPECT_EQ(m_pTexture->NumLayers(), 256);
	EXPECT_TRUE(m_pTexture->IsOpaque(17));
	EXPECT_TRUE(m_pTexture->IsEmpty(18));
	for(const float Size : {16.0f, 7.0f, 2.0f, 1.0f})
	{
		std::fill(m_vPixels.begin(), m_vPixels.end(), BLACK);
		DrawTexRect(0.0f, 0.0f, Size, Size, WHITE, 17);
		EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), RED), (int)(Size * Size)) << Size;
	}
	DrawTexRect(0.0f, 0.0f, 16.0f, 16.0f, WHITE, 18);
	EXPECT_EQ(Pixel(0, 0), RED);
}

TEST_F(CRasterizerTest, BandsMatchWholeTarget)
{
	const auto &&Draw = [this]() {
		m_Rasterizer.DrawQuad({
					      {vec2(3.0f, 1.0f), vec2(0.0f, 0.0f), WHITE},
					      {vec2(29.0f, 4.0f), vec2(0.0f, 0.0f), RED},
					      {vec2(27.0f, 14.0f), vec2(0.0f, 0.0f), WHITE},
					      {vec2(1.0f, 12.0f), vec2(0.0f, 0.0f), 0x40FF00FF},
				      },
			0);
		DrawText(3, 0, WHITE);
		DrawText(3, 1, WHITE);
		DrawRect(8.0f, 0.0f, 10.0f, 16.0f, 0x80804020);
	};
	Draw();
	const std::vector<uint32_t> vPixels = m_vPixels;
	const std::vector<CRasterText> vTexts = m_vTexts;
	std::fill(m_vPixels.begin(), m_vPixels.end(), BLACK);
	std::fill(m_vTexts.begin(), m_vTexts.end(), CRasterText());
	for(int Band = 0; Band < ROWS; Band++)
	{
		m_Rasterizer.SetTarget(Target(), Band * CELL_HEIGHT, (Band + 1) * CELL_HEIGHT);
		Draw();
	}
	EXPECT_EQ(m_vPixels, vPixels);
	for(size_t i = 0; i < vTexts.size(); i++)
	{
		EXPECT_EQ(m_vTexts[i].m_Color, vTexts[i].m_Color);
		EXPECT_EQ(m_vTexts[i].m_Visibility, vTexts[i].m_Visibility);
	}
}

TEST_F(CRasterizerTest, TextIsCoveredByLaterPrimitives)
{
	for(int Column = 0; Column < COLUMNS; Column++)
		DrawText(Column, 0, WHITE);
	DrawRect(4.0f, 0.0f, 4.0f, 8.0f, BLACK);
	DrawRect(8.0f, 0.0f, 4.0f, 8.0f, 0x80000000);
	DrawRect(12.0f, 0.0f, 4.0f, 2.0f, BLACK);
	DrawRect(16.0f, 0.0f, 4.0f, 8.0f, 0x00000000);
	EXPECT_EQ(m_vTexts[0].m_Visibility, 255);
	EXPECT_EQ(m_vTexts[0].m_Color, WHITE);
	EXPECT_EQ(m_vTexts[1].m_Visibility, 0);
	EXPECT_EQ(m_vTexts[1].m_Char, 0u);
	EXPECT_NEAR(m_vTexts[2].m_Visibility, 127, 2);
	EXPECT_NEAR(m_vTexts[2].m_Color & 255, 127, 2);
	EXPECT_EQ(m_vTexts[3].m_Visibility, 255);
	EXPECT_EQ(m_vTexts[4].m_Visibility, 255);
}

TEST_F(CRasterizerTest, PixelsBelowLastRowDoNotChangeText)
{
	CRasterTarget SmallerTarget = Target();
	SmallerTarget.m_Rows = ROWS - 1;
	SmallerTarget.m_HasTexts = true;
	m_Rasterizer.SetTarget(SmallerTarget, 0, HEIGHT);
	const auto &&ExpectOnlyFirstRowsRemoved = [&](auto &&Function) {
		for(CRasterText &Text : m_vTexts)
			Text.m_Visibility = 255;
		Function();
		for(int Column = 0; Column < COLUMNS; Column++)
		{
			EXPECT_EQ(m_vTexts[Column].m_Visibility, 0);
			EXPECT_EQ(m_vTexts[(ROWS - 1) * COLUMNS + Column].m_Visibility, 255);
		}
	};
	ExpectOnlyFirstRowsRemoved([&]() { DrawRect(0.0f, 0.0f, WIDTH, HEIGHT, RED); });
	ExpectOnlyFirstRowsRemoved([&]() { m_Rasterizer.Clear(RED); });
}

TEST_F(CRasterizerTest, TextIsBlendedWithBackground)
{
	DrawRect(0.0f, 0.0f, 4.0f, 8.0f, RED);
	DrawText(0, 0, 0x80FFFFFF);
	DrawText(1, 0, 0x08FFFFFF);
	EXPECT_NEAR(m_vTexts[0].m_Color & 255, 255, 2);
	EXPECT_NEAR((m_vTexts[0].m_Color >> 8) & 255, 128, 2);
	EXPECT_EQ(m_vTexts[1].m_Visibility, 0);
}

TEST_F(CRasterizerTest, TextIsClipped)
{
	m_Rasterizer.SetClip(4, 0, 12, 8);
	for(int Column = 0; Column < COLUMNS; Column++)
	{
		DrawText(Column, 0, WHITE);
		DrawText(Column, 1, WHITE);
	}
	for(int Column = 0; Column < COLUMNS; Column++)
	{
		EXPECT_EQ(m_vTexts[Column].m_Visibility, Column == 1 || Column == 2 ? 255 : 0) << Column;
		EXPECT_EQ(m_vTexts[COLUMNS + Column].m_Visibility, 0) << Column;
	}
}

TEST_F(CRasterizerTest, Line)
{
	m_Rasterizer.DrawLine({{vec2(2.5f, 2.5f), vec2(0.0f, 0.0f), WHITE}, {vec2(12.5f, 2.5f), vec2(0.0f, 0.0f), WHITE}});
	EXPECT_EQ(std::count(m_vPixels.begin(), m_vPixels.end(), WHITE), 10);
	EXPECT_EQ(Pixel(7, 2), WHITE);
}

TEST(RasterTexture, UpdateAlphaMatchesNewTexture)
{
	static constexpr int SIZE = 64;
	std::vector<uint8_t> vAlpha(SIZE * SIZE, 0);
	CRasterTexture Updated(vAlpha.data(), SIZE, SIZE);

	static constexpr int UPDATE_X = 13;
	static constexpr int UPDATE_Y = 21;
	static constexpr int UPDATE_WIDTH = 17;
	static constexpr int UPDATE_HEIGHT = 9;
	std::vector<uint8_t> vUpdate(UPDATE_WIDTH * UPDATE_HEIGHT);
	for(size_t i = 0; i < vUpdate.size(); i++)
		vUpdate[i] = i * 37;
	for(int y = 0; y < UPDATE_HEIGHT; y++)
		std::copy_n(&vUpdate[y * UPDATE_WIDTH], UPDATE_WIDTH, &vAlpha[(UPDATE_Y + y) * SIZE + UPDATE_X]);
	Updated.UpdateAlpha(vUpdate.data(), UPDATE_X, UPDATE_Y, UPDATE_WIDTH, UPDATE_HEIGHT);

	const CRasterTexture Expected(vAlpha.data(), SIZE, SIZE);
	ASSERT_EQ(Updated.NumLevels(), Expected.NumLevels());
	for(int Level = 0; Level < Expected.NumLevels(); Level++)
		EXPECT_EQ(Updated.Level(Level).m_vTexels, Expected.Level(Level).m_vTexels) << Level;
	EXPECT_FALSE(Updated.IsEmpty(0));
}

TEST(TaskPool, RunsEveryTaskOnce)
{
	CTaskPool Pool(4);
	EXPECT_EQ(Pool.NumThreads(), 4);
	for(int Run = 0; Run < 1000; Run++)
	{
		std::vector<std::atomic<int>> vCounts(Run % 13);
		Pool.Run(vCounts.size(), [&](int Thread, int Task) {
			EXPECT_LT(Thread, 4);
			vCounts[Task]++;
		});
		for(const std::atomic<int> &Count : vCounts)
			ASSERT_EQ(Count, 1);
	}
}
