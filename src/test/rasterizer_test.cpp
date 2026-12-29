#include <engine/client/backend/software/rasterizer.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <random>
#include <vector>

static constexpr uint32_t WHITE = 0xFFFFFFFF;
static constexpr uint32_t BLUE_STEP = 0xFF090000;

class CRasterizerTest : public ::testing::Test
{
public:
	static constexpr int WIDTH = 101;
	static constexpr int HEIGHT = 67;

	std::vector<uint16_t> m_vPixels = std::vector<uint16_t>(WIDTH * HEIGHT);
	CRasterizer m_Rasterizer;
	std::mt19937 m_Random{42};

	CRasterizerTest()
	{
		m_Rasterizer.SetTarget(m_vPixels.data(), WIDTH, WIDTH, HEIGHT);
	}

	uint16_t Pixel(int X, int Y) const { return m_vPixels[Y * WIDTH + X]; }

	float Random(float Min, float Max)
	{
		return std::uniform_real_distribution<float>(Min, Max)(m_Random);
	}

	void DrawRect(vec2 TopLeft, vec2 BottomRight, uint32_t Color, vec2 TexTopLeft = vec2(0.0f, 0.0f), vec2 TexBottomRight = vec2(1.0f, 1.0f))
	{
		const CRasterizer::CVertex aVertices[4] = {
			{TopLeft, TexTopLeft, Color},
			{vec2(BottomRight.x, TopLeft.y), vec2(TexBottomRight.x, TexTopLeft.y), Color},
			{BottomRight, TexBottomRight, Color},
			{vec2(TopLeft.x, BottomRight.y), vec2(TexTopLeft.x, TexBottomRight.y), Color}};
		m_Rasterizer.DrawQuad(aVertices);
	}
};

TEST_F(CRasterizerTest, SharedEdges)
{
	constexpr int COLUMNS = 9;
	constexpr int ROWS = 7;
	m_Rasterizer.SetBlend(CRasterizer::EBlend::ADDITIVE);
	for(int Run = 0; Run < 200; Run++)
	{
		vec2 aaPoints[ROWS + 1][COLUMNS + 1];
		for(int y = 0; y <= ROWS; y++)
		{
			for(int x = 0; x <= COLUMNS; x++)
			{
				vec2 &Point = aaPoints[y][x];
				Point = vec2(-20.0f + x * 16.0f, -20.0f + y * 16.0f);
				if(Run % 4 == 0)
					Point += vec2(std::round(Random(-3.0f, 3.0f)) + 0.5f, std::round(Random(-3.0f, 3.0f)) + 0.5f);
				else if(Run % 4 != 1)
					Point += vec2(Random(-3.9f, 3.9f), Random(-3.9f, 3.9f));
			}
		}
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0);
		for(int y = 0; y < ROWS; y++)
		{
			for(int x = 0; x < COLUMNS; x++)
			{
				CRasterizer::CVertex aVertices[4] = {
					{aaPoints[y][x], vec2(0.0f, 0.0f), BLUE_STEP},
					{aaPoints[y][x + 1], vec2(0.0f, 0.0f), BLUE_STEP},
					{aaPoints[y + 1][x + 1], vec2(0.0f, 0.0f), BLUE_STEP},
					{aaPoints[y + 1][x], vec2(0.0f, 0.0f), BLUE_STEP}};
				if(Run % 2 == 0)
				{
					m_Rasterizer.DrawQuad(aVertices);
				}
				else
				{
					m_Rasterizer.DrawTriangle({aVertices[2], aVertices[1], aVertices[3]});
					m_Rasterizer.DrawTriangle({aVertices[0], aVertices[1], aVertices[3]});
				}
			}
		}
		for(int y = 0; y < HEIGHT; y++)
			for(int x = 0; x < WIDTH; x++)
				ASSERT_EQ(Pixel(x, y), 1) << "Run=" << Run << " x=" << x << " y=" << y;
	}
}

static void ExpectBlended(uint16_t Result, uint32_t Color, float Alpha, uint16_t Background, float *pSumDifferences = nullptr)
{
	const int aMax[3] = {31, 63, 31};
	const int aShift[3] = {11, 5, 0};
	for(int Channel = 0; Channel < 3; Channel++)
	{
		const float Source = ((Color >> (Channel * 8)) & 255) / 255.0f * 31.0f;
		const float Destination = ((Background >> aShift[Channel]) & aMax[Channel]) * 31.0f / aMax[Channel];
		const float Difference = ((Result >> aShift[Channel]) & aMax[Channel]) * 31.0f / aMax[Channel] - (Source * Alpha + Destination * (1.0f - Alpha));
		ASSERT_LE(std::abs(Difference), 2.5f) << "Channel=" << Channel << " Color=" << std::hex << Color << " Alpha=" << Alpha << " Background=" << Background;
		if(pSumDifferences != nullptr)
			*pSumDifferences += Difference;
	}
}

TEST_F(CRasterizerTest, Blending)
{
	float SumDifferences = 0.0f;
	int NumDifferences = 0;
	for(int TextureAlpha = -1; TextureAlpha < 256; TextureAlpha += (TextureAlpha < 0 ? 1 : 15))
	{
		uint8_t aColorData[4] = {255, 255, 255, (uint8_t)TextureAlpha};
		const uint8_t aTextData[1] = {(uint8_t)TextureAlpha};
		const CRasterTexture ColorTexture(aColorData, 1, 1, false, 1);
		const CRasterTexture TextTexture(aTextData, 1, 1);
		for(uint32_t Alpha = 0; Alpha < 256; Alpha++)
		{
			for(const uint32_t RgbColor : {0x000000u, 0xFFFFFFu, 0xFF8000u, 0x123456u, (unsigned)(m_Random() & 0xFFFFFF)})
			{
				const uint32_t Color = RgbColor | (Alpha << 24);
				for(const uint16_t Background : {0x0000, 0xFFFF, 0x8410, 0xF800, 0x07E0, 0x001F, (int)(m_Random() & 0xFFFF)})
				{
					for(const CRasterTexture *pTexture : {&ColorTexture, &TextTexture})
					{
						std::fill_n(m_vPixels.begin(), 8, Background);
						m_Rasterizer.SetTexture(TextureAlpha < 0 ? nullptr : pTexture, true);
						DrawRect(vec2(0.0f, 0.0f), vec2(4.0f, 1.0f), Color);
						const float ExpectedAlpha = Alpha / 255.0f * (TextureAlpha < 0 ? 1.0f : TextureAlpha / 255.0f);
						for(int x = 0; x < 4; x++)
						{
							ExpectBlended(m_vPixels[x], Color, ExpectedAlpha, Background, &SumDifferences);
							NumDifferences += 3;
						}
						ASSERT_EQ(m_vPixels[4], Background);
						if(HasFatalFailure())
							return;
					}
				}
			}
		}
	}
	EXPECT_NEAR(SumDifferences / NumDifferences, 0.0f, 0.1f);
}

TEST_F(CRasterizerTest, Gradient)
{
	for(const uint32_t AlphaRight : {0u, 128u, 255u})
	{
		const uint32_t Left = 0xFF0000FF;
		const uint32_t Right = 0x00FFFF00 | (AlphaRight << 24);
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0x8410);
		m_Rasterizer.DrawQuad({{vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), Left},
			{vec2(WIDTH, 0.0f), vec2(0.0f, 0.0f), Right},
			{vec2(WIDTH, HEIGHT), vec2(0.0f, 0.0f), Right},
			{vec2(0.0f, HEIGHT), vec2(0.0f, 0.0f), Left}});
		for(int y = 0; y < HEIGHT; y++)
		{
			for(int x = 0; x < WIDTH; x++)
			{
				const float Amount = (x + 0.5f) / WIDTH;
				uint32_t Color = 0;
				for(int Channel = 0; Channel < 3; Channel++)
					Color |= (uint32_t)std::lround(((Left >> (Channel * 8)) & 255) * (1.0f - Amount) + ((Right >> (Channel * 8)) & 255) * Amount) << (Channel * 8);
				ExpectBlended(Pixel(x, y), Color, 1.0f - Amount + AlphaRight / 255.0f * Amount, 0x8410);
				if(HasFatalFailure())
					return;
			}
		}
	}
}

static CRasterTexture UniqueTexture(int Width, int Height, bool Layered)
{
	std::vector<uint8_t> vData;
	for(int i = 0; i < Width * Height; i++)
		vData.insert(vData.end(), {(uint8_t)(i / 1024 % 32 * 255 / 31), (uint8_t)(i / 32 % 32 * 255 / 31), (uint8_t)(i % 32 * 255 / 31), 255});
	return CRasterTexture(vData.data(), Width, Height, Layered, 1024);
}

static int TextureIndex(uint16_t Color)
{
	return (Color >> 11) * 1024 + ((Color >> 6) & 31) * 32 + (Color & 31);
}

TEST_F(CRasterizerTest, GradientDithering)
{
	const float Background = 16.0f;
	for(const bool Opaque : {false, true})
	{
		const uint32_t Left = Opaque ? 0xFF848484 : 0x00FFFFFF;
		const uint32_t Right = Opaque ? 0xFF949494 : 0x20FFFFFF;
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0x8410);
		m_Rasterizer.DrawQuad({{vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), Left},
			{vec2(WIDTH, 0.0f), vec2(0.0f, 0.0f), Right},
			{vec2(WIDTH, HEIGHT), vec2(0.0f, 0.0f), Right},
			{vec2(0.0f, HEIGHT), vec2(0.0f, 0.0f), Left}});
		for(int x = 0; x + 4 <= WIDTH; x += 4)
		{
			float Sum = 0.0f;
			for(int Offset = 0; Offset < 16; Offset++)
				Sum += Pixel(x + Offset % 4, Offset / 4) & 31;
			const float Amount = (x + 2.0f) / WIDTH;
			const float Expected = Opaque ? mix<float>(0x84, 0x94, Amount) / 255.0f * 31.0f : mix(Background, 31.0f, Amount * 0x20 / 255.0f);
			EXPECT_NEAR(Sum / 16.0f, Expected, 0.3f) << "Opaque=" << Opaque << " x=" << x;
		}
	}
}

TEST_F(CRasterizerTest, TextureOrientation)
{
	constexpr int SIZE = 8;
	const CRasterTexture Texture = UniqueTexture(SIZE, SIZE, false);
	m_Rasterizer.SetTexture(&Texture, false);
	const vec2 aCorners[4] = {vec2(0.0f, 0.0f), vec2(1.0f, 0.0f), vec2(1.0f, 1.0f), vec2(0.0f, 1.0f)};
	for(int Orientation = 0; Orientation < 8; Orientation++)
	{
		for(const float PixelsPerTexel : {0.9f, 1.0f, 1.3f, 5.0f})
		{
			const vec2 Position(Random(0.0f, 10.0f), Random(0.0f, 10.0f));
			CRasterizer::CVertex aVertices[4];
			for(int i = 0; i < 4; i++)
				aVertices[i] = {Position + aCorners[i] * SIZE * PixelsPerTexel, aCorners[(Orientation < 4 ? i + Orientation : 11 - i - Orientation) % 4], WHITE};
			std::fill(m_vPixels.begin(), m_vPixels.end(), 0xFFFF);
			m_Rasterizer.DrawQuad(aVertices);

			for(int y = 0; y < HEIGHT; y++)
			{
				for(int x = 0; x < WIDTH; x++)
				{
					const vec2 Relative = (vec2(x + 0.5f, y + 0.5f) - Position) / (SIZE * PixelsPerTexel);
					if(Relative.x < 0.0f || Relative.y < 0.0f || Relative.x >= 1.0f || Relative.y >= 1.0f)
					{
						ASSERT_EQ(Pixel(x, y), 0xFFFF);
						continue;
					}
					const vec2 Texel = (aVertices[0].m_Tex + (aVertices[1].m_Tex - aVertices[0].m_Tex) * Relative.x + (aVertices[3].m_Tex - aVertices[0].m_Tex) * Relative.y) * SIZE;
					const int Index = TextureIndex(Pixel(x, y));
					ASSERT_NEAR(Index % SIZE + 0.5f, Texel.x, 0.501f) << "Orientation=" << Orientation << " x=" << x << " y=" << y;
					ASSERT_NEAR(Index / SIZE + 0.5f, Texel.y, 0.501f) << "Orientation=" << Orientation << " x=" << x << " y=" << y;
				}
			}
		}
	}
}

TEST_F(CRasterizerTest, TextureBorders)
{
	constexpr int SIZE = 6;
	constexpr float TOLERANCE = 1.0f / 16 + 0.002f;
	const CRasterTexture Texture = UniqueTexture(SIZE, SIZE, false);
	for(int Run = 0; Run < 8; Run++)
	{
		const bool Clamp = (Run & 1) != 0;
		const float Angle = (Run & 2) != 0 ? 0.5f : 0.0f;
		const bool Fits = (Run & 4) != 0;
		const vec2 TopLeft = Fits ? vec2(1.0f, 1.0f) : vec2(20.0f, 10.0f);
		const vec2 Size = Fits ? vec2(WIDTH - 2, HEIGHT - 2) : vec2(24.0f, 18.0f);
		const auto &&TexturePosition = [&](vec2 Position) {
			return rotate(Position - TopLeft, Angle * 180.0f / pi) / Size;
		};

		m_Rasterizer.SetTexture(&Texture, Clamp);
		CRasterizer::CVertex aVertices[4];
		const vec2 aCorners[4] = {vec2(0.0f, 0.0f), vec2(WIDTH, 0.0f), vec2(WIDTH, HEIGHT), vec2(0.0f, HEIGHT)};
		for(int i = 0; i < 4; i++)
			aVertices[i] = {aCorners[i], TexturePosition(aCorners[i]), WHITE};
		m_Rasterizer.DrawQuad(aVertices);
		for(int y = 0; y < HEIGHT; y++)
		{
			for(int x = 0; x < WIDTH; x++)
			{
				vec2 Texel = TexturePosition(vec2(x + 0.5f, y + 0.5f)) * SIZE;
				const int Index = TextureIndex(Pixel(x, y));
				for(int Axis = 0; Axis < 2; Axis++)
				{
					const float Expected = Clamp ? std::clamp(Texel[Axis], 0.0f, SIZE - 0.001f) : Texel[Axis] - std::floor(Texel[Axis] / SIZE) * SIZE;
					const float Difference = std::abs((Axis == 0 ? Index % SIZE : Index / SIZE) + 0.5f - Expected);
					ASSERT_LE(Clamp ? Difference : std::min(Difference, SIZE - Difference), 0.5f + TOLERANCE) << "Run=" << Run << " x=" << x << " y=" << y;
				}
			}
		}
	}
}

TEST_F(CRasterizerTest, TextureLayers)
{
	static constexpr int LAYER_SIZE = 2;
	constexpr int SIZE = CRasterTexture::LAYERS_PER_AXIS * LAYER_SIZE;
	const CRasterTexture Texture = UniqueTexture(SIZE, SIZE, true);
	m_Rasterizer.SetTexture(&Texture, false);
	for(int Layer = 0; Layer < Texture.NumLayers(); Layer++)
	{
		m_Rasterizer.DrawQuad({
					      {vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), WHITE},
					      {vec2(LAYER_SIZE, 0.0f), vec2(1.0f, 0.0f), WHITE},
					      {vec2(LAYER_SIZE, LAYER_SIZE), vec2(1.0f, 1.0f), WHITE},
					      {vec2(0.0f, LAYER_SIZE), vec2(0.0f, 1.0f), WHITE},
				      },
			Layer);
		for(int y = 0; y < LAYER_SIZE; y++)
			for(int x = 0; x < LAYER_SIZE; x++)
				ASSERT_EQ(TextureIndex(Pixel(x, y)), (Layer / 16 * LAYER_SIZE + y) * SIZE + Layer % 16 * LAYER_SIZE + x);
	}
}

TEST_F(CRasterizerTest, TextureLayerSizes)
{
	static constexpr int MAX_SIZE = 256;
	const auto &&LayerColor = [](int Layer) -> uint32_t { return 0xFF000000 | (Layer % 16 * 17) | (Layer / 16 * 17) << 8 | (Layer % 2 * 255) << 16; };
	for(const ivec2 Size : {ivec2(1, 1), ivec2(1, 32), ivec2(7, 32), ivec2(24, 64), ivec2(100, 15), ivec2(16, 16), ivec2(48, 80), ivec2(608, 608), ivec2(304, 1024)})
	{
		std::vector<uint8_t> vData;
		for(int i = 0; i < Size.x * Size.y; i++)
		{
			const uint32_t Color = LayerColor(i / Size.x * 16 / Size.y * 16 + i % Size.x * 16 / Size.x);
			vData.insert(vData.end(), {(uint8_t)Color, (uint8_t)(Color >> 8), (uint8_t)(Color >> 16), 255});
		}
		const CRasterTexture Texture(vData.data(), Size.x, Size.y, true, MAX_SIZE);
		ASSERT_EQ(Texture.NumLayers(), 256);
		if(Size.x % 16 != 0 || Size.y % 16 != 0)
			continue;
		m_Rasterizer.SetTexture(&Texture, false);
		for(int Layer = 0; Layer < Texture.NumLayers(); Layer++)
		{
			for(const int DrawSize : {40, 16, 5, 2, 1})
			{
				const CRasterizer::CVertex aVertices[4] = {
					{vec2(0.0f, 0.0f), vec2(0.0f, 0.0f), WHITE},
					{vec2(DrawSize, 0.0f), vec2(1.0f, 0.0f), WHITE},
					{vec2(DrawSize, DrawSize), vec2(1.0f, 1.0f), WHITE},
					{vec2(0.0f, DrawSize), vec2(0.0f, 1.0f), WHITE}};
				m_Rasterizer.DrawQuad(aVertices, Layer);
				for(int y = 0; y < DrawSize; y++)
				{
					for(int x = 0; x < DrawSize; x++)
					{
						ExpectBlended(Pixel(x, y), LayerColor(Layer), 1.0f, 0);
						if(HasFatalFailure())
							FAIL() << "Size=" << Size.x << "x" << Size.y << " Layer=" << Layer << " DrawSize=" << DrawSize << " x=" << x << " y=" << y;
					}
				}
			}
		}
	}
}

TEST_F(CRasterizerTest, TextureLevels)
{
	std::vector<uint8_t> vData;
	for(int i = 0; i < 64 * 64; i++)
		vData.insert(vData.end(), {(uint8_t)(i % 2 * 255), (uint8_t)(i % 2 * 255), (uint8_t)(i % 2 * 255), 255});
	const CRasterTexture Texture(vData.data(), 64, 64, false, 64);
	ASSERT_EQ(Texture.NumLevels(), 7);
	m_Rasterizer.SetTexture(&Texture, false);
	for(const int Size : {64, 32, 16, 5, 1})
	{
		DrawRect(vec2(0.0f, 0.0f), vec2(Size, Size), WHITE);
		for(int x = 0; x < Size; x++)
			ASSERT_EQ(Pixel(x, 0), Size == 64 ? x % 2 * 0xFFFF : 0x8410);
	}
}

TEST_F(CRasterizerTest, Glyphs)
{
	static constexpr int TEXTURE_WIDTH = 64;
	static constexpr int TEXTURE_HEIGHT = 32;
	std::vector<uint8_t> avData[2];
	for(std::vector<uint8_t> &vData : avData)
	{
		vData.resize(TEXTURE_WIDTH * TEXTURE_HEIGHT);
		for(uint8_t &Value : vData)
			Value = std::clamp(Random(-255.0f, 510.0f), 0.0f, 255.0f);
	}
	const CRasterTexture Text(avData[0].data(), TEXTURE_WIDTH, TEXTURE_HEIGHT);
	const CRasterTexture Outline(avData[1].data(), TEXTURE_WIDTH, TEXTURE_HEIGHT);

	std::vector<uint16_t> vBackground(m_vPixels.size());
	for(uint16_t &Color : vBackground)
		Color = m_Random();
	for(int Run = 0; Run < 200; Run++)
	{
		const ivec2 Size(1 + m_Random() % 20, 1 + m_Random() % 20);
		const ivec2 TexPos(m_Random() % (TEXTURE_WIDTH - Size.x + 1), m_Random() % (TEXTURE_HEIGHT - Size.y + 1));
		const ivec2 Pos((int)(m_Random() % (WIDTH + 40)) - 20, (int)(m_Random() % (HEIGHT + 40)) - 20);
		const uint32_t TextColor = (m_Random() & 0xFFFFFF) | (std::clamp<uint32_t>(m_Random() % 512, 128, 383) - 128) << 24;
		const uint32_t OutlineColor = (m_Random() & 0xFFFFFF) | (m_Random() % (Run % 2 == 0 ? 256 : 10)) << 24;
		m_Rasterizer.SetClip(10, 5, 70, 50);

		m_vPixels = vBackground;
		for(const auto &[pTexture, Color] : {std::pair(&Outline, OutlineColor), std::pair(&Text, TextColor)})
		{
			m_Rasterizer.SetTexture(pTexture, true);
			const vec2 TexSize(TEXTURE_WIDTH, TEXTURE_HEIGHT);
			DrawRect(vec2(Pos.x, Pos.y), vec2(Pos.x + Size.x, Pos.y + Size.y), Color, vec2(TexPos.x, TexPos.y) / TexSize, vec2(TexPos.x + Size.x, TexPos.y + Size.y) / TexSize);
		}
		const std::vector<uint16_t> vExpected = m_vPixels;

		m_vPixels = vBackground;
		m_Rasterizer.BeginGlyphs(Text, Outline);
		m_Rasterizer.SetGlyphColors(TextColor, OutlineColor);
		m_Rasterizer.DrawGlyph(Pos, TexPos, Size);
		ASSERT_EQ(m_vPixels, vExpected);
	}
}

TEST_F(CRasterizerTest, Clip)
{
	m_Rasterizer.SetClip(10, 20, 30, 5);
	const auto &&ExpectClipped = [this]() {
		for(int y = 0; y < HEIGHT; y++)
			for(int x = 0; x < WIDTH; x++)
				ASSERT_EQ(Pixel(x, y) != 0, x >= 10 && x < 40 && y >= 20 && y < 25) << "x=" << x << " y=" << y;
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0);
	};
	DrawRect(vec2(-1e6f, -1e6f), vec2(1e6f, 1e6f), WHITE);
	ExpectClipped();
	m_Rasterizer.DrawTriangle({{vec2(-1e5f, -1e5f), vec2(0.0f, 0.0f), WHITE}, {vec2(1e5f, -1e4f), vec2(0.0f, 0.0f), WHITE}, {vec2(100.0f, 1e6f), vec2(0.0f, 0.0f), WHITE}});
	ExpectClipped();
	for(int y = 0; y < HEIGHT; y++)
		m_Rasterizer.DrawLine({{vec2(-1e5f, y + 0.5f), vec2(0.0f, 0.0f), WHITE}, {vec2(1e5f, y + 0.5f), vec2(0.0f, 0.0f), WHITE}});
	ExpectClipped();
}

TEST_F(CRasterizerTest, Clear)
{
	for(const uint32_t Alpha : {0xFF000000, 0x80000000})
	{
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0x1234);
		m_Rasterizer.Clear(ColorRGBA(1.0f, 1.0f, 1.0f));
		DrawRect(vec2(0.0f, 10.0f), vec2(WIDTH, 20.0f), Alpha);
		DrawRect(vec2(30.0f, 30.0f), vec2(40.0f, 40.0f), Alpha);
		m_Rasterizer.Finish();
		for(int y = 0; y < HEIGHT; y++)
		{
			for(int x = 0; x < WIDTH; x++)
			{
				const bool Drawn = (y >= 10 && y < 20) || (x >= 30 && x < 40 && y >= 30 && y < 40);
				if(!Drawn)
					ASSERT_EQ(Pixel(x, y), 0xFFFF) << "x=" << x << " y=" << y;
				else if(Alpha == 0xFF000000)
					ASSERT_EQ(Pixel(x, y), 0) << "x=" << x << " y=" << y;
				else
					ASSERT_NEAR(Pixel(x, y) & 31, 15, 1) << "x=" << x << " y=" << y;
			}
		}
	}
}

TEST_F(CRasterizerTest, ExtremeValues)
{
	const float aValues[] = {0.0f, 0.5f, 1.0f, 50.0f, 1e-30f, 1e10f, 1e30f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
	const auto &&Value = [&]() { return aValues[m_Random() % std::size(aValues)] * (m_Random() % 2 == 0 ? 1.0f : -1.0f); };
	const auto &&Vertex = [&]() -> CRasterizer::CVertex { return {vec2(Value(), Value()), vec2(Value(), Value()), (uint32_t)m_Random()}; };
	const CRasterTexture Texture = UniqueTexture(6, 6, false);
	for(int Run = 0; Run < 10000; Run++)
	{
		m_Rasterizer.SetTexture(Run % 3 == 0 ? nullptr : &Texture, Run % 3 == 1);
		m_Rasterizer.DrawTriangle({Vertex(), Vertex(), Vertex()});
		m_Rasterizer.DrawQuad({Vertex(), Vertex(), Vertex(), Vertex()});
		m_Rasterizer.DrawLine({Vertex(), Vertex()});
	}
}

class CRasterizerTilesTest : public CRasterizerTest
{
public:
	static constexpr int TEXTURE_SIZE = 8;

	static vec2 TexCoord(int Orientation, int Corner)
	{
		const vec2 aCorners[4] = {vec2(0.0f, 0.0f), vec2(1.0f, 0.0f), vec2(1.0f, 1.0f), vec2(0.0f, 1.0f)};
		return aCorners[(Orientation < 4 ? Corner + Orientation : 11 - Corner - Orientation) % 4];
	}

	static int PackedOrientation(int Orientation)
	{
		const vec2 First = TexCoord(Orientation, 0);
		const vec2 Second = TexCoord(Orientation, 1);
		return CRasterizer::TileOrientation((int)First.x | ((int)First.y << 1) | ((int)Second.x << 2) | ((int)Second.y << 3));
	}

	static CRasterTexture Texture()
	{
		constexpr int SIZE = TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS;
		std::vector<uint8_t> vData;
		std::mt19937 Random{7};
		for(int i = 0; i < SIZE * SIZE; i++)
		{
			const int Tile = i / SIZE / TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS + i % SIZE / TEXTURE_SIZE;
			constexpr uint8_t aAlphas[4] = {255, 255, 128, 0};
			const uint8_t Alpha = Tile % 4 == 3 ? aAlphas[Random() % 4] : aAlphas[Tile % 4 + 1];
			vData.insert(vData.end(), {(uint8_t)Random(), (uint8_t)Random(), (uint8_t)Random(), Alpha});
		}
		return CRasterTexture(vData.data(), SIZE, SIZE, true, 1024);
	}
};

TEST_F(CRasterizerTilesTest, Orientations)
{
	const CRasterTexture Tiles = Texture();
	m_Rasterizer.SetTexture(&Tiles, false);
	const vec2 Offset(0.5f, 0.25f);
	constexpr int COLUMNS = WIDTH / TEXTURE_SIZE + 2;
	constexpr int ROWS = HEIGHT / TEXTURE_SIZE + 2;
	const auto &&TileIndex = [](int X, int Y) { return (Y * COLUMNS + X) % 256; };
	for(int Orientation = 0; Orientation < 8; Orientation++)
	{
		m_Rasterizer.SetClip(Orientation, 2 * Orientation, WIDTH - 5 * Orientation, HEIGHT - 3 * Orientation);
		std::fill(m_vPixels.begin(), m_vPixels.end(), 0x8410);
		for(int y = 0; y < ROWS; y++)
		{
			for(int x = 0; x < COLUMNS; x++)
			{
				const vec2 TopLeft = (vec2(x, y) - Offset) * TEXTURE_SIZE;
				m_Rasterizer.DrawQuad({
							      {TopLeft, TexCoord(Orientation, 0), WHITE},
							      {TopLeft + vec2(TEXTURE_SIZE, 0.0f), TexCoord(Orientation, 1), WHITE},
							      {TopLeft + vec2(TEXTURE_SIZE, TEXTURE_SIZE), TexCoord(Orientation, 2), WHITE},
							      {TopLeft + vec2(0.0f, TEXTURE_SIZE), TexCoord(Orientation, 3), WHITE},
						      },
					TileIndex(x, y));
			}
		}
		const std::vector<uint16_t> vExpected = m_vPixels;

		std::fill(m_vPixels.begin(), m_vPixels.end(), 0x8410);
		ASSERT_TRUE(m_Rasterizer.BeginTiles(Offset, vec2(TEXTURE_SIZE, TEXTURE_SIZE), WHITE, ivec2(0, 0), ivec2(COLUMNS - 1, ROWS - 1)));
		for(int y = 0; y < ROWS; y++)
			for(int x = 0; x < COLUMNS; x++)
				m_Rasterizer.DrawTile(x, y, PackedOrientation(Orientation), TileIndex(x, y));
		for(int y = 0; y < HEIGHT; y++)
			for(int x = 0; x < WIDTH; x++)
				ASSERT_EQ(Pixel(x, y), vExpected[y * WIDTH + x]) << "Orientation=" << Orientation << " x=" << x << " y=" << y;
	}
}

TEST_F(CRasterizerTilesTest, Sizes)
{
	std::vector<uint8_t> vData(TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS * TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS * 4, 255);
	const CRasterTexture Tiles(vData.data(), TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS, TEXTURE_SIZE * CRasterTexture::LAYERS_PER_AXIS, true, 1024);
	m_Rasterizer.SetTexture(&Tiles, false);
	static constexpr uint32_t HALF_WHITE = 0x80FFFFFF;
	for(const vec2 Size : {vec2(0.4f, 0.7f), vec2(1.5f, 2.5f), vec2(16.5f, 16.5f), vec2(20.6f, 20.7f), vec2(61.9f, 62.1f), vec2(80.0f, 63.0f), vec2(300.0f, 200.0f)})
	{
		for(int Run = 0; Run < 20; Run++)
		{
			const vec2 Offset(Random(0.0f, 100.0f), Random(0.0f, 100.0f));
			const ivec2 First(std::floor(Offset.x), std::floor(Offset.y));
			const ivec2 Last(std::floor(Offset.x + WIDTH / Size.x), std::floor(Offset.y + HEIGHT / Size.y));
			std::fill(m_vPixels.begin(), m_vPixels.end(), 0);
			ASSERT_TRUE(m_Rasterizer.BeginTiles(Offset, Size, HALF_WHITE, First, Last));
			for(int y = First.y; y <= Last.y; y++)
				for(int x = First.x; x <= Last.x; x++)
					m_Rasterizer.DrawTile(x, y, Run % 8, Run);
			for(int y = 0; y < HEIGHT; y++)
				for(int x = 0; x < WIDTH; x++)
					ASSERT_NEAR(Pixel(x, y) & 31, 16, 1) << "Size=" << Size.x << " Offset=" << Offset.x << "," << Offset.y << " x=" << x << " y=" << y;
		}
	}
}

TEST_F(CRasterizerTilesTest, ImprecisePositions)
{
	const CRasterTexture Tiles = Texture();
	m_Rasterizer.SetTexture(&Tiles, false);
	for(const float Position : {0.0f, 1e4f, 1e6f, 2e7f, 6e8f})
	{
		for(const float Size : {1.0f, 20.0f, 32.0f, 62.0f})
		{
			const vec2 Offset(Position, -Position);
			const ivec2 First(Offset.x, Offset.y);
			const ivec2 Last(First.x + 100, First.y + 100);
			ASSERT_TRUE(m_Rasterizer.BeginTiles(Offset, vec2(Size, Size), WHITE, First, Last));
			for(int y = First.y; y <= Last.y; y++)
				for(int x = First.x; x <= Last.x; x++)
					m_Rasterizer.DrawTile(x, y, 0, 0);
		}
	}
}

TEST_F(CRasterizerTilesTest, Repeated)
{
	const CRasterTexture Tiles = Texture();
	m_Rasterizer.SetTexture(&Tiles, false);
	const vec2 Offset(100.3f, 200.6f);
	for(const float Size : {0.03f, 0.4f, 1.0f, 3.7f, 20.0f, 100.0f})
	{
		const ivec2 First(std::floor(Offset.x), std::floor(Offset.y));
		const ivec2 Last(std::ceil(Offset.x + WIDTH / Size), std::ceil(Offset.y + HEIGHT / Size));
		std::vector<uint16_t> avPixels[2];
		for(const bool Single : {false, true})
		{
			std::fill(m_vPixels.begin(), m_vPixels.end(), 0x8410);
			ASSERT_TRUE(m_Rasterizer.BeginTiles(Offset, vec2(Size, Size), WHITE, First, Last));
			const ivec2 FirstDrawn = First + ivec2(1, 0);
			const ivec2 LastDrawn = Last - ivec2(0, 2);
			if(Single)
			{
				for(int y = FirstDrawn.y; y <= LastDrawn.y; y++)
					for(int x = FirstDrawn.x; x <= LastDrawn.x; x++)
						m_Rasterizer.DrawTile(x, y, 3, 3);
			}
			else
			{
				m_Rasterizer.DrawTiles(FirstDrawn, LastDrawn, 3, 3);
			}
			avPixels[Single ? 1 : 0] = m_vPixels;
		}
		ASSERT_EQ(avPixels[0], avPixels[1]) << "Size=" << Size;
	}
}

TEST_F(CRasterizerTilesTest, Colors)
{
	std::vector<uint8_t> vData(CRasterTexture::LAYERS_PER_AXIS * CRasterTexture::LAYERS_PER_AXIS * 4, 255);
	const CRasterTexture Tiles(vData.data(), CRasterTexture::LAYERS_PER_AXIS, CRasterTexture::LAYERS_PER_AXIS, true, 1024);
	m_Rasterizer.SetTexture(&Tiles, false);
	for(int Color = 0; Color < 256; Color++)
	{
		ASSERT_TRUE(m_Rasterizer.BeginTiles(vec2(0.0f, 0.0f), vec2(20.0f, 20.0f), 0xFF000000 | (Color << 16), ivec2(0, 0), ivec2(4, 2)));
		for(int i = 0; i < 15; i++)
			m_Rasterizer.DrawTile(i % 5, i / 5, 0, i);
		for(int y = 0; y < 60; y++)
			for(int x = 0; x < 100; x++)
				ASSERT_EQ(Pixel(x, y), (Color * 31 + 127) / 255) << "x=" << x << " y=" << y;
	}
	EXPECT_FALSE(m_Rasterizer.BeginTiles(vec2(0.0f, 0.0f), vec2(20.0f, 20.0f), 0x00FFFFFF, ivec2(0, 0), ivec2(4, 2)));
}
