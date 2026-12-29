#include "backend_software.h"

#include <base/dbg.h>
#include <base/log.h>
#include <base/math.h>
#include <base/mem.h>
#include <base/str.h>

#include <engine/client/backend_sdl.h>
#include <engine/shared/config.h>

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_surface.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>

static constexpr int PALETTE_RED = 6;
static constexpr int PALETTE_GREEN = 7;
static constexpr int PALETTE_BLUE = 6;

static constexpr float TILE_SIZE = 32.0f;
static constexpr float MAX_TILE_POSITION = 1e6f;

static uint32_t PackColor(const ColorRGBA &Color)
{
	const auto &&Channel = [](float Value) { return (uint32_t)round_to_int(std::clamp(Value, 0.0f, 1.0f) * 255.0f); };
	return Channel(Color.r) | (Channel(Color.g) << 8) | (Channel(Color.b) << 16) | (Channel(Color.a) << 24);
}

static ColorRGBA UnpackColor(uint16_t Pixel)
{
	return ColorRGBA((Pixel >> 11) / 31.0f, ((Pixel >> 5) & 63) / 63.0f, (Pixel & 31) / 31.0f, 1.0f);
}

size_t CCommandProcessorFragment_Software::CTexture::MemoryUsage() const
{
	return (m_pImage != nullptr ? m_pImage->MemoryUsage() : 0) + (m_pLayers != nullptr ? m_pLayers->MemoryUsage() : 0);
}

CCommandProcessorFragment_Software::CTexture &CCommandProcessorFragment_Software::Texture(int Slot)
{
	if((size_t)Slot >= m_vTextures.size())
		m_vTextures.resize(Slot + 1);
	return m_vTextures[Slot];
}

void CCommandProcessorFragment_Software::SetTexture(int Slot, CTexture &&NewTexture)
{
	CTexture &OldTexture = Texture(Slot);
	if(OldTexture.m_pLayers != nullptr)
		m_Rasterizer.ClearTiles();
	*m_pTextureMemoryUsage += (uint64_t)NewTexture.MemoryUsage() - OldTexture.MemoryUsage();
	OldTexture = std::move(NewTexture);
}

void CCommandProcessorFragment_Software::UpdateTarget()
{
	m_MaxTextureSize = 128;
	while(m_MaxTextureSize * 2 < m_ViewportHeight)
		m_MaxTextureSize *= 2;

	m_pSurface = SDL_GetWindowSurface(m_pWindow);
	if(m_pSurface == nullptr)
	{
		log_error("gfx", "Unable to get surface of window: %s", SDL_GetError());
		m_Width = 0;
		m_Height = 0;
		m_Rasterizer.SetTarget(nullptr, 0, 0, 0);
		return;
	}

	if(m_pSurface->format == SDL_PIXELFORMAT_RGB565)
	{
		m_vPixels = std::vector<uint16_t>();
		m_pPixels = static_cast<uint16_t *>(m_pSurface->pixels);
		m_Stride = m_pSurface->pitch / sizeof(uint16_t);
	}
	else
	{
		m_vPixels.assign((size_t)m_pSurface->w * m_pSurface->h, 0);
		m_pPixels = m_vPixels.data();
		m_Stride = m_pSurface->w;
	}
	if(m_pSurface->format == SDL_PIXELFORMAT_INDEX8)
	{
		SDL_Palette *pPalette = SDL_GetSurfacePalette(m_pSurface);
		if(pPalette == nullptr)
			pPalette = SDL_CreateSurfacePalette(m_pSurface);
		SDL_Color aColors[PALETTE_RED * PALETTE_GREEN * PALETTE_BLUE];
		SDL_Color *pColor = aColors;
		for(int Red = 0; Red < PALETTE_RED; Red++)
			for(int Green = 0; Green < PALETTE_GREEN; Green++)
				for(int Blue = 0; Blue < PALETTE_BLUE; Blue++)
					*pColor++ = {(Uint8)(Red * 255 / (PALETTE_RED - 1)), (Uint8)(Green * 255 / (PALETTE_GREEN - 1)), (Uint8)(Blue * 255 / (PALETTE_BLUE - 1)), 255};
		SDL_SetPaletteColors(pPalette, aColors, 0, std::size(aColors));
	}

	m_Width = std::clamp(m_pSurface->w - m_ViewportX, 0, m_ViewportWidth);
	m_Height = std::clamp(m_pSurface->h - m_ViewportY, 0, m_ViewportHeight);
	m_pPixels += (ptrdiff_t)m_ViewportY * m_Stride + m_ViewportX;
	m_Rasterizer.SetTarget(m_pPixels, m_Stride, m_Width, m_Height);
}

bool CCommandProcessorFragment_Software::SetState(const CCommandBuffer::SState &State, bool Layered)
{
	switch(State.m_BlendMode)
	{
	case EBlendMode::NONE:
		m_Rasterizer.SetBlend(CRasterizer::EBlend::NONE);
		break;
	case EBlendMode::ALPHA:
		m_Rasterizer.SetBlend(CRasterizer::EBlend::ALPHA);
		break;
	case EBlendMode::ADDITIVE:
		m_Rasterizer.SetBlend(CRasterizer::EBlend::ADDITIVE);
		break;
	}

	if(State.m_ClipEnable)
		m_Rasterizer.SetClip(State.m_ClipX, m_ViewportHeight - State.m_ClipY - State.m_ClipH, State.m_ClipW, State.m_ClipH);
	else
		m_Rasterizer.ResetClip();

	const CRasterTexture *pTexture = nullptr;
	if(State.m_Texture >= 0)
	{
		const CTexture &StateTexture = Texture(State.m_Texture);
		pTexture = Layered ? StateTexture.m_pLayers.get() : StateTexture.m_pImage.get();
		if(pTexture == nullptr)
			return false;
	}
	m_Rasterizer.SetTexture(pTexture, State.m_WrapMode == EWrapMode::CLAMP);
	return true;
}

vec2 CCommandProcessorFragment_Software::Scale(const CCommandBuffer::SState &State) const
{
	return vec2(m_ViewportWidth, m_ViewportHeight) / (State.m_ScreenBR - State.m_ScreenTL);
}

static float LayerIndex(const vec2 &TexCoord)
{
	return 0.0f;
}

static float LayerIndex(const GL_STexCoord3D &TexCoord)
{
	return TexCoord.w;
}

template<typename TCommand>
void CCommandProcessorFragment_Software::Render(const TCommand *pCommand, bool Layered)
{
	if(!SetState(pCommand->m_State, Layered))
		return;

	const vec2 TopLeft = pCommand->m_State.m_ScreenTL;
	const vec2 PixelScale = Scale(pCommand->m_State);
	const auto *pVertices = pCommand->m_pVertices;
	const auto &&Vertex = [&](int Index) -> CRasterizer::CVertex {
		const auto &Source = pVertices[Index];
		return {
			vec2((Source.m_Pos.x - TopLeft.x) * PixelScale.x, (Source.m_Pos.y - TopLeft.y) * PixelScale.y),
			vec2(Source.m_Tex.u, Source.m_Tex.v),
			Source.m_Color.r | ((uint32_t)Source.m_Color.g << 8) | ((uint32_t)Source.m_Color.b << 16) | ((uint32_t)Source.m_Color.a << 24)};
	};

	switch(pCommand->m_PrimType)
	{
	case EPrimitiveType::QUADS:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 4)
			m_Rasterizer.DrawQuad({Vertex(0), Vertex(1), Vertex(2), Vertex(3)}, LayerIndex(pVertices[0].m_Tex));
		break;
	case EPrimitiveType::TRIANGLES:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 3)
		{
			if(i + 1 < pCommand->m_PrimCount && mem_comp(&pVertices[0], &pVertices[3], sizeof(*pVertices)) == 0 && mem_comp(&pVertices[2], &pVertices[4], sizeof(*pVertices)) == 0)
			{
				m_Rasterizer.DrawQuad({Vertex(0), Vertex(1), Vertex(2), Vertex(5)}, LayerIndex(pVertices[0].m_Tex));
				i++;
				pVertices += 3;
			}
			else
			{
				m_Rasterizer.DrawTriangle({Vertex(0), Vertex(1), Vertex(2)}, LayerIndex(pVertices[0].m_Tex));
			}
		}
		break;
	case EPrimitiveType::LINES:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 2)
			m_Rasterizer.DrawLine({Vertex(0), Vertex(1)});
		break;
	}
}

void CCommandProcessorFragment_Software::ShowIndexed()
{
	class CTables
	{
	public:
		uint8_t m_aaRed[4][32];
		uint8_t m_aaGreen[4][64];
		uint8_t m_aaBlue[4][32];

		constexpr CTables() :
			m_aaRed{}, m_aaGreen{}, m_aaBlue{}
		{
			for(int Threshold = 0; Threshold < 4; Threshold++)
			{
				const auto &&Quantize = [Threshold](int Value, int Max, int NumColors) {
					return (Value * (NumColors - 1) * 8 + (Threshold * 2 + 1) * Max) / (Max * 8);
				};
				for(int Value = 0; Value < 32; Value++)
				{
					m_aaRed[Threshold][Value] = Quantize(Value, 31, PALETTE_RED) * PALETTE_GREEN * PALETTE_BLUE;
					m_aaBlue[Threshold][Value] = Quantize(Value, 31, PALETTE_BLUE);
				}
				for(int Value = 0; Value < 64; Value++)
					m_aaGreen[Threshold][Value] = Quantize(Value, 63, PALETTE_GREEN) * PALETTE_BLUE;
			}
		}
	};
	static constexpr CTables TABLES;
	static constexpr int THRESHOLDS[2][2] = {{0, 2}, {3, 1}};

	for(int y = 0; y < m_pSurface->h; y++)
	{
		const uint16_t *pSrc = &m_vPixels[(size_t)y * m_Stride];
		uint8_t *pDst = static_cast<uint8_t *>(m_pSurface->pixels) + (ptrdiff_t)y * m_pSurface->pitch;
		for(int x = 0; x < m_pSurface->w; x++)
		{
			const int Threshold = THRESHOLDS[y & 1][x & 1];
			const uint16_t Pixel = *pSrc++;
			*pDst++ = TABLES.m_aaRed[Threshold][Pixel >> 11] + TABLES.m_aaGreen[Threshold][(Pixel >> 5) & 63] + TABLES.m_aaBlue[Threshold][Pixel & 31];
		}
	}
}

void CCommandProcessorFragment_Software::ReadImage(uint8_t *pData)
{
	m_Rasterizer.Finish();
	for(int y = 0; y < m_ViewportHeight; y++)
	{
		for(int x = 0; x < m_ViewportWidth; x++)
		{
			const uint16_t Pixel = x < m_Width && y < m_Height ? m_pPixels[(ptrdiff_t)y * m_Stride + x] : 0;
			*pData++ = (Pixel >> 11) * 255 / 31;
			*pData++ = ((Pixel >> 5) & 63) * 255 / 63;
			*pData++ = (Pixel & 31) * 255 / 31;
			*pData++ = 255;
		}
	}
}

bool CCommandProcessorFragment_Software::GetPresentedImageData(uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vDstData)
{
	Width = m_ViewportWidth;
	Height = m_ViewportHeight;
	Format = CImageInfo::FORMAT_RGBA;
	vDstData.resize((size_t)Width * Height * 4);
	ReadImage(vDstData.data());
	return true;
}

void CCommandProcessorFragment_Software::Cmd_Init(const SCommand_Init *pCommand)
{
	m_pWindow = pCommand->m_pWindow;
	m_ViewportWidth = pCommand->m_Width;
	m_ViewportHeight = pCommand->m_Height;
	m_pTextureMemoryUsage = pCommand->m_pTextureMemoryUsage;

	*pCommand->m_pCapabilities = {};
	pCommand->m_pCapabilities->m_MipMapping = true;
	pCommand->m_pCapabilities->m_NPOTTextures = true;
	pCommand->m_pCapabilities->m_2DArrayTextures = true;
	pCommand->m_pCapabilities->m_TileBuffering = true;
	pCommand->m_pCapabilities->m_TextBuffering = true;

	str_copy(pCommand->m_pVendorString, "DDNet", GPU_INFO_STRING_SIZE);
	str_copy(pCommand->m_pVersionString, "RGB565", GPU_INFO_STRING_SIZE);
	str_copy(pCommand->m_pRendererString, "Software", GPU_INFO_STRING_SIZE);

	*pCommand->m_pReadPresentedImageDataFunc = [this](uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vDstData) {
		return GetPresentedImageData(Width, Height, Format, vDstData);
	};

	UpdateTarget();
	if(m_pSurface == nullptr)
	{
		*pCommand->m_pInitError = -1;
		return;
	}
	SDL_SetWindowSurfaceVSync(m_pWindow, g_Config.m_GfxVsync);
	log_info("gfx", "Pixel format of the screen: %s", SDL_GetPixelFormatName(m_pSurface->format));
}

void CCommandProcessorFragment_Software::Cmd_Texture_Create(const CCommandBuffer::SCommand_Texture_Create *pCommand)
{
	const bool Layered = (pCommand->m_Flags & (TextureFlag::TO_2D_ARRAY_TEXTURE | TextureFlag::TO_3D_TEXTURE)) != 0;
	const int MaxTextureSize = (pCommand->m_Flags & TextureFlag::SPRITE) != 0 ? m_MaxTextureSize / 4 : m_MaxTextureSize;
	CTexture NewTexture;
	if((pCommand->m_Flags & TextureFlag::NO_2D_TEXTURE) == 0)
	{
		if(Layered)
		{
			std::vector<uint8_t> vData(pCommand->m_pData, pCommand->m_pData + pCommand->m_Width * pCommand->m_Height * 4);
			NewTexture.m_pImage = std::make_unique<CRasterTexture>(vData.data(), pCommand->m_Width, pCommand->m_Height, false, MaxTextureSize);
		}
		else
		{
			NewTexture.m_pImage = std::make_unique<CRasterTexture>(pCommand->m_pData, pCommand->m_Width, pCommand->m_Height, false, MaxTextureSize);
		}
	}
	if(Layered)
		NewTexture.m_pLayers = std::make_unique<CRasterTexture>(pCommand->m_pData, pCommand->m_Width, pCommand->m_Height, true, MaxTextureSize);
	free(pCommand->m_pData);
	SetTexture(pCommand->m_Slot, std::move(NewTexture));
}

void CCommandProcessorFragment_Software::Cmd_TextTextures_Create(const CCommandBuffer::SCommand_TextTextures_Create *pCommand)
{
	for(const auto &[Slot, pData] : {std::pair(pCommand->m_Slot, pCommand->m_pTextData), std::pair(pCommand->m_SlotOutline, pCommand->m_pTextOutlineData)})
	{
		CTexture NewTexture;
		NewTexture.m_pImage = std::make_unique<CRasterTexture>(pData, pCommand->m_Width, pCommand->m_Height);
		free(pData);
		SetTexture(Slot, std::move(NewTexture));
	}
}

void CCommandProcessorFragment_Software::Cmd_TextTexture_Update(const CCommandBuffer::SCommand_TextTexture_Update *pCommand)
{
	Texture(pCommand->m_Slot).m_pImage->UpdateText(pCommand->m_pData, pCommand->m_X, pCommand->m_Y, pCommand->m_Width, pCommand->m_Height);
	free(pCommand->m_pData);
}

template<typename TCommand>
void CCommandProcessorFragment_Software::Cmd_CreateBufferObject(const TCommand *pCommand)
{
	if((size_t)pCommand->m_BufferIndex >= m_vBufferObjects.size())
		m_vBufferObjects.resize(pCommand->m_BufferIndex + 1);
	std::vector<uint8_t> &vBuffer = m_vBufferObjects[pCommand->m_BufferIndex];
	const uint8_t *pData = static_cast<const uint8_t *>(pCommand->m_pUploadData);
	if(pData != nullptr)
		vBuffer.assign(pData, pData + pCommand->m_DataSize);
	else
		vBuffer.assign(pCommand->m_DataSize, 0);
	if(pCommand->m_DeletePointer)
		free(pCommand->m_pUploadData);
}

void CCommandProcessorFragment_Software::Cmd_UpdateBufferObject(const CCommandBuffer::SCommand_UpdateBufferObject *pCommand)
{
	const size_t Offset = reinterpret_cast<uintptr_t>(pCommand->m_pOffset);
	std::vector<uint8_t> &vBuffer = m_vBufferObjects[pCommand->m_BufferIndex];
	dbg_assert(Offset + pCommand->m_DataSize <= vBuffer.size(), "Invalid part of buffer");
	mem_copy(&vBuffer[Offset], pCommand->m_pUploadData, pCommand->m_DataSize);
	if(pCommand->m_DeletePointer)
		free(pCommand->m_pUploadData);
}

void CCommandProcessorFragment_Software::Cmd_CreateBufferContainer(const CCommandBuffer::SCommand_CreateBufferContainer *pCommand)
{
	if((size_t)pCommand->m_BufferContainerIndex >= m_vTileBuffers.size())
	{
		m_vTileBuffers.resize(pCommand->m_BufferContainerIndex + 1);
		m_vTextBufferObjects.resize(pCommand->m_BufferContainerIndex + 1);
	}
	const bool IsText = pCommand->m_Stride == sizeof(CTextVertex);
	m_vTextBufferObjects[pCommand->m_BufferContainerIndex] = IsText ? pCommand->m_VertBufferBindingIndex : -1;
	if(IsText)
		return;

	CTileBuffer &Buffer = m_vTileBuffers[pCommand->m_BufferContainerIndex];
	std::vector<uint8_t> &vObject = m_vBufferObjects[pCommand->m_VertBufferBindingIndex];
	if(pCommand->m_Stride == sizeof(STileVertex))
	{
		const STileVertex *pVertex = reinterpret_cast<const STileVertex *>(vObject.data());
		Buffer.m_vTiles.resize(vObject.size() / (NUM_VERTICES_PER_TILE * sizeof(STileVertex)));
		for(CTile &Tile : Buffer.m_vTiles)
		{
			Tile = {pVertex->m_X, CRasterizer::TileOrientation(pVertex->m_TexCoords), pVertex->m_Index};
			pVertex += NUM_VERTICES_PER_TILE;
		}
	}
	else
	{
		const bool Textured = pCommand->m_AttrCount > 1;
		const size_t VertexSize = sizeof(vec2) + (Textured ? sizeof(ubvec4) : 0);
		const uint8_t *pVertex = vObject.data();
		Buffer.m_vBorderTiles.resize(vObject.size() / (4 * VertexSize));
		for(CBorderTile &Tile : Buffer.m_vBorderTiles)
		{
			vec2 Position;
			mem_copy(&Position, pVertex, sizeof(Position));
			ubvec4 TexTopLeft(0, 0, 0, 0);
			ubvec4 TexTopRight(0, 0, 0, 0);
			if(Textured)
			{
				mem_copy(&TexTopLeft, pVertex + sizeof(Position), sizeof(TexTopLeft));
				mem_copy(&TexTopRight, pVertex + VertexSize + sizeof(Position), sizeof(TexTopRight));
			}
			const uint8_t TexCoords = TexTopLeft.x | (TexTopLeft.y << 1) | (TexTopRight.x << 2) | (TexTopRight.y << 3);
			Tile = {ivec2(round_to_int(Position.x / TILE_SIZE), round_to_int(Position.y / TILE_SIZE)), CRasterizer::TileOrientation(TexCoords), TexTopLeft.z};
			pVertex += 4 * VertexSize;
		}
	}
	vObject = std::vector<uint8_t>();
}

void CCommandProcessorFragment_Software::Cmd_DeleteBufferContainer(const CCommandBuffer::SCommand_DeleteBufferContainer *pCommand)
{
	const int TextBufferObject = m_vTextBufferObjects[pCommand->m_BufferContainerIndex];
	if(TextBufferObject >= 0)
		m_vBufferObjects[TextBufferObject] = std::vector<uint8_t>();
	m_vTileBuffers[pCommand->m_BufferContainerIndex] = {};
}

void CCommandProcessorFragment_Software::Cmd_RenderText(const CCommandBuffer::SCommand_RenderText *pCommand)
{
	if(!SetState(pCommand->m_State, false))
		return;
	const CRasterTexture &Text = *Texture(pCommand->m_TextTextureIndex).m_pImage;
	const CRasterTexture &Outline = *Texture(pCommand->m_TextOutlineTextureIndex).m_pImage;
	m_Rasterizer.BeginGlyphs(Text, Outline);

	const vec2 TopLeft = pCommand->m_State.m_ScreenTL;
	const vec2 PixelScale = Scale(pCommand->m_State);
	const vec2 TexScale = vec2(1.0f, 1.0f) / pCommand->m_TextureSize;
	const auto &&IsScaled = [](const vec2 &Size, const vec2 &TexSize) { return absolute(Size.x - TexSize.x) > 1.0f / 16 || absolute(Size.y - TexSize.y) > 1.0f / 16; };
	const auto &&MultiplyColors = [](uint32_t Color, const ColorRGBA &Factor) {
		return PackColor(ColorRGBA((Color & 255) / 255.0f * Factor.r, ((Color >> 8) & 255) / 255.0f * Factor.g, ((Color >> 16) & 255) / 255.0f * Factor.b, (Color >> 24) / 255.0f * Factor.a));
	};

	const CTextVertex *pVertices = reinterpret_cast<const CTextVertex *>(m_vBufferObjects[m_vTextBufferObjects[pCommand->m_BufferContainerIndex]].data());
	uint32_t TextColor = 0;
	uint32_t OutlineColor = 0;
	for(int i = 0; i < pCommand->m_DrawNum / 6; i++, pVertices += 4)
	{
		if(i == 0 || pVertices[0].m_Color != pVertices[-1].m_Color)
		{
			TextColor = MultiplyColors(pVertices[0].m_Color, pCommand->m_TextColor);
			OutlineColor = MultiplyColors(pVertices[0].m_Color, pCommand->m_TextOutlineColor);
		}
		vec2 aPos[4];
		for(int Corner = 0; Corner < 4; Corner++)
			aPos[Corner] = (pVertices[Corner].m_Pos - TopLeft) * PixelScale;
		if(!IsScaled(aPos[1] - aPos[3], pVertices[1].m_Tex - pVertices[3].m_Tex))
		{
			const auto &&ToPixel = [](const vec2 &Pos) { return ivec2(round_to_int(Pos.x), round_to_int(Pos.y)); };
			m_Rasterizer.SetGlyphColors(TextColor, OutlineColor);
			m_Rasterizer.DrawGlyph(ToPixel(aPos[3]), ToPixel(pVertices[3].m_Tex), ToPixel(pVertices[1].m_Tex - pVertices[3].m_Tex));
			continue;
		}
		for(const auto &[pTexture, Color] : {std::pair(&Outline, OutlineColor), std::pair(&Text, TextColor)})
		{
			CRasterizer::CVertex aVertices[4];
			for(int Corner = 0; Corner < 4; Corner++)
				aVertices[Corner] = {aPos[Corner], pVertices[Corner].m_Tex * TexScale, Color};
			m_Rasterizer.SetTexture(pTexture, true);
			m_Rasterizer.DrawQuad(aVertices);
		}
	}
}

bool CCommandProcessorFragment_Software::BeginTiles(const CCommandBuffer::SState &State, const ColorRGBA &Color, ivec2 First, ivec2 Last)
{
	return SetState(State, true) && m_Rasterizer.BeginTiles(State.m_ScreenTL / TILE_SIZE, Scale(State) * TILE_SIZE, PackColor(Color), First, Last);
}

void CCommandProcessorFragment_Software::Cmd_RenderTileLayer(const CCommandBuffer::SCommand_RenderTileLayer *pCommand)
{
	const CTile *pTiles = m_vTileBuffers[pCommand->m_BufferContainerIndex].m_vTiles.data();
	const STileLayerDrawInfo *pDraws = pCommand->m_pDraws;
	const size_t NumDraws = pCommand->m_NumDraws;
	ivec2 First(std::numeric_limits<int>::max(), pDraws[0].m_Y);
	ivec2 Last(0, pDraws[NumDraws - 1].m_Y);
	for(size_t i = 0; i < NumDraws; i++)
	{
		First.x = std::min<int>(First.x, pTiles[pDraws[i].m_FirstIndex / 6].m_X);
		Last.x = std::max<int>(Last.x, pTiles[(pDraws[i].m_FirstIndex + pDraws[i].m_IndexCount) / 6 - 1].m_X);
	}
	if(!BeginTiles(pCommand->m_State, pCommand->m_Color, First, Last))
		return;
	for(size_t i = 0; i < NumDraws; i++)
	{
		const CTile *pTile = &pTiles[pDraws[i].m_FirstIndex / 6];
		const CTile *pEnd = pTile + pDraws[i].m_IndexCount / 6;
		const int Y = pDraws[i].m_Y;
		for(; pTile != pEnd; ++pTile)
			m_Rasterizer.DrawTile(pTile->m_X, Y, pTile->m_Orientation, pTile->m_Index);
	}
}

void CCommandProcessorFragment_Software::Cmd_RenderBorderTile(const CCommandBuffer::SCommand_RenderBorderTile *pCommand)
{
	const auto &&ToTile = [](float Position) { return (int)std::max(-MAX_TILE_POSITION, std::min(MAX_TILE_POSITION, Position)); };
	const vec2 TopLeft = pCommand->m_State.m_ScreenTL / TILE_SIZE;
	const vec2 BottomRight = pCommand->m_State.m_ScreenBR / TILE_SIZE;
	const ivec2 FirstVisible(ToTile(std::floor(TopLeft.x)), ToTile(std::floor(TopLeft.y)));
	const ivec2 LastVisible(ToTile(std::ceil(BottomRight.x)) - 1, ToTile(std::ceil(BottomRight.y)) - 1);
	if(!BeginTiles(pCommand->m_State, pCommand->m_Color, FirstVisible, LastVisible))
		return;

	const CBorderTile *pTile = &m_vTileBuffers[pCommand->m_BufferContainerIndex].m_vBorderTiles[reinterpret_cast<uintptr_t>(pCommand->m_pIndicesOffset) / (6 * sizeof(unsigned))];
	for(size_t i = 0; i < pCommand->m_DrawNum; i++, pTile++)
	{
		const vec2 First = pCommand->m_Offset / TILE_SIZE + vec2(pTile->m_Pos.x, pTile->m_Pos.y) * pCommand->m_Scale;
		const vec2 End = First + pCommand->m_Scale;
		m_Rasterizer.DrawTiles(
			ivec2(std::max(ToTile(First.x), FirstVisible.x), std::max(ToTile(First.y), FirstVisible.y)),
			ivec2(std::min(ToTile(End.x) - 1, LastVisible.x), std::min(ToTile(End.y) - 1, LastVisible.y)),
			pTile->m_Orientation, pTile->m_Index);
	}
}

void CCommandProcessorFragment_Software::Cmd_Swap()
{
	if(m_pSurface == nullptr)
	{
		UpdateTarget();
		return;
	}
	m_Rasterizer.Finish();
	if(m_pSurface->format == SDL_PIXELFORMAT_INDEX8)
		ShowIndexed();
	else if(m_pSurface->format != SDL_PIXELFORMAT_RGB565)
		SDL_ConvertPixels(m_pSurface->w, m_pSurface->h, SDL_PIXELFORMAT_RGB565, m_vPixels.data(), m_Stride * sizeof(uint16_t), m_pSurface->format, m_pSurface->pixels, m_pSurface->pitch);
	if(!SDL_UpdateWindowSurface(m_pWindow))
		UpdateTarget();
}

void CCommandProcessorFragment_Software::Cmd_VSync(const CCommandBuffer::SCommand_VSync *pCommand)
{
	*pCommand->m_pRetOk = SDL_SetWindowSurfaceVSync(m_pWindow, pCommand->m_VSync);
}

void CCommandProcessorFragment_Software::Cmd_MultiSampling(const CCommandBuffer::SCommand_MultiSampling *pCommand)
{
	*pCommand->m_pRetMultiSamplingCount = 0;
	*pCommand->m_pRetOk = true;
}

void CCommandProcessorFragment_Software::Cmd_ReadPixel(const CCommandBuffer::SCommand_TrySwapAndReadPixel *pCommand)
{
	const ivec2 Position = pCommand->m_Position;
	m_Rasterizer.Finish();
	if(Position.x < m_Width && Position.y < m_Height)
		*pCommand->m_pColor = UnpackColor(m_pPixels[(ptrdiff_t)Position.y * m_Stride + Position.x]);
}

void CCommandProcessorFragment_Software::Cmd_Screenshot(const CCommandBuffer::SCommand_TrySwapAndScreenshot *pCommand)
{
	if(m_pSurface == nullptr)
		return;
	pCommand->m_pImage->m_Width = m_ViewportWidth;
	pCommand->m_pImage->m_Height = m_ViewportHeight;
	pCommand->m_pImage->m_Format = CImageInfo::FORMAT_RGBA;
	pCommand->m_pImage->Allocate();
	ReadImage(pCommand->m_pImage->m_pData);
}

void CCommandProcessorFragment_Software::Cmd_Update_Viewport(const CCommandBuffer::SCommand_Update_Viewport *pCommand)
{
	m_ViewportX = pCommand->m_X;
	m_ViewportY = pCommand->m_Y;
	m_ViewportWidth = pCommand->m_Width;
	m_ViewportHeight = pCommand->m_Height;
	UpdateTarget();
}

ERunCommandReturnTypes CCommandProcessorFragment_Software::RunCommand(const CCommandBuffer::SCommand *pBaseCommand)
{
	switch(pBaseCommand->m_Cmd)
	{
	case CMD_INIT:
		Cmd_Init(static_cast<const SCommand_Init *>(pBaseCommand));
		break;
	case CMD_SHUTDOWN:
		m_Rasterizer.ClearTiles();
		m_vTextures.clear();
		m_vBufferObjects.clear();
		m_vTileBuffers.clear();
		break;
	case CCommandBuffer::CMD_TEXTURE_CREATE:
		Cmd_Texture_Create(static_cast<const CCommandBuffer::SCommand_Texture_Create *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_TEXTURE_DESTROY:
		SetTexture(static_cast<const CCommandBuffer::SCommand_Texture_Destroy *>(pBaseCommand)->m_Slot, {});
		break;
	case CCommandBuffer::CMD_TEXT_TEXTURES_CREATE:
		Cmd_TextTextures_Create(static_cast<const CCommandBuffer::SCommand_TextTextures_Create *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_TEXT_TEXTURES_DESTROY:
		SetTexture(static_cast<const CCommandBuffer::SCommand_TextTextures_Destroy *>(pBaseCommand)->m_Slot, {});
		SetTexture(static_cast<const CCommandBuffer::SCommand_TextTextures_Destroy *>(pBaseCommand)->m_SlotOutline, {});
		break;
	case CCommandBuffer::CMD_TEXT_TEXTURE_UPDATE:
		Cmd_TextTexture_Update(static_cast<const CCommandBuffer::SCommand_TextTexture_Update *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_CLEAR:
		m_Rasterizer.Clear(static_cast<const CCommandBuffer::SCommand_Clear *>(pBaseCommand)->m_Color);
		break;
	case CCommandBuffer::CMD_RENDER:
		Render(static_cast<const CCommandBuffer::SCommand_Render *>(pBaseCommand), false);
		break;
	case CCommandBuffer::CMD_RENDER_TEX3D:
		Render(static_cast<const CCommandBuffer::SCommand_RenderTex3D *>(pBaseCommand), true);
		break;
	case CCommandBuffer::CMD_CREATE_BUFFER_OBJECT:
		Cmd_CreateBufferObject(static_cast<const CCommandBuffer::SCommand_CreateBufferObject *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_RECREATE_BUFFER_OBJECT:
		Cmd_CreateBufferObject(static_cast<const CCommandBuffer::SCommand_RecreateBufferObject *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_UPDATE_BUFFER_OBJECT:
		Cmd_UpdateBufferObject(static_cast<const CCommandBuffer::SCommand_UpdateBufferObject *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_CREATE_BUFFER_CONTAINER:
		Cmd_CreateBufferContainer(static_cast<const CCommandBuffer::SCommand_CreateBufferContainer *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_DELETE_BUFFER_CONTAINER:
		Cmd_DeleteBufferContainer(static_cast<const CCommandBuffer::SCommand_DeleteBufferContainer *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_RENDER_TEXT:
		Cmd_RenderText(static_cast<const CCommandBuffer::SCommand_RenderText *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_INDICES_REQUIRED_NUM_NOTIFY:
		break;
	case CCommandBuffer::CMD_RENDER_TILE_LAYER:
		Cmd_RenderTileLayer(static_cast<const CCommandBuffer::SCommand_RenderTileLayer *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_RENDER_BORDER_TILE:
		Cmd_RenderBorderTile(static_cast<const CCommandBuffer::SCommand_RenderBorderTile *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_SWAP:
		Cmd_Swap();
		break;
	case CCommandBuffer::CMD_VSYNC:
		Cmd_VSync(static_cast<const CCommandBuffer::SCommand_VSync *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_MULTISAMPLING:
		Cmd_MultiSampling(static_cast<const CCommandBuffer::SCommand_MultiSampling *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_TRY_SWAP_AND_READ_PIXEL:
		Cmd_ReadPixel(static_cast<const CCommandBuffer::SCommand_TrySwapAndReadPixel *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_TRY_SWAP_AND_SCREENSHOT:
		Cmd_Screenshot(static_cast<const CCommandBuffer::SCommand_TrySwapAndScreenshot *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_UPDATE_VIEWPORT:
		Cmd_Update_Viewport(static_cast<const CCommandBuffer::SCommand_Update_Viewport *>(pBaseCommand));
		break;
	default:
		return ERunCommandReturnTypes::RUN_COMMAND_COMMAND_UNHANDLED;
	}
	return ERunCommandReturnTypes::RUN_COMMAND_COMMAND_HANDLED;
}
