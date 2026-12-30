#include "backend_terminal.h"

#include "rasterizer.h"
#include "task_pool.h"

#include <base/dbg.h>
#include <base/math.h>
#include <base/mem.h>

#include <engine/client/backend_sdl.h>
#include <engine/client/terminal/terminal.h>
#include <engine/gfx/image_manipulation.h>
#include <engine/shared/config.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

static constexpr float TILE_SIZE = 32.0f;
static constexpr int INDICES_PER_QUAD = 6;
static constexpr int MAX_THREADS = 8;
static constexpr float MAX_SHARED_IMAGE_PIXELS = 1600.0f * 1000.0f;
static constexpr float MAX_SENT_IMAGE_PIXELS = 640.0f * 400.0f;

class CCommandProcessor_Terminal : public CGraphicsBackend_Threaded::ICommandProcessor
{
	class CTexture
	{
	public:
		std::unique_ptr<CRasterTexture> m_pImage;
		std::unique_ptr<CRasterTexture> m_pLayers;

		size_t MemoryUsage() const { return (m_pImage != nullptr ? m_pImage->MemoryUsage() : 0) + (m_pLayers != nullptr ? m_pLayers->MemoryUsage() : 0); }
	};

	class CTile
	{
	public:
		uint16_t m_X;
		uint8_t m_TexCoords;
		uint8_t m_Index;
	};

	class CBorderTile
	{
	public:
		vec2 m_aPositions[4];
		vec2 m_aTexCoords[4];
		bool m_Rotated;
		int m_Index;
	};

	class CTileBuffer
	{
	public:
		std::vector<CTile> m_vTiles;
		std::vector<CBorderTile> m_vBorderTiles;
	};

	// Transforms the positions of vertices to pixels
	class CTransform
	{
	public:
		vec2 m_Scale;
		vec2 m_Offset;

		vec2 Apply(const vec2 &Position) const { return Position * m_Scale + m_Offset; }
	};

	IEngineTerminal *m_pTerminal;
	std::atomic<uint64_t> *m_pTextureMemoryUsage;
	CCommandProcessorFragment_General m_General;
	SGfxErrorContainer m_Error;
	SGfxWarningContainer m_Warning;

	std::vector<CTexture> m_vTextures;
	std::vector<std::vector<uint8_t>> m_vBufferObjects;
	std::vector<CTileBuffer> m_vTileBuffers;

	CTaskPool m_TaskPool;
	std::vector<CRasterizer> m_vRasterizers;
	std::vector<const CCommandBuffer::SCommand *> m_vpRenderCommands;

	int m_ViewportWidth = 0;
	int m_ViewportHeight = 0;
	bool m_ShowCells = false;
	bool m_NewFrame = true;
	ETerminalGraphics m_Graphics = ETerminalGraphics::HALF_BLOCKS;
	ETerminalColors m_Colors = ETerminalColors::TRUECOLOR;
	CRasterTarget m_Target;
	std::vector<uint32_t> m_vPixels;
	// The pixels of the cells, which are a smaller version of the target while a video is rendered
	ivec2 m_CellSamples = ivec2(1, 1);
	uint32_t *m_pCellPixels = nullptr;
	std::vector<uint32_t> m_vPreview;
	std::vector<uint32_t> m_vShownImage;
	std::vector<CRasterText> m_vTexts;
	std::vector<CTerminalCell> m_vCells;
	CTerminalCellEncoder m_Encoder;
	int m_Tolerance = 0;

	CTexture &Texture(int Slot);
	void SetTexture(int Slot, CTexture &&NewTexture);
	void UpdateTarget();
	void Flush();

	void SetClip(CRasterizer &Rasterizer, const CCommandBuffer::SState &State) const;
	bool SetState(CRasterizer &Rasterizer, const CCommandBuffer::SState &State, bool Layered);
	CTransform Transform(const CCommandBuffer::SState &State) const;
	void Render(CRasterizer &Rasterizer, const CCommandBuffer::SCommand *pBaseCommand);
	template<typename TCommand>
	void RenderPrimitives(CRasterizer &Rasterizer, const TCommand *pCommand, bool Layered);
	void RenderTileLayer(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderTileLayer *pCommand);
	void RenderBorderTiles(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderBorderTile *pCommand);
	void RenderTextCells(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderTextCells *pCommand);

	void ScalePreview(int Row);
	void ConvertCells(int Row);
	void ConvertImageCells(int Row);
	void RemovePartsOfWideCharacters(int Row);
	void ReadImage(uint8_t *pData) const;

	void Cmd_TextureCreate(const CCommandBuffer::SCommand_Texture_Create *pCommand);
	void Cmd_TextTexturesCreate(const CCommandBuffer::SCommand_TextTextures_Create *pCommand);
	void Cmd_TextTextureUpdate(const CCommandBuffer::SCommand_TextTexture_Update *pCommand);
	template<typename TCommand>
	void Cmd_CreateBufferObject(const TCommand *pCommand);
	void Cmd_UpdateBufferObject(const CCommandBuffer::SCommand_UpdateBufferObject *pCommand);
	void Cmd_CreateBufferContainer(const CCommandBuffer::SCommand_CreateBufferContainer *pCommand);
	void Cmd_Swap();
	void Cmd_ReadPixel(const CCommandBuffer::SCommand_TrySwapAndReadPixel *pCommand);
	void Cmd_Screenshot(const CCommandBuffer::SCommand_TrySwapAndScreenshot *pCommand);
	void Cmd_UpdateViewport(const CCommandBuffer::SCommand_Update_Viewport *pCommand);
	void RunCommand(const CCommandBuffer::SCommand *pBaseCommand);

public:
	CCommandProcessor_Terminal(IEngineTerminal *pTerminal, int Width, int Height, std::atomic<uint64_t> *pTextureMemoryUsage);

	void RunBuffer(CCommandBuffer *pBuffer) override;
	const SGfxErrorContainer &GetError() const override { return m_Error; }
	void ErroneousCleanup() override {}
	const SGfxWarningContainer &GetWarning() const override { return m_Warning; }

	bool ReadPresentedImage(uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vData) const;
};

CCommandProcessor_Terminal::CCommandProcessor_Terminal(IEngineTerminal *pTerminal, int Width, int Height, std::atomic<uint64_t> *pTextureMemoryUsage) :
	m_pTerminal(pTerminal),
	m_pTextureMemoryUsage(pTextureMemoryUsage),
	m_TaskPool(std::clamp<int>(std::thread::hardware_concurrency() - 1, 1, MAX_THREADS)),
	m_vRasterizers(m_TaskPool.NumThreads()),
	m_ViewportWidth(Width),
	m_ViewportHeight(Height)
{
	UpdateTarget();
}

CCommandProcessor_Terminal::CTexture &CCommandProcessor_Terminal::Texture(int Slot)
{
	if((size_t)Slot >= m_vTextures.size())
		m_vTextures.resize(Slot + 1);
	return m_vTextures[Slot];
}

void CCommandProcessor_Terminal::SetTexture(int Slot, CTexture &&NewTexture)
{
	CTexture &OldTexture = Texture(Slot);
	*m_pTextureMemoryUsage += (uint64_t)NewTexture.MemoryUsage() - OldTexture.MemoryUsage();
	OldTexture = std::move(NewTexture);
}

void CCommandProcessor_Terminal::UpdateTarget()
{
	const int Columns = m_pTerminal->Columns();
	const ivec2 CellSize = m_pTerminal->CellSize();
	m_Target.m_Rows = m_pTerminal->Rows();
	m_ShowCells = m_ViewportWidth == Columns * CellSize.x && m_ViewportHeight == m_Target.m_Rows * CellSize.y;

	const ETerminalGraphics PreviousGraphics = m_Graphics;
	m_Graphics = m_pTerminal->Graphics();
	m_Colors = m_pTerminal->Colors();
	if(PreviousGraphics == ETerminalGraphics::IMAGES && m_Graphics != ETerminalGraphics::IMAGES)
		m_pTerminal->DeleteImage();

	m_CellSamples = ivec2(4, m_Graphics == ETerminalGraphics::SEXTANTS ? 6 : 8);
	if(m_Graphics == ETerminalGraphics::IMAGES)
	{
		const float MaxPixels = m_pTerminal->Capabilities().m_SharedImages ? MAX_SHARED_IMAGE_PIXELS : MAX_SENT_IMAGE_PIXELS;
		const float Scale = std::min(std::sqrt(MaxPixels / ((float)Columns * CellSize.x * m_Target.m_Rows * CellSize.y)), 1.0f);
		m_CellSamples = ivec2(std::max(round_to_int(CellSize.x * Scale), 1), std::max(round_to_int(CellSize.y * Scale), 1));
	}

	m_Target.m_Columns = Columns;
	if(m_ShowCells)
	{
		m_Target.m_CellWidth = m_CellSamples.x;
		m_Target.m_CellHeight = m_CellSamples.y;
		m_Target.m_Width = Columns * m_CellSamples.x;
		m_Target.m_Height = m_Target.m_Rows * m_CellSamples.y;
		m_vPreview.clear();
	}
	else
	{
		m_Target.m_CellWidth = std::max(m_ViewportWidth / Columns, 1);
		m_Target.m_CellHeight = std::max(m_ViewportHeight / m_Target.m_Rows, 1);
		m_Target.m_Width = m_ViewportWidth;
		m_Target.m_Height = m_ViewportHeight;
		m_vPreview.assign((size_t)Columns * m_CellSamples.x * m_Target.m_Rows * m_CellSamples.y, 0xFF000000);
	}
	m_vPixels.assign((size_t)m_Target.m_Width * m_Target.m_Height, 0xFF000000);
	m_pCellPixels = m_ShowCells ? m_vPixels.data() : m_vPreview.data();
	m_vShownImage.clear();
	m_vTexts.assign((size_t)Columns * m_Target.m_Rows, CRasterText());
	m_vCells.assign((size_t)Columns * m_Target.m_Rows, CTerminalCell());
	m_Target.m_pPixels = m_vPixels.data();
	m_Target.m_pTexts = m_vTexts.data();
	m_Encoder.SetGraphics(m_Graphics);
	m_Encoder.SetColors(m_Colors);
	m_Encoder.SetSize(Columns, m_Target.m_Rows);
}

void CCommandProcessor_Terminal::Flush()
{
	if(m_vpRenderCommands.empty())
		return;
	if(m_NewFrame)
		std::fill(m_vTexts.begin(), m_vTexts.end(), CRasterText());
	m_Target.m_HasTexts = !m_NewFrame;
	m_NewFrame = false;

	// The last band also covers the pixels that do not belong to a row while rendering a video
	const int NumBands = std::min(m_TaskPool.NumThreads() * 2, m_Target.m_Rows);
	m_TaskPool.Run(NumBands, [&](int Thread, int Band) {
		CRasterizer &Rasterizer = m_vRasterizers[Thread];
		const auto &&BandBegin = [&](int Index) { return Index == NumBands ? m_Target.m_Height : std::min(m_Target.m_Rows * Index / NumBands * m_Target.m_CellHeight, m_Target.m_Height); };
		Rasterizer.SetTarget(m_Target, BandBegin(Band), BandBegin(Band + 1));
		for(const CCommandBuffer::SCommand *pCommand : m_vpRenderCommands)
			Render(Rasterizer, pCommand);
	});
	m_vpRenderCommands.clear();
}

void CCommandProcessor_Terminal::SetClip(CRasterizer &Rasterizer, const CCommandBuffer::SState &State) const
{
	if(!State.m_ClipEnable)
	{
		Rasterizer.ResetClip();
		return;
	}
	const auto &&ScaleX = [&](int Value) { return (Value * m_Target.m_Width + m_ViewportWidth / 2) / m_ViewportWidth; };
	const auto &&ScaleY = [&](int Value) { return (Value * m_Target.m_Height + m_ViewportHeight / 2) / m_ViewportHeight; };
	const int Top = m_ViewportHeight - State.m_ClipY - State.m_ClipH;
	Rasterizer.SetClip(ScaleX(State.m_ClipX), ScaleY(Top), ScaleX(State.m_ClipX + State.m_ClipW), ScaleY(Top + State.m_ClipH));
}

bool CCommandProcessor_Terminal::SetState(CRasterizer &Rasterizer, const CCommandBuffer::SState &State, bool Layered)
{
	switch(State.m_BlendMode)
	{
	case EBlendMode::NONE:
		Rasterizer.SetBlend(CRasterizer::EBlend::NONE);
		break;
	case EBlendMode::ALPHA:
		Rasterizer.SetBlend(CRasterizer::EBlend::ALPHA);
		break;
	case EBlendMode::ADDITIVE:
		Rasterizer.SetBlend(CRasterizer::EBlend::ADDITIVE);
		break;
	}

	SetClip(Rasterizer, State);

	const CRasterTexture *pTexture = nullptr;
	if(State.m_Texture >= 0)
	{
		if((size_t)State.m_Texture >= m_vTextures.size())
			return false;
		const CTexture &StateTexture = m_vTextures[State.m_Texture];
		pTexture = Layered ? StateTexture.m_pLayers.get() : StateTexture.m_pImage.get();
		if(pTexture == nullptr)
			return false;
	}
	Rasterizer.SetTexture(pTexture);
	Rasterizer.SetWrap(Layered || State.m_WrapMode == EWrapMode::CLAMP ? CRasterizer::EWrap::CLAMP : CRasterizer::EWrap::REPEAT);
	return true;
}

CCommandProcessor_Terminal::CTransform CCommandProcessor_Terminal::Transform(const CCommandBuffer::SState &State) const
{
	CTransform Result;
	Result.m_Scale = vec2(m_Target.m_Width, m_Target.m_Height) / (State.m_ScreenBR - State.m_ScreenTL);
	Result.m_Offset = -State.m_ScreenTL * Result.m_Scale;
	return Result;
}

static int LayerIndex(const vec2 &TexCoord)
{
	return 0;
}

static int LayerIndex(const GL_STexCoord3D &TexCoord)
{
	return TexCoord.w;
}

template<typename TCommand>
void CCommandProcessor_Terminal::RenderPrimitives(CRasterizer &Rasterizer, const TCommand *pCommand, bool Layered)
{
	if(!SetState(Rasterizer, pCommand->m_State, Layered))
		return;

	const CTransform VertexTransform = Transform(pCommand->m_State);
	const auto *pVertices = pCommand->m_pVertices;
	const auto &&IsHidden = [&](int NumVertices) {
		float Top = pVertices[0].m_Pos.y;
		float Bottom = Top;
		for(int i = 1; i < NumVertices; i++)
		{
			Top = std::min(Top, pVertices[i].m_Pos.y);
			Bottom = std::max(Bottom, pVertices[i].m_Pos.y);
		}
		return !Rasterizer.IsVisible(Top * VertexTransform.m_Scale.y + VertexTransform.m_Offset.y - 1.0f, Bottom * VertexTransform.m_Scale.y + VertexTransform.m_Offset.y + 1.0f);
	};
	const auto &&Vertex = [&](int Index) -> CRasterizer::CVertex {
		const auto &Source = pVertices[Index];
		return {
			VertexTransform.Apply(Source.m_Pos),
			vec2(Source.m_Tex.u, Source.m_Tex.v),
			Source.m_Color.r | ((uint32_t)Source.m_Color.g << 8) | ((uint32_t)Source.m_Color.b << 16) | ((uint32_t)Source.m_Color.a << 24)};
	};

	switch(pCommand->m_PrimType)
	{
	case EPrimitiveType::QUADS:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 4)
		{
			if(!IsHidden(4))
				Rasterizer.DrawQuad({Vertex(0), Vertex(1), Vertex(2), Vertex(3)}, LayerIndex(pVertices[0].m_Tex));
		}
		break;
	case EPrimitiveType::TRIANGLES:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 3)
		{
			if(i + 1 < pCommand->m_PrimCount && mem_comp(&pVertices[0], &pVertices[3], sizeof(*pVertices)) == 0 && mem_comp(&pVertices[2], &pVertices[4], sizeof(*pVertices)) == 0)
			{
				if(!IsHidden(6))
					Rasterizer.DrawQuad({Vertex(0), Vertex(1), Vertex(2), Vertex(5)}, LayerIndex(pVertices[0].m_Tex));
				i++;
				pVertices += 3;
			}
			else if(!IsHidden(3))
			{
				Rasterizer.DrawTriangle({Vertex(0), Vertex(1), Vertex(2)}, LayerIndex(pVertices[0].m_Tex));
			}
		}
		break;
	case EPrimitiveType::LINES:
		for(unsigned i = 0; i < pCommand->m_PrimCount; i++, pVertices += 2)
		{
			if(!IsHidden(2))
				Rasterizer.DrawLine({Vertex(0), Vertex(1)});
		}
		break;
	}
}

void CCommandProcessor_Terminal::RenderTileLayer(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderTileLayer *pCommand)
{
	if(!SetState(Rasterizer, pCommand->m_State, true))
		return;

	const CTransform VertexTransform = Transform(pCommand->m_State);
	const uint32_t Color = CRasterizer::PackColor(pCommand->m_Color);
	const std::vector<CTile> &vTiles = m_vTileBuffers[pCommand->m_BufferContainerIndex].m_vTiles;
	for(size_t i = 0; i < pCommand->m_NumDraws; i++)
	{
		const STileLayerDrawInfo &Draw = pCommand->m_pDraws[i];
		const vec2 TopLeft = VertexTransform.Apply(vec2(0.0f, Draw.m_Y * TILE_SIZE));
		const float Bottom = VertexTransform.Apply(vec2(0.0f, (Draw.m_Y + 1.0f) * TILE_SIZE)).y;
		if(!Rasterizer.IsVisible(TopLeft.y, Bottom))
			continue;
		const CTile *pTile = vTiles.data() + Draw.m_FirstIndex / INDICES_PER_QUAD;
		const CTile *pEnd = pTile + Draw.m_IndexCount / INDICES_PER_QUAD;
		for(; pTile != pEnd; ++pTile)
		{
			const float Left = pTile->m_X * TILE_SIZE * VertexTransform.m_Scale.x + VertexTransform.m_Offset.x;
			const float Right = (pTile->m_X + 1) * TILE_SIZE * VertexTransform.m_Scale.x + VertexTransform.m_Offset.x;
			const auto &&TexCoord = [pTile](int Corner) { return vec2((pTile->m_TexCoords >> (Corner * 2)) & 1, (pTile->m_TexCoords >> (Corner * 2 + 1)) & 1); };
			Rasterizer.DrawQuad({
						    {vec2(Left, TopLeft.y), TexCoord(0), Color},
						    {vec2(Right, TopLeft.y), TexCoord(1), Color},
						    {vec2(Right, Bottom), TexCoord(2), Color},
						    {vec2(Left, Bottom), TexCoord(3), Color},
					    },
				pTile->m_Index);
		}
	}
}

void CCommandProcessor_Terminal::RenderBorderTiles(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderBorderTile *pCommand)
{
	if(!SetState(Rasterizer, pCommand->m_State, true))
		return;

	const CTransform VertexTransform = Transform(pCommand->m_State);
	const uint32_t Color = CRasterizer::PackColor(pCommand->m_Color);
	Rasterizer.SetWrap(CRasterizer::EWrap::TILES);
	const CBorderTile *pTile = m_vTileBuffers[pCommand->m_BufferContainerIndex].m_vBorderTiles.data() + reinterpret_cast<uintptr_t>(pCommand->m_pIndicesOffset) / (INDICES_PER_QUAD * sizeof(unsigned));
	for(uint32_t i = 0; i < pCommand->m_DrawNum; i++, pTile++)
	{
		const vec2 TexScale = pTile->m_Rotated ? vec2(pCommand->m_Scale.y, pCommand->m_Scale.x) : pCommand->m_Scale;
		CRasterizer::CVertex aVertices[4];
		for(int Corner = 0; Corner < 4; Corner++)
			aVertices[Corner] = {VertexTransform.Apply(pTile->m_aPositions[Corner] * pCommand->m_Scale + pCommand->m_Offset), pTile->m_aTexCoords[Corner] * TexScale, Color};
		Rasterizer.DrawQuad(aVertices, pTile->m_Index);
	}
}

void CCommandProcessor_Terminal::RenderTextCells(CRasterizer &Rasterizer, const CCommandBuffer::SCommand_RenderTextCells *pCommand)
{
	SetClip(Rasterizer, pCommand->m_State);
	for(size_t i = 0; i < pCommand->m_NumCells; i++)
	{
		const CCommandBuffer::CTextCell &Cell = pCommand->m_pCells[i];
		if(Cell.m_Column < 0 || Cell.m_Column >= m_Target.m_Columns || Cell.m_Row < 0 || Cell.m_Row >= m_Target.m_Rows)
			continue;
		CRasterText Text;
		Text.m_Char = Cell.m_Char;
		std::copy(std::begin(Cell.m_aCombining), std::end(Cell.m_aCombining), std::begin(Text.m_aCombining));
		Text.m_Color = Cell.m_Color;
		Text.m_Visibility = 255;
		Text.m_Attributes = Cell.m_Attributes;
		Rasterizer.DrawText(Cell.m_Column, Cell.m_Row, Text);
	}
}

void CCommandProcessor_Terminal::Render(CRasterizer &Rasterizer, const CCommandBuffer::SCommand *pBaseCommand)
{
	switch(pBaseCommand->m_Cmd)
	{
	case CCommandBuffer::CMD_CLEAR:
		Rasterizer.Clear(CRasterizer::PackColor(static_cast<const CCommandBuffer::SCommand_Clear *>(pBaseCommand)->m_Color));
		break;
	case CCommandBuffer::CMD_RENDER:
		RenderPrimitives(Rasterizer, static_cast<const CCommandBuffer::SCommand_Render *>(pBaseCommand), false);
		break;
	case CCommandBuffer::CMD_RENDER_TEX3D:
		RenderPrimitives(Rasterizer, static_cast<const CCommandBuffer::SCommand_RenderTex3D *>(pBaseCommand), true);
		break;
	case CCommandBuffer::CMD_RENDER_TILE_LAYER:
		RenderTileLayer(Rasterizer, static_cast<const CCommandBuffer::SCommand_RenderTileLayer *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_RENDER_BORDER_TILE:
		RenderBorderTiles(Rasterizer, static_cast<const CCommandBuffer::SCommand_RenderBorderTile *>(pBaseCommand));
		break;
	case CCommandBuffer::CMD_RENDER_TEXT_CELLS:
		RenderTextCells(Rasterizer, static_cast<const CCommandBuffer::SCommand_RenderTextCells *>(pBaseCommand));
		break;
	default:
		dbg_assert_failed("Invalid render command: %d", pBaseCommand->m_Cmd);
	}
}

static int Luminance(uint32_t Color)
{
	return ((Color & 255) * 54 + ((Color >> 8) & 255) * 183 + ((Color >> 16) & 255) * 19) / 256;
}

static uint32_t MixColors(uint32_t Color1, uint32_t Color2, int Factor)
{
	uint32_t Result = 0;
	for(int Shift = 0; Shift < 24; Shift += 8)
	{
		const int Value1 = (Color1 >> Shift) & 255;
		const int Value2 = (Color2 >> Shift) & 255;
		Result |= (uint32_t)(Value1 + (Value2 - Value1) * Factor / 255) << Shift;
	}
	return Result;
}

class CTextBackground
{
public:
	uint32_t m_Color;
	int m_Factor;

	uint32_t Apply(uint32_t Background) const { return MixColors(Background, m_Color, m_Factor); }
};

// There are no outlines, so the background is changed as much as necessary to be able to read the text
static CTextBackground TextBackground(const CRasterText &Text, uint32_t Background)
{
	const int MinContrast = 110 * Text.m_Alpha / 255;
	const int TextLuminance = Luminance(Text.m_Color);
	const int BackgroundLuminance = Luminance(Background);
	if(TextLuminance >= std::min(BackgroundLuminance, MinContrast))
	{
		const int MaxLuminance = TextLuminance - std::min(MinContrast, TextLuminance / 2);
		return {0x000000, BackgroundLuminance > MaxLuminance ? (BackgroundLuminance - MaxLuminance) * Text.m_Visibility / BackgroundLuminance : 0};
	}
	const int MinLuminance = TextLuminance + std::min(MinContrast, (255 - TextLuminance) / 2);
	return {0xFFFFFF, BackgroundLuminance < MinLuminance ? (MinLuminance - BackgroundLuminance) * Text.m_Visibility / (255 - BackgroundLuminance) : 0};
}

static CTerminalCell ConvertText(const CRasterText &Text, uint32_t Background)
{
	CTerminalCell Cell;
	Cell.m_Char = Text.m_Char;
	std::copy(std::begin(Text.m_aCombining), std::end(Text.m_aCombining), std::begin(Cell.m_aCombining));
	Cell.m_Foreground = MixColors(Background, Text.m_Color, Text.m_Visibility);
	Cell.m_Background = Background;
	Cell.m_Attributes = Text.m_Attributes;
	return Cell;
}

void CCommandProcessor_Terminal::ScalePreview(int Row)
{
	const int Width = m_Target.m_Columns * m_CellSamples.x;
	const int Height = m_Target.m_Rows * m_CellSamples.y;
	if(Row == m_Target.m_Rows - 1)
	{
		// Background of the progress
		std::fill_n(&m_vPreview[(size_t)Row * m_CellSamples.y * Width], (size_t)m_CellSamples.y * Width, 0xFF1A0F0D);
		return;
	}
	for(int y = Row * m_CellSamples.y; y < (Row + 1) * m_CellSamples.y; y++)
	{
		const int Top = y * m_Target.m_Height / Height;
		const int Bottom = std::max((y + 1) * m_Target.m_Height / Height, Top + 1);
		for(int x = 0; x < Width; x++)
		{
			const int Left = x * m_Target.m_Width / Width;
			const int Right = std::max((x + 1) * m_Target.m_Width / Width, Left + 1);
			CColorSum Sum;
			for(int SourceY = Top; SourceY < Bottom; SourceY++)
			{
				for(int SourceX = Left; SourceX < Right; SourceX++)
					Sum.Add(m_vPixels[(size_t)SourceY * m_Target.m_Width + SourceX]);
			}
			m_vPreview[(size_t)y * Width + x] = Sum.Average((Bottom - Top) * (Right - Left)) | 0xFF000000;
		}
	}
}

void CCommandProcessor_Terminal::ConvertCells(int Row)
{
	const int Width = m_Target.m_Columns * m_CellSamples.x;
	const int BlocksWidth = CTerminalBlocks::Width(m_Graphics);
	const int BlocksHeight = CTerminalBlocks::Height(m_Graphics);
	const int NumBlocks = BlocksWidth * BlocksHeight;
	const int SamplesX = m_CellSamples.x / BlocksWidth;
	const int SamplesY = m_CellSamples.y / BlocksHeight;
	const int NumSamples = SamplesX * SamplesY;

	for(int Column = 0; Column < m_Target.m_Columns; Column++)
	{
		const uint32_t *pCellPixels = &m_pCellPixels[(size_t)Row * m_CellSamples.y * Width + Column * m_CellSamples.x];
		uint32_t aBlocks[CTerminalBlocks::MAX_PIXELS];
		CColorSum CellSum;
		for(int Block = 0; Block < NumBlocks; Block++)
		{
			const uint32_t *pPixels = &pCellPixels[(size_t)(Block / BlocksWidth) * SamplesY * Width + (Block % BlocksWidth) * SamplesX];
			CColorSum BlockSum;
			for(int y = 0; y < SamplesY; y++, pPixels += Width)
			{
				for(int x = 0; x < SamplesX; x++)
					BlockSum.Add(pPixels[x]);
			}
			aBlocks[Block] = BlockSum.Average(NumSamples);
			CellSum.AddSum(BlockSum);
		}

		const size_t Index = (size_t)Row * m_Target.m_Columns + Column;
		if(m_vTexts[Index].m_Visibility == 0)
		{
			m_vCells[Index].SetPixels(aBlocks, NumBlocks);
			continue;
		}
		const uint32_t Background = CellSum.Average(NumSamples * NumBlocks);
		m_vCells[Index] = ConvertText(m_vTexts[Index], TextBackground(m_vTexts[Index], Background).Apply(Background));
	}
	RemovePartsOfWideCharacters(Row);
}

void CCommandProcessor_Terminal::ConvertImageCells(int Row)
{
	const int Width = m_Target.m_Columns * m_CellSamples.x;
	for(int Column = 0; Column < m_Target.m_Columns; Column++)
	{
		const size_t Index = (size_t)Row * m_Target.m_Columns + Column;
		const CRasterText &Text = m_vTexts[Index];
		if(Text.m_Visibility == 0)
		{
			m_vCells[Index] = CTerminalCell();
			m_vCells[Index].m_Background = CTerminalCell::DEFAULT_COLOR;
			continue;
		}

		uint32_t *pCellPixels = &m_pCellPixels[(size_t)Row * m_CellSamples.y * Width + Column * m_CellSamples.x];
		const auto &&ForEachPixel = [&](auto &&Function) {
			for(int y = 0; y < m_CellSamples.y; y++)
			{
				for(int x = 0; x < m_CellSamples.x; x++)
					Function(pCellPixels[(size_t)y * Width + x]);
			}
		};
		CColorSum Sum;
		ForEachPixel([&](uint32_t Pixel) { Sum.Add(Pixel); });
		const uint32_t Background = Sum.Average(m_CellSamples.x * m_CellSamples.y);
		const CTextBackground NewBackground = TextBackground(Text, Background);
		if(NewBackground.m_Factor > 0)
			ForEachPixel([&](uint32_t &Pixel) { Pixel = NewBackground.Apply(Pixel) | 0xFF000000; });
		// The image is in front of the background colors of the cells
		m_vCells[Index] = ConvertText(Text, NewBackground.Apply(Background));
		m_vCells[Index].m_Background = CTerminalCell::DEFAULT_COLOR;
	}
	RemovePartsOfWideCharacters(Row);
}

void CCommandProcessor_Terminal::RemovePartsOfWideCharacters(int Row)
{
	CTerminalCell *pCells = &m_vCells[(size_t)Row * m_Target.m_Columns];
	for(int Column = 0; Column < m_Target.m_Columns; Column++)
	{
		const bool Head = (pCells[Column].m_Attributes & TerminalAttribute::WIDE_HEAD) != 0;
		const bool Tail = (pCells[Column].m_Attributes & TerminalAttribute::WIDE_TAIL) != 0;
		if(!Head && !Tail)
			continue;
		if(Head && Column + 1 < m_Target.m_Columns && (pCells[Column + 1].m_Attributes & TerminalAttribute::WIDE_TAIL) != 0)
		{
			pCells[Column + 1].m_Background = pCells[Column].m_Background;
			Column++;
			continue;
		}
		pCells[Column].m_Char = ' ';
		pCells[Column].m_aCombining[0] = 0;
		pCells[Column].m_Attributes = 0;
	}
}

void CCommandProcessor_Terminal::Cmd_Swap()
{
	Flush();
	m_NewFrame = true;
	if(!m_pTerminal->IsReady())
		return;

	const bool ShowImage = m_Graphics == ETerminalGraphics::IMAGES;
	const int NumTasks = std::min(m_TaskPool.NumThreads() * 2, m_Target.m_Rows);
	m_TaskPool.Run(NumTasks, [&](int Thread, int Task) {
		for(int Row = m_Target.m_Rows * Task / NumTasks; Row < m_Target.m_Rows * (Task + 1) / NumTasks; Row++)
		{
			if(!m_ShowCells)
				ScalePreview(Row);
			if(ShowImage)
				ConvertImageCells(Row);
			else
				ConvertCells(Row);
		}
	});

	if(m_pTerminal->TakeInvalidated())
	{
		m_Encoder.Invalidate();
		m_vShownImage.clear();
	}
	std::string Output;
	const ivec2 NumCells(m_Target.m_Columns, m_Target.m_Rows);
	const std::vector<uint32_t> &vImage = m_ShowCells ? m_vPixels : m_vPreview;
	if(ShowImage && vImage != m_vShownImage)
	{
		m_pTerminal->AppendImage(vImage.data(), NumCells * m_CellSamples, NumCells, Output);
		m_vShownImage = vImage;
	}
	m_Encoder.Encode(m_vCells.data(), m_Tolerance, Output);
	const int ChangedPercentage = m_Encoder.NumChangedCells() * 100 / std::max<int>(m_vCells.size(), 1);
	m_Tolerance = ChangedPercentage > 40 ? 4 : (ChangedPercentage > 10 ? 2 : 0);
	if(!Output.empty())
		m_pTerminal->ShowFrame(std::move(Output));

	if(m_pTerminal->Graphics() != m_Graphics || m_pTerminal->Colors() != m_Colors || ivec2(m_pTerminal->Columns(), m_pTerminal->Rows()) != NumCells)
		UpdateTarget();
}

static std::unique_ptr<CRasterTexture> CreateLayers(const uint8_t *pData, int Width, int Height)
{
	if(Width % CRasterTexture::LAYERS_PER_AXIS == 0 && Height % CRasterTexture::LAYERS_PER_AXIS == 0)
		return std::make_unique<CRasterTexture>(pData, Width, Height, true);

	// Same as in the other backends
	const int NewWidth = std::max(HighestBit(Width), CRasterTexture::LAYERS_PER_AXIS);
	const int NewHeight = std::max(HighestBit(Height), CRasterTexture::LAYERS_PER_AXIS);
	uint8_t *pResizedData = ResizeImage(pData, Width, Height, NewWidth, NewHeight, 4);
	std::unique_ptr<CRasterTexture> pLayers = std::make_unique<CRasterTexture>(pResizedData, NewWidth, NewHeight, true);
	free(pResizedData);
	return pLayers;
}

void CCommandProcessor_Terminal::Cmd_TextureCreate(const CCommandBuffer::SCommand_Texture_Create *pCommand)
{
	CTexture NewTexture;
	if((pCommand->m_Flags & TextureFlag::NO_2D_TEXTURE) == 0)
		NewTexture.m_pImage = std::make_unique<CRasterTexture>(pCommand->m_pData, pCommand->m_Width, pCommand->m_Height, false);
	if((pCommand->m_Flags & (TextureFlag::TO_2D_ARRAY_TEXTURE | TextureFlag::TO_3D_TEXTURE)) != 0)
		NewTexture.m_pLayers = CreateLayers(pCommand->m_pData, pCommand->m_Width, pCommand->m_Height);
	free(pCommand->m_pData);
	SetTexture(pCommand->m_Slot, std::move(NewTexture));
}

void CCommandProcessor_Terminal::Cmd_TextTexturesCreate(const CCommandBuffer::SCommand_TextTextures_Create *pCommand)
{
	const auto &&Create = [&](int Slot, uint8_t *pData) {
		CTexture NewTexture;
		NewTexture.m_pImage = std::make_unique<CRasterTexture>(pData, pCommand->m_Width, pCommand->m_Height);
		free(pData);
		SetTexture(Slot, std::move(NewTexture));
	};
	Create(pCommand->m_Slot, pCommand->m_pTextData);
	Create(pCommand->m_SlotOutline, pCommand->m_pTextOutlineData);
}

void CCommandProcessor_Terminal::Cmd_TextTextureUpdate(const CCommandBuffer::SCommand_TextTexture_Update *pCommand)
{
	Texture(pCommand->m_Slot).m_pImage->UpdateAlpha(pCommand->m_pData, pCommand->m_X, pCommand->m_Y, pCommand->m_Width, pCommand->m_Height);
	free(pCommand->m_pData);
}

template<typename TCommand>
void CCommandProcessor_Terminal::Cmd_CreateBufferObject(const TCommand *pCommand)
{
	if((size_t)pCommand->m_BufferIndex >= m_vBufferObjects.size())
		m_vBufferObjects.resize(pCommand->m_BufferIndex + 1);
	const uint8_t *pData = static_cast<const uint8_t *>(pCommand->m_pUploadData);
	if(pData != nullptr)
		m_vBufferObjects[pCommand->m_BufferIndex].assign(pData, pData + pCommand->m_DataSize);
	else
		m_vBufferObjects[pCommand->m_BufferIndex].assign(pCommand->m_DataSize, 0);
	if(pCommand->m_DeletePointer)
		free(pCommand->m_pUploadData);
}

void CCommandProcessor_Terminal::Cmd_UpdateBufferObject(const CCommandBuffer::SCommand_UpdateBufferObject *pCommand)
{
	const size_t Offset = reinterpret_cast<uintptr_t>(pCommand->m_pOffset);
	std::vector<uint8_t> &vBuffer = m_vBufferObjects[pCommand->m_BufferIndex];
	dbg_assert(Offset + pCommand->m_DataSize <= vBuffer.size(), "Invalid part of buffer");
	mem_copy(vBuffer.data() + Offset, pCommand->m_pUploadData, pCommand->m_DataSize);
	if(pCommand->m_DeletePointer)
		free(pCommand->m_pUploadData);
}

void CCommandProcessor_Terminal::Cmd_CreateBufferContainer(const CCommandBuffer::SCommand_CreateBufferContainer *pCommand)
{
	if((size_t)pCommand->m_BufferContainerIndex >= m_vTileBuffers.size())
		m_vTileBuffers.resize(pCommand->m_BufferContainerIndex + 1);

	// Only the vertices of tiles are stored in buffers
	CTileBuffer &Buffer = m_vTileBuffers[pCommand->m_BufferContainerIndex];
	std::vector<uint8_t> &vObject = m_vBufferObjects[pCommand->m_VertBufferBindingIndex];
	if(pCommand->m_Stride == sizeof(STileVertex))
	{
		const STileVertex *pVertices = reinterpret_cast<const STileVertex *>(vObject.data());
		Buffer.m_vTiles.resize(vObject.size() / (4 * sizeof(STileVertex)));
		for(size_t i = 0; i < Buffer.m_vTiles.size(); i++)
			Buffer.m_vTiles[i] = {pVertices[i * 4].m_X, pVertices[i * 4].m_TexCoords, pVertices[i * 4].m_Index};
	}
	else
	{
		const bool Textured = pCommand->m_AttrCount > 1;
		const size_t VertexSize = sizeof(vec2) + (Textured ? sizeof(ubvec4) : 0);
		const uint8_t *pVertex = vObject.data();
		Buffer.m_vBorderTiles.resize(vObject.size() / (4 * VertexSize));
		for(CBorderTile &Tile : Buffer.m_vBorderTiles)
		{
			for(int Corner = 0; Corner < 4; Corner++, pVertex += VertexSize)
			{
				ubvec4 TexCoords(0, 0, 0, 0);
				mem_copy(&Tile.m_aPositions[Corner], pVertex, sizeof(vec2));
				if(Textured)
					mem_copy(&TexCoords, pVertex + sizeof(vec2), sizeof(TexCoords));
				Tile.m_aTexCoords[Corner] = vec2(TexCoords.x, TexCoords.y);
				Tile.m_Index = TexCoords.z;
				Tile.m_Rotated = TexCoords.w != 0;
			}
		}
	}
	vObject = std::vector<uint8_t>();
}

void CCommandProcessor_Terminal::ReadImage(uint8_t *pData) const
{
	for(int y = 0; y < m_ViewportHeight; y++)
	{
		const uint32_t *pRow = &m_vPixels[(size_t)(y * m_Target.m_Height / m_ViewportHeight) * m_Target.m_Width];
		for(int x = 0; x < m_ViewportWidth; x++)
		{
			const uint32_t Pixel = pRow[x * m_Target.m_Width / m_ViewportWidth];
			*pData++ = Pixel & 255;
			*pData++ = (Pixel >> 8) & 255;
			*pData++ = (Pixel >> 16) & 255;
			*pData++ = 255;
		}
	}
}

bool CCommandProcessor_Terminal::ReadPresentedImage(uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vData) const
{
	Width = m_ViewportWidth;
	Height = m_ViewportHeight;
	Format = CImageInfo::FORMAT_RGBA;
	vData.resize((size_t)Width * Height * 4);
	ReadImage(vData.data());
	return true;
}

void CCommandProcessor_Terminal::Cmd_ReadPixel(const CCommandBuffer::SCommand_TrySwapAndReadPixel *pCommand)
{
	Flush();
	const ivec2 Position = pCommand->m_Position;
	const uint32_t Pixel = m_vPixels[(size_t)(Position.y * m_Target.m_Height / m_ViewportHeight) * m_Target.m_Width + Position.x * m_Target.m_Width / m_ViewportWidth];
	*pCommand->m_pColor = ColorRGBA((Pixel & 255) / 255.0f, ((Pixel >> 8) & 255) / 255.0f, ((Pixel >> 16) & 255) / 255.0f, 1.0f);
}

void CCommandProcessor_Terminal::Cmd_Screenshot(const CCommandBuffer::SCommand_TrySwapAndScreenshot *pCommand)
{
	Flush();
	m_NewFrame = true;
	*pCommand->m_pSwapped = true;
	pCommand->m_pImage->m_Width = m_ViewportWidth;
	pCommand->m_pImage->m_Height = m_ViewportHeight;
	pCommand->m_pImage->m_Format = CImageInfo::FORMAT_RGBA;
	pCommand->m_pImage->Allocate();
	ReadImage(pCommand->m_pImage->m_pData);
}

void CCommandProcessor_Terminal::Cmd_UpdateViewport(const CCommandBuffer::SCommand_Update_Viewport *pCommand)
{
	Flush();
	m_ViewportWidth = pCommand->m_Width;
	m_ViewportHeight = pCommand->m_Height;
	UpdateTarget();
}

void CCommandProcessor_Terminal::RunCommand(const CCommandBuffer::SCommand *pBaseCommand)
{
	switch(pBaseCommand->m_Cmd)
	{
	case CCommandBuffer::CMD_CLEAR:
	case CCommandBuffer::CMD_RENDER:
	case CCommandBuffer::CMD_RENDER_TEX3D:
	case CCommandBuffer::CMD_RENDER_TILE_LAYER:
	case CCommandBuffer::CMD_RENDER_BORDER_TILE:
	case CCommandBuffer::CMD_RENDER_TEXT_CELLS:
		m_vpRenderCommands.push_back(pBaseCommand);
		return;
	case CCommandBuffer::CMD_SWAP:
		Cmd_Swap();
		return;
	case CCommandBuffer::CMD_TRY_SWAP_AND_READ_PIXEL:
		Cmd_ReadPixel(static_cast<const CCommandBuffer::SCommand_TrySwapAndReadPixel *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_TRY_SWAP_AND_SCREENSHOT:
		Cmd_Screenshot(static_cast<const CCommandBuffer::SCommand_TrySwapAndScreenshot *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_UPDATE_VIEWPORT:
		Cmd_UpdateViewport(static_cast<const CCommandBuffer::SCommand_Update_Viewport *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_VSYNC:
		*static_cast<const CCommandBuffer::SCommand_VSync *>(pBaseCommand)->m_pRetOk = true;
		return;
	case CCommandBuffer::CMD_MULTISAMPLING:
		*static_cast<const CCommandBuffer::SCommand_MultiSampling *>(pBaseCommand)->m_pRetMultiSamplingCount = 0;
		*static_cast<const CCommandBuffer::SCommand_MultiSampling *>(pBaseCommand)->m_pRetOk = true;
		return;
	case CCommandBuffer::CMD_CREATE_BUFFER_OBJECT:
		Cmd_CreateBufferObject(static_cast<const CCommandBuffer::SCommand_CreateBufferObject *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_RECREATE_BUFFER_OBJECT:
		Cmd_CreateBufferObject(static_cast<const CCommandBuffer::SCommand_RecreateBufferObject *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_UPDATE_BUFFER_OBJECT:
		Cmd_UpdateBufferObject(static_cast<const CCommandBuffer::SCommand_UpdateBufferObject *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_CREATE_BUFFER_CONTAINER:
		Flush();
		Cmd_CreateBufferContainer(static_cast<const CCommandBuffer::SCommand_CreateBufferContainer *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_DELETE_BUFFER_CONTAINER:
		Flush();
		m_vTileBuffers[static_cast<const CCommandBuffer::SCommand_DeleteBufferContainer *>(pBaseCommand)->m_BufferContainerIndex] = {};
		return;
	case CCommandBuffer::CMD_TEXTURE_CREATE:
		Flush();
		Cmd_TextureCreate(static_cast<const CCommandBuffer::SCommand_Texture_Create *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_TEXTURE_DESTROY:
		Flush();
		SetTexture(static_cast<const CCommandBuffer::SCommand_Texture_Destroy *>(pBaseCommand)->m_Slot, {});
		return;
	case CCommandBuffer::CMD_TEXT_TEXTURES_CREATE:
		Flush();
		Cmd_TextTexturesCreate(static_cast<const CCommandBuffer::SCommand_TextTextures_Create *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_TEXT_TEXTURES_DESTROY:
		Flush();
		SetTexture(static_cast<const CCommandBuffer::SCommand_TextTextures_Destroy *>(pBaseCommand)->m_Slot, {});
		SetTexture(static_cast<const CCommandBuffer::SCommand_TextTextures_Destroy *>(pBaseCommand)->m_SlotOutline, {});
		return;
	case CCommandBuffer::CMD_TEXT_TEXTURE_UPDATE:
		Flush();
		Cmd_TextTextureUpdate(static_cast<const CCommandBuffer::SCommand_TextTexture_Update *>(pBaseCommand));
		return;
	case CCommandBuffer::CMD_DELETE_BUFFER_OBJECT:
	case CCommandBuffer::CMD_INDICES_REQUIRED_NUM_NOTIFY:
	case CCommandBuffer::CMD_WINDOW_CREATE_NTF:
	case CCommandBuffer::CMD_WINDOW_DESTROY_NTF:
		return;
	default:
		if(!m_General.RunCommand(pBaseCommand))
			dbg_assert_failed("Unknown graphics command: %d", pBaseCommand->m_Cmd);
		return;
	}
}

void CCommandProcessor_Terminal::RunBuffer(CCommandBuffer *pBuffer)
{
	for(const CCommandBuffer::SCommand *pCommand = pBuffer->Head(); pCommand != nullptr; pCommand = pCommand->m_pNext)
		RunCommand(pCommand);
	// The commands are only valid until the buffer is reused
	Flush();
}

class CGraphicsBackend_Terminal : public CGraphicsBackend_Threaded
{
	IEngineTerminal *m_pTerminal;
	std::unique_ptr<CCommandProcessor_Terminal> m_pProcessor;
	std::atomic<uint64_t> m_TextureMemoryUsage = 0;
	TGLBackendReadPresentedImageData m_ReadPresentedImageDataFunc;
	TTwGraphicsGpuList m_GpuList;

public:
	CGraphicsBackend_Terminal(TTranslateFunc &&TranslateFunc, IEngineTerminal *pTerminal) :
		CGraphicsBackend_Threaded(std::move(TranslateFunc)), m_pTerminal(pTerminal) {}

	int Init(const char *pName, int *pScreen, int *pWidth, int *pHeight, int *pRefreshRate, int *pFsaaSamples, int Flags, int *pDesktopWidth, int *pDesktopHeight, int *pCurrentWidth, int *pCurrentHeight, IStorage *pStorage) override
	{
		GetViewportSize(*pCurrentWidth, *pCurrentHeight);
		*pDesktopWidth = *pCurrentWidth;
		*pDesktopHeight = *pCurrentHeight;
		m_pProcessor = std::make_unique<CCommandProcessor_Terminal>(m_pTerminal, *pCurrentWidth, *pCurrentHeight, &m_TextureMemoryUsage);
		m_ReadPresentedImageDataFunc = [this](uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vData) {
			return m_pProcessor->ReadPresentedImage(Width, Height, Format, vData);
		};
		StartProcessor(m_pProcessor.get());
		return 0;
	}

	int Shutdown() override
	{
		StopProcessor();
		m_pProcessor = nullptr;
		return 0;
	}

	uint64_t TextureMemoryUsage() const override { return m_TextureMemoryUsage; }
	uint64_t BufferMemoryUsage() const override { return 0; }
	uint64_t StreamedMemoryUsage() const override { return 0; }
	uint64_t StagingMemoryUsage() const override { return 0; }

	const TTwGraphicsGpuList &GetGpus() const override { return m_GpuList; }

	void GetVideoModes(CVideoMode *pModes, int MaxModes, int *pNumModes, float HiDPIScale, int MaxWindowWidth, int MaxWindowHeight, int Screen) override
	{
		*pNumModes = 1;
		GetCurrentVideoMode(pModes[0], HiDPIScale, MaxWindowWidth, MaxWindowHeight, Screen);
	}

	void GetCurrentVideoMode(CVideoMode &CurMode, float HiDPIScale, int MaxWindowWidth, int MaxWindowHeight, int Screen) override
	{
		GetViewportSize(CurMode.m_CanvasWidth, CurMode.m_CanvasHeight);
		CurMode.m_WindowWidth = CurMode.m_CanvasWidth;
		CurMode.m_WindowHeight = CurMode.m_CanvasHeight;
		CurMode.m_RefreshRate = 0;
	}

	int GetNumScreens() const override { return 1; }
	const char *GetScreenName(int Screen) const override { return m_pTerminal->Name(); }

	void Minimize() override {}
	void SetWindowParams(int FullscreenMode, bool IsBorderless) override {}
	bool SetWindowScreen(int Index, bool MoveToCenter, ivec2 *pDesktopSize) override { return false; }
	bool UpdateDisplayMode(int Index, ivec2 *pDesktopSize) override { return false; }
	int GetWindowScreen() override { return 0; }
	int WindowActive() override { return m_pTerminal->IsFocused() ? 1 : 0; }
	int WindowOpen() override { return 1; }
	void SetWindowGrab(bool Grab) override {}
	bool ResizeWindow(int w, int h, int RefreshRate) override { return false; }

	void GetViewportSize(int &w, int &h) override
	{
		w = m_pTerminal->Columns() * m_pTerminal->CellSize().x;
		h = m_pTerminal->Rows() * m_pTerminal->CellSize().y;
	}

	void GetDisplayCutoutInsets(int &Left, int &Right) override
	{
		Left = 0;
		Right = 0;
	}

	void NotifyWindow() override { m_pTerminal->Write("\a"); }
	bool IsScreenKeyboardShown() override { return false; }

	void WindowDestroyNtf(uint32_t WindowId) override {}
	void WindowCreateNtf(uint32_t WindowId) override {}

	bool GetDriverVersion(EGraphicsDriverAgeType DriverAgeType, int &Major, int &Minor, int &Patch, const char *&pName, EBackendType BackendType) override { return false; }

	bool IsConfigModernAPI() override { return true; }
	bool HasTileBuffering() override { return true; }
	bool Uses2DTextureArrays() override { return true; }
	bool HasTextureArraysSupport() override { return true; }

	const char *GetVendorString() override { return "DDNet"; }
	const char *GetVersionString() override { return m_pTerminal->Name(); }
	const char *GetRendererString() override { return "Terminal"; }

	TGLBackendReadPresentedImageData &GetReadPresentedImageDataFuncUnsafe() override { return m_ReadPresentedImageDataFunc; }

	std::optional<int> ShowMessageBox(const IGraphics::CMessageBox &MessageBox) override { return std::nullopt; }
};

IGraphicsBackend *CreateTerminalGraphicsBackend(TTranslateFunc &&TranslateFunc, IEngineTerminal *pTerminal)
{
	return new CGraphicsBackend_Terminal(std::move(TranslateFunc), pTerminal);
}
