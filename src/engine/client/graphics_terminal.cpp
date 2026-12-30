#include "graphics_terminal.h"

#include <engine/client/backend/terminal/backend_terminal.h>
#include <engine/client/backend/terminal/rasterizer.h>
#include <engine/client/terminal/terminal.h>
#include <engine/shared/video.h>

#include <game/localization.h>

#include <algorithm>
#include <cmath>
#include <vector>

IGraphicsBackend *CGraphics_Terminal::CreateBackend()
{
	return CreateTerminalGraphicsBackend(Localize, m_pTerminal);
}

int CGraphics_Terminal::Init()
{
	const int Result = CGraphics_Threaded::Init();
	m_ScreenHiDPIScale = 1.0f;
	m_ScreenRefreshRate = 0;
	return Result;
}

void CGraphics_Terminal::GotResized(int w, int h, int RefreshRate)
{
#if defined(CONF_VIDEORECORDER)
	// The size of videos is fixed, also while they are paused
	if(IVideo::Current())
		return;
#endif
	UpdateSize();
}

void CGraphics_Terminal::SetOffscreen(bool Offscreen)
{
	if(Offscreen == m_pTerminal->IsOffscreen())
		return;
	m_pTerminal->SetOffscreen(Offscreen);
	UpdateSize();
}

void CGraphics_Terminal::Swap()
{
	// The next frame has to be rendered for the screenshot
	const bool Postpone = m_DoScreenshot && !m_pTerminal->IsOffscreen();
	if(Postpone)
		m_DoScreenshot = false;
	CGraphics_Threaded::Swap();
	if(Postpone)
		m_DoScreenshot = true;
}

void CGraphics_Terminal::UpdateSize()
{
	m_pBackend->GetViewportSize(m_ScreenWidth, m_ScreenHeight);
	if(m_pTerminal->IsOffscreen())
	{
		// The width of videos has to be even
		m_ScreenWidth = OFFSCREEN_HEIGHT * m_ScreenWidth / m_ScreenHeight / 2 * 2;
		m_ScreenHeight = OFFSCREEN_HEIGHT;
	}
	m_DrawableWidth = m_ScreenWidth;
	m_DrawableHeight = m_ScreenHeight;
	UpdateViewport(0, 0, m_ScreenWidth, m_ScreenHeight, true);
	KickCommandBuffer();
	WaitForIdle();
	for(const WINDOW_RESIZE_FUNC &ResizeListener : m_vResizeListeners)
		ResizeListener();
}

void CGraphics_Terminal::QuadsText(float x, float y, float Size, const char *pText)
{
	if(m_pTerminal->IsOffscreen())
	{
		CGraphics_Threaded::QuadsText(x, y, Size, pText);
		return;
	}

	const CScreenRect Screen = GetScreen();
	const vec2 Position = (vec2(x, y + Size / 2.0f) - Screen.m_TopLeft) / Screen.Size() * vec2(m_pTerminal->Columns(), m_pTerminal->Rows());
	CTextCell Cell;
	Cell.m_Column = std::floor(Position.x);
	Cell.m_Row = std::floor(Position.y);
	Cell.m_Color = ColorRGBA(m_aColor[0].r, m_aColor[0].g, m_aColor[0].b, m_aColor[0].a).Multiply(1.0f / 255.0f);
	std::vector<CTextCell> vCells;
	for(; *pText != '\0'; pText++)
	{
		Cell.m_Char = *pText >= ' ' && *pText <= '~' ? *pText : '?';
		vCells.push_back(Cell);
		Cell.m_Column++;
	}
	RenderTextCells(vCells.data(), vCells.size());
}

void CGraphics_Terminal::RenderTextCells(const CTextCell *pCells, size_t NumCells)
{
	static constexpr size_t MAX_CELLS = 4096;
	while(NumCells > 0)
	{
		const size_t NumCommandCells = std::min(NumCells, MAX_CELLS);
		const size_t Size = NumCommandCells * sizeof(CCommandBuffer::CTextCell);
		CCommandBuffer::SCommand_RenderTextCells Cmd;
		Cmd.m_State = m_State;
		Cmd.m_NumCells = NumCommandCells;
		Cmd.m_pCells = static_cast<CCommandBuffer::CTextCell *>(AllocCommandBufferData(Size));
		const auto &&CopyCells = [&]() {
			for(size_t i = 0; i < NumCommandCells; i++)
			{
				const CTextCell &Cell = pCells[i];
				Cmd.m_pCells[i] = {Cell.m_Column, Cell.m_Row, Cell.m_Char, {Cell.m_aCombining[0], Cell.m_aCombining[1]}, CRasterizer::PackColor(Cell.m_Color), Cell.m_Attributes};
			}
		};
		CopyCells();
		AddCmd(Cmd, [&] {
			Cmd.m_pCells = static_cast<CCommandBuffer::CTextCell *>(m_pCommandBuffer->AllocData(Size));
			if(Cmd.m_pCells == nullptr)
				return false;
			CopyCells();
			return true;
		});
		pCells += NumCommandCells;
		NumCells -= NumCommandCells;
	}
}
