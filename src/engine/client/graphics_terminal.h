#ifndef ENGINE_CLIENT_GRAPHICS_TERMINAL_H
#define ENGINE_CLIENT_GRAPHICS_TERMINAL_H

#include "graphics_threaded.h"

class IEngineTerminal;

// Draws to the cells of a terminal instead of a window. The settings of the
// window are not used and not changed.
class CGraphics_Terminal : public CGraphics_Threaded
{
	static constexpr int OFFSCREEN_HEIGHT = 1080;

	IEngineTerminal *m_pTerminal;

	void UpdateSize();
	IGraphicsBackend *CreateBackend() override;
	void AdjustViewport(bool SendViewportChangeToBackend) override {}

public:
	explicit CGraphics_Terminal(IEngineTerminal *pTerminal) :
		m_pTerminal(pTerminal) {}

	int Init() override;

	void SetOffscreen(bool Offscreen);
	bool ScreenshotRequested() const { return m_DoScreenshot; }
	void Swap() override;

	void SetWindowParams(int FullscreenMode, bool IsBorderless) override {}
	bool SetWindowScreen(int Index, bool MoveToCenter) override { return false; }
	bool SwitchWindowScreen(int Index, bool MoveToCenter) override { return false; }
	void Move(int x, int y) override {}
	bool Resize(int w, int h, int RefreshRate) override { return false; }
	void ResizeToScreen() override {}
	void GotResized(int w, int h, int RefreshRate) override;
	bool SetVSync(bool State) override { return true; }
	bool SetMultiSampling(uint32_t ReqMultiSamplingCount, uint32_t &MultiSamplingCountBackend) override { return false; }

	void QuadsText(float x, float y, float Size, const char *pText) override;
	void RenderTextCells(const CTextCell *pCells, size_t NumCells) override;
};

#endif
