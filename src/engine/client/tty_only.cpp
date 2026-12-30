// Replaces the files that need SDL and graphics libraries if the client is only built for terminals

#include "graphics_threaded.h"
#include "sound.h"

#include <base/dbg.h>

#include <engine/graphics.h>
#include <engine/input.h>

#include <cstdio>

IGraphicsBackend *CreateGraphicsBackend(TTranslateFunc &&TranslateFunc)
{
	dbg_assert_failed("CGraphics_Terminal has its own backend");
}

IEngineInput *CreateEngineInput()
{
	dbg_assert_failed("CInput_Terminal has to be used");
}

std::optional<int> ShowMessageBoxWithoutGraphics(const IGraphics::CMessageBox &MessageBox)
{
	fprintf(stderr, "%s: %s\n", MessageBox.m_pTitle, MessageBox.m_pMessage);
	return std::nullopt;
}

// Sound can still be recorded in videos
bool CSound::InitDevices() { return true; }
void CSound::OpenFirstDevice() {}
void CSound::ShutdownDevices() {}
void CSound::UpdateDevice() {}
void CSound::PauseAudioDevice() {}
void CSound::UnpauseAudioDevice() {}
