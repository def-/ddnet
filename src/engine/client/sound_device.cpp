#include "sound.h"

#include <base/dbg.h>
#include <base/log.h>
#include <base/mem.h>

#include <engine/shared/config.h>
#if defined(CONF_VIDEORECORDER)
#include <engine/shared/video.h>
#endif

#include <SDL.h>

static void SdlCallback(void *pUser, Uint8 *pStream, int Len)
{
	CSound *pSound = static_cast<CSound *>(pUser);

#if defined(CONF_VIDEORECORDER)
	if(!(IVideo::Current() && g_Config.m_ClVideoSndEnable))
	{
		pSound->Mix((short *)pStream, Len / sizeof(short) / 2);
	}
	else
	{
		mem_zero(pStream, Len);
	}
#else
	pSound->Mix((short *)pStream, Len / sizeof(short) / 2);
#endif
}

int CSound::HandleAudioDeviceEvent(void *pUser, SDL_Event *pEvent)
{
	if((pEvent->type == SDL_AUDIODEVICEADDED || pEvent->type == SDL_AUDIODEVICEREMOVED) && !pEvent->adevice.iscapture)
	{
		static_cast<CSound *>(pUser)->m_DeviceChanged.store(true, std::memory_order_relaxed);
	}
	return 0;
}

bool CSound::InitDevices()
{
	if(SDL_InitSubSystem(SDL_INIT_AUDIO) < 0)
	{
		log_error("sound", "Unable to init SDL audio: %s", SDL_GetError());
		return false;
	}
	return true;
}

void CSound::OpenFirstDevice()
{
	SDL_AddEventWatch(HandleAudioDeviceEvent, this);
	if(OpenDevice(true))
	{
		log_info("sound", "Sound init successful using audio driver '%s'", SDL_GetCurrentAudioDriver());
	}
	else
	{
		log_error("sound", "Unable to open audio device (%s), waiting for one to become available", SDL_GetError());
	}
}

void CSound::ShutdownDevices()
{
	SDL_DelEventWatch(HandleAudioDeviceEvent, this);
	CloseDevice();
	SDL_QuitSubSystem(SDL_INIT_AUDIO);
}

bool CSound::OpenDevice(bool AllowFrequencyChange)
{
	dbg_assert(m_Device == 0, "Audio device already open");

	SDL_AudioSpec Format = {};
	Format.freq = m_MixingRate;
	Format.format = AUDIO_S16;
	Format.channels = 2;
	Format.samples = m_DeviceFrames;
	Format.callback = SdlCallback;
	Format.userdata = this;
	SDL_AudioSpec FormatOut;
	m_Device = SDL_OpenAudioDevice(nullptr, 0, &Format, &FormatOut, AllowFrequencyChange ? SDL_AUDIO_ALLOW_FREQUENCY_CHANGE : 0);
	if(m_Device == 0)
		return false;

	if(AllowFrequencyChange)
	{
		// Samples are converted to this rate when they are loaded, so later devices are asked for it
		m_MixingRate = FormatOut.freq;
	}
	SDL_PauseAudioDevice(m_Device, m_DevicePaused ? 1 : 0);
	return true;
}

void CSound::CloseDevice()
{
	if(m_Device == 0)
		return;

	SDL_CloseAudioDevice(m_Device);
	m_Device = 0;
}

void CSound::UpdateDevice()
{
	if(!m_SoundEnabled)
		return;

	if(m_Device != 0)
	{
		if(SDL_GetAudioDeviceStatus(m_Device) != SDL_AUDIO_STOPPED)
			return;
		log_info("sound", "Audio device was disconnected");
		CloseDevice();
	}

	// Opening the device when the system has none blocks for up to eight seconds
	// in SDL's WASAPI backend, which would stall the main loop
	if(SDL_GetNumAudioDevices(0) <= 0)
		return;

	if(!m_DeviceChanged.exchange(false, std::memory_order_relaxed))
		return;

	if(OpenDevice(false))
	{
		log_info("sound", "Audio device connected, using audio driver '%s'", SDL_GetCurrentAudioDriver());
	}
}

void CSound::PauseAudioDevice()
{
	m_DevicePaused = true;
	if(m_Device != 0)
	{
		SDL_PauseAudioDevice(m_Device, 1);
	}
}

void CSound::UnpauseAudioDevice()
{
	m_DevicePaused = false;
	if(m_Device != 0)
	{
		SDL_PauseAudioDevice(m_Device, 0);
	}
}
