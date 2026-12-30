#ifndef ENGINE_CLIENT_INPUT_TERMINAL_H
#define ENGINE_CLIENT_INPUT_TERMINAL_H

#include "input.h"

#include <engine/client/terminal/terminal_input.h>

#include <chrono>
#include <string>
#include <vector>

class IEngineTerminal;

// Uses the keyboard and mouse of the terminal, SDL is only used for controllers
class CInput_Terminal : public CInput
{
	// A key for which the terminal does not report when it is released
	class CHeldKey
	{
	public:
		int m_Key;
		int m_NumEvents;
		std::chrono::nanoseconds m_LastEvent;
		std::chrono::nanoseconds m_ReleaseTime;
	};

	IEngineTerminal *m_pTerminal;
	std::vector<CTerminalEvent> m_vEvents;
	std::vector<int> m_vReleaseKeys; // released in the next update
	std::vector<CHeldKey> m_vHeldKeys;
	vec2 m_MousePosition = vec2(0.0f, 0.0f);
	vec2 m_MouseDelta = vec2(0.0f, 0.0f);
	bool m_TextInputActive = false;
	int m_FrameModifiers = 0; // of the last key that was pressed in this frame
	std::string m_Clipboard;

	void ReleaseKey(int Key);
	void ReleaseAllKeys();
	void ReleaseExpiredKeys();
	void UpdateModifiers(int Modifiers, int Key);
	void HandleKey(const CTerminalEvent &Event, bool HasText);
	void HandleKeyWithoutRelease(int Key);
	bool HandleEditKey(const CTerminalEvent &Event);
	void HandleMousePosition(const CTerminalEvent &Event);
	void HandlePaste(const std::string &Text);

public:
	explicit CInput_Terminal(IEngineTerminal *pTerminal) :
		m_pTerminal(pTerminal) {}

	void Init() override;
	int Update() override;
	void Clear() override;

	bool ModifierIsPressed() const override { return CInput::ModifierIsPressed() || (m_FrameModifiers & (TerminalModifier::CTRL | TerminalModifier::SUPER)) != 0; }
	bool ShiftIsPressed() const override { return CInput::ShiftIsPressed() || (m_FrameModifiers & TerminalModifier::SHIFT) != 0; }
	bool AltIsPressed() const override { return CInput::AltIsPressed() || (m_FrameModifiers & TerminalModifier::ALT) != 0; }

	bool MouseRelative(float *pX, float *pY) override;
	void MouseModeAbsolute() override { m_InputGrabbed = false; }
	void MouseModeRelative() override;
	bool MouseIsAbsolute() const override { return true; }
	vec2 NativeMousePos() const override;
	bool NativeMousePressed(int Index) const override;

	std::string GetClipboardText() override { return m_Clipboard; }
	void SetClipboardText(const char *pText) override;

	void StartTextInput() override { m_TextInputActive = true; }
	void StopTextInput() override { m_TextInputActive = false; }
	void EnsureScreenKeyboardShown() override {}
	void SetCompositionWindowPosition(float X, float Y, float H) override {}
};

#endif
