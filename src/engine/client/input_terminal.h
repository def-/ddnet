#ifndef ENGINE_CLIENT_INPUT_TERMINAL_H
#define ENGINE_CLIENT_INPUT_TERMINAL_H

#include <engine/client/terminal/terminal_held_keys.h>
#include <engine/client/terminal/terminal_input.h>

#include <string>
#include <vector>

#if defined(CONF_TTY_ONLY)
#include "input_base.h"
using CTerminalInputBase = CInputBase;
#else
#include "input.h"
using CTerminalInputBase = CInput; // for controllers
#endif

class IEngineTerminal;

// Uses the keyboard and mouse of the terminal
class CInput_Terminal : public CTerminalInputBase
{
	IEngineTerminal *m_pTerminal;
	std::vector<CTerminalEvent> m_vEvents;
	std::vector<int> m_vReleaseKeys; // released in the next update
	CTerminalHeldKeys m_HeldKeys; // only used if the terminal does not report when keys are released
	vec2 m_MousePosition = vec2(0.0f, 0.0f);
	vec2 m_MouseDelta = vec2(0.0f, 0.0f);
	bool m_TextInputActive = false;
	int m_FrameModifiers = 0; // of the last key that was pressed in this frame
	std::string m_Clipboard;

	void ReleaseKey(int Key);
	void ReleaseAllKeys();
	void UpdateModifiers(int Modifiers, int Key);
	void HandleKey(const CTerminalEvent &Event, bool HasText);
	void HandleChanges(const std::vector<CTerminalHeldKeys::CChange> &vChanges);
	bool HandleEditKey(const CTerminalEvent &Event);
	void HandleMousePosition(const CTerminalEvent &Event);
	void HandlePaste(const std::string &Text);

public:
	explicit CInput_Terminal(IEngineTerminal *pTerminal) :
		m_pTerminal(pTerminal) {}

	int Update() override;
	void Clear() override;

	bool ModifierIsPressed() const override { return CTerminalInputBase::ModifierIsPressed() || (m_FrameModifiers & (TerminalModifier::CTRL | TerminalModifier::SUPER)) != 0; }
	bool ShiftIsPressed() const override { return CTerminalInputBase::ShiftIsPressed() || (m_FrameModifiers & TerminalModifier::SHIFT) != 0; }
	bool AltIsPressed() const override { return CTerminalInputBase::AltIsPressed() || (m_FrameModifiers & TerminalModifier::ALT) != 0; }

	bool ReportsKeyRelease() const override;
	void HoldKey(int Key) override { m_HeldKeys.Hold(Key); }
	void ReleaseHeldKey(int Key) override;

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
