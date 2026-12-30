#include "input_terminal.h"

#include <base/detect.h>
#include <base/str.h>
#include <base/time.h>

#include <engine/client/terminal/terminal.h>
#include <engine/graphics.h>
#include <engine/keys.h>
#include <engine/shared/config.h>
#include <engine/shared/protocol.h>

#include <SDL_hints.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>

using namespace std::chrono_literals;

// Keys are repeated after a longer delay for the first time
static constexpr std::chrono::nanoseconds FIRST_HOLD_TIME = 550ms;
static constexpr std::chrono::nanoseconds REPEAT_HOLD_TIME = 150ms;

class CModifierKeys
{
public:
	int m_Modifier;
	int m_LeftKey;
	int m_RightKey;
};

static constexpr CModifierKeys MODIFIER_KEYS[] = {
	{TerminalModifier::SHIFT, KEY_LSHIFT, KEY_RSHIFT},
	{TerminalModifier::ALT, KEY_LALT, KEY_RALT},
	{TerminalModifier::CTRL, KEY_LCTRL, KEY_RCTRL},
	{TerminalModifier::SUPER, KEY_LGUI, KEY_RGUI},
};

// CLineInput uses this one to move by words, also on macOS
static constexpr int WORD_MODIFIER = TerminalModifier::CTRL;

class CEditKey
{
public:
	int m_Modifiers;
	int m_Key;
	int m_NewModifiers;
	int m_NewKey;
	bool m_DeleteSelection;
};

// Keys that are used to edit text in other programs in the terminal
static constexpr CEditKey EDIT_KEYS[] = {
	{TerminalModifier::CTRL, KEY_U, TerminalModifier::SHIFT, KEY_HOME, true},
	{TerminalModifier::CTRL, KEY_W, WORD_MODIFIER, KEY_BACKSPACE, false},
	{TerminalModifier::ALT, KEY_BACKSPACE, WORD_MODIFIER, KEY_BACKSPACE, false},
	{TerminalModifier::ALT, KEY_LEFT, WORD_MODIFIER, KEY_LEFT, false},
	{TerminalModifier::ALT, KEY_RIGHT, WORD_MODIFIER, KEY_RIGHT, false},
	// Terminal.app sends these ones instead of the arrow keys
	{TerminalModifier::ALT, KEY_B, WORD_MODIFIER, KEY_LEFT, false},
	{TerminalModifier::ALT, KEY_F, WORD_MODIFIER, KEY_RIGHT, false},
};

static bool IsModifierKey(int Key)
{
	return std::any_of(std::begin(MODIFIER_KEYS), std::end(MODIFIER_KEYS), [Key](const CModifierKeys &Keys) { return Keys.m_LeftKey == Key || Keys.m_RightKey == Key; });
}

static bool IsMouseKey(int Key)
{
	return Key >= KEY_MOUSE_1 && Key <= KEY_MOUSE_9;
}

void CInput_Terminal::Init()
{
	// There is no window that could be focused
	SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
	CInput::Init();
}

int CInput_Terminal::Update()
{
	if(CInput::Update() != 0 || m_pTerminal->QuitRequested())
		return 1;

	if(m_pTerminal->UpdateSize())
		Graphics()->GotResized(0, 0, 0);

	for(const int Key : m_vReleaseKeys)
		ReleaseKey(Key);
	m_vReleaseKeys.clear();
	ReleaseExpiredKeys();

	const auto &&HandleText = [this](const char *pText) {
		if(m_TextInputActive)
			AddTextEvent(pText);
		else
			m_pTerminal->SetTypedCharacter(str_utf8_decode(&pText));
	};

	std::vector<CTerminalEvent> vNewEvents;
	m_pTerminal->TakeEvents(vNewEvents);
	std::move(vNewEvents.begin(), vNewEvents.end(), std::back_inserter(m_vEvents));

	// The state of the modifiers must not change until the key that was pressed with them is handled
	bool Pressed = false;
	size_t NumHandled = 0;
	for(; NumHandled < m_vEvents.size() && m_vReleaseKeys.empty(); NumHandled++)
	{
		const CTerminalEvent &Event = m_vEvents[NumHandled];
		switch(Event.m_Type)
		{
		case CTerminalEvent::EType::KEY:
		{
			if(Pressed && Event.m_Action == CTerminalEvent::EAction::RELEASE && IsModifierKey(Event.m_Key))
			{
				m_vEvents.erase(m_vEvents.begin(), m_vEvents.begin() + NumHandled);
				return 0;
			}
			Pressed |= Event.m_Action != CTerminalEvent::EAction::RELEASE && !IsModifierKey(Event.m_Key);
			const bool HasText = NumHandled + 1 < m_vEvents.size() && m_vEvents[NumHandled + 1].m_Type == CTerminalEvent::EType::TEXT;
			HandleKey(Event, HasText);
			// The text belongs to the same key
			if(HasText)
			{
				NumHandled++;
				HandleText(m_vEvents[NumHandled].m_Text.c_str());
			}
			break;
		}
		case CTerminalEvent::EType::TEXT:
			HandleText(Event.m_Text.c_str());
			break;
		case CTerminalEvent::EType::PASTE:
			HandlePaste(Event.m_Text);
			break;
		case CTerminalEvent::EType::MOUSE_POSITION:
			HandleMousePosition(Event);
			break;
		case CTerminalEvent::EType::FOCUS:
			m_MouseFocus = Event.m_vValues[0] != 0;
			if(!m_MouseFocus)
				ReleaseAllKeys();
			break;
		default:
			break;
		}
	}
	m_vEvents.erase(m_vEvents.begin(), m_vEvents.begin() + NumHandled);
	return 0;
}

void CInput_Terminal::Clear()
{
	CInput::Clear();
	m_pTerminal->SetTypedCharacter(0);
	m_FrameModifiers = 0;
}

void CInput_Terminal::ReleaseKey(int Key)
{
	if(KeyIsPressed(Key))
		AddKeyEvent(Key, IInput::FLAG_RELEASE);
}

void CInput_Terminal::ReleaseAllKeys()
{
	for(int Key = KEY_FIRST; Key < KEY_JOYSTICK_BUTTON_0; Key++)
		ReleaseKey(Key);
	m_vHeldKeys.clear();
}

void CInput_Terminal::ReleaseExpiredKeys()
{
	const std::chrono::nanoseconds Now = time_get_nanoseconds();
	for(const CHeldKey &HeldKey : m_vHeldKeys)
	{
		if(Now >= HeldKey.m_ReleaseTime)
			ReleaseKey(HeldKey.m_Key);
	}
	std::erase_if(m_vHeldKeys, [Now](const CHeldKey &HeldKey) { return Now >= HeldKey.m_ReleaseTime; });
}

void CInput_Terminal::UpdateModifiers(int Modifiers, int Key)
{
	if(IsModifierKey(Key))
		return;
	for(const CModifierKeys &Keys : MODIFIER_KEYS)
	{
		const bool Pressed = KeyIsPressed(Keys.m_LeftKey) || KeyIsPressed(Keys.m_RightKey);
		if((Modifiers & Keys.m_Modifier) == 0)
		{
			ReleaseKey(Keys.m_LeftKey);
			ReleaseKey(Keys.m_RightKey);
		}
		else if(!Pressed)
		{
			// The terminal does not report the modifiers as keys
			AddKeyEvent(Keys.m_LeftKey, IInput::FLAG_PRESS);
			m_vReleaseKeys.push_back(Keys.m_LeftKey);
		}
	}
}

void CInput_Terminal::HandleKey(const CTerminalEvent &Event, bool HasText)
{
	const int Key = Event.m_Key;
	if(Event.m_Action == CTerminalEvent::EAction::CLICK)
	{
		AddKeyEvent(Key, IInput::FLAG_PRESS | IInput::FLAG_RELEASE);
		return;
	}
	if(Event.m_Action == CTerminalEvent::EAction::RELEASE)
	{
		ReleaseKey(Key);
		return;
	}
	if(m_TextInputActive && !HasText && HandleEditKey(Event))
		return;
	if(IsMouseKey(Key))
	{
		if(Key == KEY_MOUSE_2)
			g_Config.m_TermRightClick = 1;
		if(!KeyIsPressed(Key))
			AddKeyEvent(Key, IInput::FLAG_PRESS);
		return;
	}

	if(m_pTerminal->ReportsKeyRelease())
	{
		if(!IsModifierKey(Key))
			m_FrameModifiers = Event.m_Modifiers;
		UpdateModifiers(Event.m_Modifiers, Key);
		// Not all terminals tell repeated keys apart from pressed keys
		AddKeyEvent(Key, IInput::FLAG_PRESS | (KeyIsPressed(Key) ? IInput::FLAG_REPEAT : 0));
		return;
	}

	const int Modifiers = HasText ? Event.m_Modifiers & ~TerminalModifier::SHIFT : Event.m_Modifiers;
	m_FrameModifiers = Modifiers;
	UpdateModifiers(Modifiers, Key);
	if(Modifiers != 0)
	{
		ReleaseKey(Key);
		AddKeyEvent(Key, IInput::FLAG_PRESS);
		m_vReleaseKeys.push_back(Key);
	}
	else if(m_TextInputActive)
	{
		AddKeyEvent(Key, IInput::FLAG_PRESS | IInput::FLAG_RELEASE);
	}
	else
	{
		HandleKeyWithoutRelease(Key);
	}
}

void CInput_Terminal::HandleKeyWithoutRelease(int Key)
{
	const std::chrono::nanoseconds Now = time_get_nanoseconds();
	// Only the key that was pressed last is repeated by the terminal
	for(CHeldKey &HeldKey : m_vHeldKeys)
	{
		if(HeldKey.m_Key != Key)
			HeldKey.m_ReleaseTime = Now + FIRST_HOLD_TIME;
	}

	const auto HeldKey = std::find_if(m_vHeldKeys.begin(), m_vHeldKeys.end(), [Key](const CHeldKey &Other) { return Other.m_Key == Key; });
	if(HeldKey == m_vHeldKeys.end())
	{
		AddKeyEvent(Key, IInput::FLAG_PRESS);
		m_vHeldKeys.push_back({Key, 1, Now, Now + FIRST_HOLD_TIME});
		return;
	}

	const bool Repeated = HeldKey->m_NumEvents > 1 && Now - HeldKey->m_LastEvent < REPEAT_HOLD_TIME;
	if(!Repeated)
		ReleaseKey(Key);
	AddKeyEvent(Key, IInput::FLAG_PRESS | (Repeated ? IInput::FLAG_REPEAT : 0));
	HeldKey->m_NumEvents++;
	HeldKey->m_LastEvent = Now;
	HeldKey->m_ReleaseTime = Now + (Repeated ? REPEAT_HOLD_TIME : FIRST_HOLD_TIME);
}

bool CInput_Terminal::HandleEditKey(const CTerminalEvent &Event)
{
	const CEditKey *pEditKey = std::find_if(std::begin(EDIT_KEYS), std::end(EDIT_KEYS), [&](const CEditKey &EditKey) {
		return Event.m_Key == EditKey.m_Key && Event.m_Modifiers == EditKey.m_Modifiers;
	});
	if(pEditKey == std::end(EDIT_KEYS))
		return false;
	m_FrameModifiers = pEditKey->m_NewModifiers;
	UpdateModifiers(pEditKey->m_NewModifiers, pEditKey->m_NewKey);
	AddKeyEvent(pEditKey->m_NewKey, IInput::FLAG_PRESS | IInput::FLAG_RELEASE);
	if(pEditKey->m_DeleteSelection)
		AddKeyEvent(KEY_BACKSPACE, IInput::FLAG_PRESS | IInput::FLAG_RELEASE);
	return true;
}

void CInput_Terminal::HandleMousePosition(const CTerminalEvent &Event)
{
	const vec2 Position = m_pTerminal->MousePosition(Event);
	m_MouseDelta += Position - m_MousePosition;
	m_MousePosition = Position;
	// The button was released outside of the terminal
	if(Event.m_NoButtons)
	{
		for(int Key = KEY_MOUSE_1; Key <= KEY_MOUSE_9; Key++)
			ReleaseKey(Key);
	}
}

void CInput_Terminal::HandlePaste(const std::string &Text)
{
	if(m_TextInputActive)
	{
		m_Clipboard = Text;
		for(const int Key : {KEY_LCTRL, KEY_V})
		{
			AddKeyEvent(Key, IInput::FLAG_PRESS);
			m_vReleaseKeys.push_back(Key);
		}
		return;
	}

	// Terminals paste the path of files that are dropped on them
	std::string Path;
	for(const char Character : Text)
	{
		if(Character != '\\' && Character != '\'' && Character != '"' && Character != '\n' && Character != '\r')
			Path += Character;
	}
	Path.erase(Path.find_last_not_of(' ') + 1);
	str_copy(m_aDropFile, Path.c_str());
}

bool CInput_Terminal::MouseRelative(float *pX, float *pY)
{
	if(!m_MouseFocus || !m_InputGrabbed)
		return false;
	*pX = m_MouseDelta.x;
	*pY = m_MouseDelta.y;
	m_MouseDelta = vec2(0.0f, 0.0f);
	return *pX != 0.0f || *pY != 0.0f;
}

void CInput_Terminal::MouseModeRelative()
{
	m_InputGrabbed = true;
	m_MouseDelta = vec2(0.0f, 0.0f);
}

vec2 CInput_Terminal::NativeMousePos() const
{
	const vec2 TerminalSize = vec2(m_pTerminal->Columns(), m_pTerminal->Rows()) * vec2(m_pTerminal->CellSize().x, m_pTerminal->CellSize().y);
	return m_MousePosition / TerminalSize * vec2(Graphics()->WindowWidth(), Graphics()->WindowHeight());
}

bool CInput_Terminal::NativeMousePressed(int Index) const
{
	static constexpr int BUTTON_KEYS[] = {KEY_MOUSE_1, KEY_MOUSE_3, KEY_MOUSE_2};
	return Index >= 1 && Index <= (int)std::size(BUTTON_KEYS) && KeyIsPressed(BUTTON_KEYS[Index - 1]);
}

void CInput_Terminal::SetClipboardText(const char *pText)
{
	m_Clipboard = pText;
	m_pTerminal->SetClipboard(pText);
#if defined(CONF_PLATFORM_MACOS)
	// iTerm2 does not allow access to the clipboard by default
	if(getenv("SSH_CONNECTION") == nullptr)
	{
		FILE *pPipe = popen("pbcopy", "w");
		if(pPipe != nullptr)
		{
			fputs(pText, pPipe);
			pclose(pPipe);
		}
	}
#endif
}
