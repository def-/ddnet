#include "terminal_input.h"

#include <base/dbg.h>
#include <base/math.h>
#include <base/str.h>

#include <engine/keys.h>

#include <algorithm>
#include <iterator>

static constexpr char ESCAPE = '\x1b';
static constexpr char BELL = '\x07';
static constexpr std::string_view PASTE_END = "\x1b[201~";

class CKeyMapping
{
public:
	int m_Code;
	int m_Key;
};

static constexpr CKeyMapping FUNCTIONAL_KEYS[] = {
	{57358, KEY_CAPSLOCK},
	{57359, KEY_SCROLLLOCK},
	{57360, KEY_NUMLOCKCLEAR},
	{57361, KEY_PRINTSCREEN},
	{57362, KEY_PAUSE},
	{57363, KEY_APPLICATION},
	{57376, KEY_F13},
	{57377, KEY_F14},
	{57378, KEY_F15},
	{57379, KEY_F16},
	{57380, KEY_F17},
	{57381, KEY_F18},
	{57382, KEY_F19},
	{57383, KEY_F20},
	{57384, KEY_F21},
	{57385, KEY_F22},
	{57386, KEY_F23},
	{57387, KEY_F24},
	{57399, KEY_KP_0},
	{57400, KEY_KP_1},
	{57401, KEY_KP_2},
	{57402, KEY_KP_3},
	{57403, KEY_KP_4},
	{57404, KEY_KP_5},
	{57405, KEY_KP_6},
	{57406, KEY_KP_7},
	{57407, KEY_KP_8},
	{57408, KEY_KP_9},
	{57409, KEY_KP_PERIOD},
	{57410, KEY_KP_DIVIDE},
	{57411, KEY_KP_MULTIPLY},
	{57412, KEY_KP_MINUS},
	{57413, KEY_KP_PLUS},
	{57414, KEY_KP_ENTER},
	{57415, KEY_KP_EQUALS},
	{57416, KEY_KP_COMMA},
	{57417, KEY_KP_4},
	{57418, KEY_KP_6},
	{57419, KEY_KP_8},
	{57420, KEY_KP_2},
	{57421, KEY_KP_9},
	{57422, KEY_KP_3},
	{57423, KEY_KP_7},
	{57424, KEY_KP_1},
	{57425, KEY_KP_0},
	{57426, KEY_KP_PERIOD},
	{57427, KEY_KP_5},
	{57441, KEY_LSHIFT},
	{57442, KEY_LCTRL},
	{57443, KEY_LALT},
	{57444, KEY_LGUI},
	{57447, KEY_RSHIFT},
	{57448, KEY_RCTRL},
	{57449, KEY_RALT},
	{57450, KEY_RGUI},
	{57453, KEY_RALT},
};

static constexpr CKeyMapping TILDE_KEYS[] = {
	{1, KEY_HOME},
	{2, KEY_INSERT},
	{3, KEY_DELETE},
	{4, KEY_END},
	{5, KEY_PAGEUP},
	{6, KEY_PAGEDOWN},
	{7, KEY_HOME},
	{8, KEY_END},
	{11, KEY_F1},
	{12, KEY_F2},
	{13, KEY_F3},
	{14, KEY_F4},
	{15, KEY_F5},
	{17, KEY_F6},
	{18, KEY_F7},
	{19, KEY_F8},
	{20, KEY_F9},
	{21, KEY_F10},
	{23, KEY_F11},
	{24, KEY_F12},
	{25, KEY_F13},
	{26, KEY_F14},
	{28, KEY_F15},
	{29, KEY_APPLICATION},
	{31, KEY_F17},
	{32, KEY_F18},
	{33, KEY_F19},
	{34, KEY_F20},
	{57427, KEY_KP_5},
};

static constexpr CKeyMapping LETTER_KEYS[] = {
	{'A', KEY_UP},
	{'B', KEY_DOWN},
	{'C', KEY_RIGHT},
	{'D', KEY_LEFT},
	{'E', KEY_KP_5},
	{'F', KEY_END},
	{'H', KEY_HOME},
	{'P', KEY_F1},
	{'Q', KEY_F2},
	{'R', KEY_F3},
	{'S', KEY_F4},
	{'M', KEY_KP_ENTER},
};

static constexpr CKeyMapping CHARACTER_KEYS[] = {
	{8, KEY_BACKSPACE},
	{'\t', KEY_TAB},
	{'\r', KEY_RETURN},
	{ESCAPE, KEY_ESCAPE},
	{127, KEY_BACKSPACE},
	{' ', KEY_SPACE},
	{'0', KEY_0},
	{')', KEY_0},
	{'!', KEY_1},
	{'@', KEY_2},
	{'#', KEY_3},
	{'$', KEY_4},
	{'%', KEY_5},
	{'^', KEY_6},
	{'&', KEY_7},
	{'*', KEY_8},
	{'(', KEY_9},
	{'-', KEY_MINUS},
	{'_', KEY_MINUS},
	{'=', KEY_EQUALS},
	{'+', KEY_EQUALS},
	{'[', KEY_LEFTBRACKET},
	{'{', KEY_LEFTBRACKET},
	{']', KEY_RIGHTBRACKET},
	{'}', KEY_RIGHTBRACKET},
	{'\\', KEY_BACKSLASH},
	{'|', KEY_BACKSLASH},
	{';', KEY_SEMICOLON},
	{':', KEY_SEMICOLON},
	{'\'', KEY_APOSTROPHE},
	{'"', KEY_APOSTROPHE},
	{'`', KEY_GRAVE},
	{'~', KEY_GRAVE},
	{',', KEY_COMMA},
	{'<', KEY_COMMA},
	{'.', KEY_PERIOD},
	{'>', KEY_PERIOD},
	{'/', KEY_SLASH},
	{'?', KEY_SLASH},
	{0xA7, KEY_NONUSBACKSLASH},
	{0xB1, KEY_NONUSBACKSLASH},
};

template<size_t N>
static int FindKey(const CKeyMapping (&aMappings)[N], int Code)
{
	const CKeyMapping *pMapping = std::find_if(std::begin(aMappings), std::end(aMappings), [Code](const CKeyMapping &Mapping) { return Mapping.m_Code == Code; });
	return pMapping != std::end(aMappings) ? pMapping->m_Key : KEY_UNKNOWN;
}

int CTerminalInputParser::KeyFromCodepoint(int Codepoint)
{
	if(Codepoint >= 'a' && Codepoint <= 'z')
		return KEY_A + Codepoint - 'a';
	if(Codepoint >= 'A' && Codepoint <= 'Z')
		return KEY_A + Codepoint - 'A';
	if(Codepoint >= '1' && Codepoint <= '9')
		return KEY_1 + Codepoint - '1';
	if(Codepoint >= 57344 && Codepoint < 63744)
		return FindKey(FUNCTIONAL_KEYS, Codepoint);
	return FindKey(CHARACTER_KEYS, Codepoint);
}

static void AppendCodepoint(std::string &Text, int Codepoint)
{
	char aBuf[8];
	const int Length = str_utf8_encode(aBuf, Codepoint);
	Text.append(aBuf, Length);
}

static bool IsPrintable(int Codepoint)
{
	return Codepoint >= ' ' && Codepoint != 127 && !(Codepoint >= 0x80 && Codepoint < 0xA0) && !(Codepoint >= 57344 && Codepoint < 63744);
}

static CTerminalEvent KeyEvent(int Key, CTerminalEvent::EAction Action, int Modifiers)
{
	CTerminalEvent Event;
	Event.m_Type = CTerminalEvent::EType::KEY;
	Event.m_Key = Key;
	Event.m_Action = Action;
	Event.m_Modifiers = Modifiers;
	return Event;
}

static CTerminalEvent TextEvent(std::string &&Text)
{
	CTerminalEvent Event;
	Event.m_Type = CTerminalEvent::EType::TEXT;
	Event.m_Text = std::move(Text);
	return Event;
}

static std::vector<std::vector<int>> ParseParameters(std::string_view Parameters)
{
	std::vector<std::vector<int>> vvResult(1, std::vector<int>(1, -1));
	for(const char Character : Parameters)
	{
		if(Character == ';')
		{
			vvResult.emplace_back(1, -1);
		}
		else if(Character == ':')
		{
			vvResult.back().push_back(-1);
		}
		else if(Character >= '0' && Character <= '9')
		{
			int &Value = vvResult.back().back();
			Value = std::min(std::max(Value, 0) * 10 + (Character - '0'), 10'000'000);
		}
	}
	return vvResult;
}

static int Parameter(const std::vector<std::vector<int>> &vvParameters, size_t Index, size_t SubIndex, int Default)
{
	if(Index >= vvParameters.size() || SubIndex >= vvParameters[Index].size() || vvParameters[Index][SubIndex] < 0)
		return Default;
	return vvParameters[Index][SubIndex];
}

static int ParseModifiers(const std::vector<std::vector<int>> &vvParameters)
{
	const int Encoded = Parameter(vvParameters, 1, 0, 1) - 1;
	return Encoded & (TerminalModifier::SHIFT | TerminalModifier::ALT | TerminalModifier::CTRL | TerminalModifier::SUPER);
}

static CTerminalEvent::EAction ParseAction(const std::vector<std::vector<int>> &vvParameters)
{
	switch(Parameter(vvParameters, 1, 1, 1))
	{
	case 2: return CTerminalEvent::EAction::REPEAT;
	case 3: return CTerminalEvent::EAction::RELEASE;
	default: return CTerminalEvent::EAction::PRESS;
	}
}

void CTerminalInputParser::Feed(const char *pData, size_t Size, std::vector<CTerminalEvent> &vEvents)
{
	m_Buffer.append(pData, Size);
	const std::string_view Input = m_Buffer;
	size_t Position = 0;
	while(Position < Input.size())
	{
		const std::string_view Remaining = Input.substr(Position);
		const size_t Length = m_InPaste ? ParsePaste(Remaining, vEvents) : Parse(Remaining, vEvents);
		if(Length == 0)
			break;
		Position += Length;
	}
	m_Buffer.erase(0, Position);
	if(m_Buffer.size() > MAX_SEQUENCE_LENGTH)
		m_Buffer.clear();
}

void CTerminalInputParser::Flush(std::vector<CTerminalEvent> &vEvents)
{
	if(m_InPaste || m_Buffer.empty())
		return;
	if(m_Buffer[0] == ESCAPE)
	{
		if(m_Buffer.size() == 1)
			vEvents.push_back(KeyEvent(KEY_ESCAPE, CTerminalEvent::EAction::PRESS, 0));
		else if(m_Buffer.size() == 2)
			ParseCharacter(std::string_view(m_Buffer).substr(1), TerminalModifier::ALT, vEvents);
	}
	m_Buffer.clear();
}

size_t CTerminalInputParser::Parse(std::string_view Input, std::vector<CTerminalEvent> &vEvents)
{
	if(Input[0] != ESCAPE)
		return ParseCharacter(Input, 0, vEvents);
	if(Input.size() < 2)
		return 0;

	switch(Input[1])
	{
	case '[':
		return ParseControlSequence(Input, vEvents);
	case 'O':
	{
		// Konsole sends the modifiers as digit before the letter
		const bool HasModifiers = Input.size() >= 3 && Input[2] >= '2' && Input[2] <= '8';
		const size_t Length = HasModifiers ? 4 : 3;
		if(Input.size() < Length)
			return 0;
		const int Key = FindKey(LETTER_KEYS, Input[Length - 1]);
		if(Key != KEY_UNKNOWN)
			vEvents.push_back(KeyEvent(Key, CTerminalEvent::EAction::PRESS, HasModifiers ? Input[2] - '1' : 0));
		return Length;
	}
	case ']':
	case 'P':
	case '_':
	case '^':
	case 'X':
		return ParseString(Input, vEvents);
	case ESCAPE:
		vEvents.push_back(KeyEvent(KEY_ESCAPE, CTerminalEvent::EAction::PRESS, 0));
		return 1;
	default:
	{
		const size_t Length = ParseCharacter(Input.substr(1), TerminalModifier::ALT, vEvents);
		return Length == 0 ? 0 : Length + 1;
	}
	}
}

size_t CTerminalInputParser::ParsePaste(std::string_view Input, std::vector<CTerminalEvent> &vEvents)
{
	const size_t End = Input.find(PASTE_END);
	if(End != std::string_view::npos)
	{
		m_PasteText.append(Input.substr(0, End));
		CTerminalEvent Event;
		Event.m_Type = CTerminalEvent::EType::PASTE;
		Event.m_Text = std::move(m_PasteText);
		vEvents.push_back(std::move(Event));
		m_PasteText.clear();
		m_InPaste = false;
		return End + PASTE_END.size();
	}

	// The end of the input could be the first part of the marker
	const size_t Escape = Input.rfind(ESCAPE);
	const size_t Length = Escape != std::string_view::npos && Input.size() - Escape < PASTE_END.size() ? Escape : Input.size();
	m_PasteText.append(Input.substr(0, Length));
	return Length;
}

size_t CTerminalInputParser::ParseControlSequence(std::string_view Input, std::vector<CTerminalEvent> &vEvents)
{
	size_t Position = 2;
	const auto &&Skip = [&](char First, char Last) {
		const size_t Begin = Position;
		while(Position < Input.size() && Input[Position] >= First && Input[Position] <= Last)
			Position++;
		return Input.substr(Begin, Position - Begin);
	};
	const std::string_view Parameters = Skip(0x30, 0x3F);
	const std::string_view Intermediates = Skip(0x20, 0x2F);
	if(Position >= Input.size())
		return 0;
	const char Final = Input[Position];
	if(Final < 0x40 || Final > 0x7E)
		return Position;
	Position++;
	if(Final == 'M' && Parameters.empty())
		return Input.size() < Position + 3 ? 0 : Position + 3;
	HandleControlSequence(Parameters, Intermediates, Final, vEvents);
	return Position;
}

size_t CTerminalInputParser::ParseString(std::string_view Input, std::vector<CTerminalEvent> &vEvents)
{
	for(size_t Position = 2; Position < Input.size(); Position++)
	{
		if(Input[Position] == BELL && Input[1] == ']')
		{
			HandleString(Input[1], Input.substr(2, Position - 2), vEvents);
			return Position + 1;
		}
		if(Input[Position] == ESCAPE)
		{
			if(Position + 1 >= Input.size())
				return 0;
			if(Input[Position + 1] != '\\')
				return Position;
			HandleString(Input[1], Input.substr(2, Position - 2), vEvents);
			return Position + 2;
		}
	}
	return 0;
}

size_t CTerminalInputParser::ParseCharacter(std::string_view Input, int Modifiers, std::vector<CTerminalEvent> &vEvents)
{
	const unsigned char First = Input[0];
	if(First < ' ' || First == 127)
	{
		int Key = KeyFromCodepoint(First);
		if(First == '\n')
			Key = KEY_RETURN;
		if(Key != KEY_UNKNOWN)
		{
			vEvents.push_back(KeyEvent(Key, CTerminalEvent::EAction::PRESS, Modifiers));
			return 1;
		}
		dbg_assert(First < ' ', "Unknown control character");
		static constexpr int CONTROL_KEYS[] = {KEY_SPACE, KEY_BACKSLASH, KEY_RIGHTBRACKET, KEY_6, KEY_SLASH};
		Key = First >= 1 && First <= 26 ? KEY_A + First - 1 : CONTROL_KEYS[First == 0 ? 0 : First - 27];
		vEvents.push_back(KeyEvent(Key, CTerminalEvent::EAction::PRESS, Modifiers | TerminalModifier::CTRL));
		return 1;
	}

	size_t Length = 1;
	if(First >= 0xF0)
		Length = 4;
	else if(First >= 0xE0)
		Length = 3;
	else if(First >= 0xC0)
		Length = 2;
	if(Input.size() < Length)
		return 0;

	std::string Text(Input.substr(0, Length));
	const char *pText = Text.c_str();
	const int Codepoint = str_utf8_decode(&pText);
	if(Codepoint <= 0)
		return 1;
	const bool Shifted = (Codepoint >= 'A' && Codepoint <= 'Z') || (Codepoint < 127 && str_find("~!@#$%^&*()_+{}|:\"<>?", Text.c_str()) != nullptr);
	const int Key = KeyFromCodepoint(Codepoint);
	if(Key != KEY_UNKNOWN)
		vEvents.push_back(KeyEvent(Key, CTerminalEvent::EAction::PRESS, Modifiers | (Shifted ? TerminalModifier::SHIFT : 0)));
	if(Modifiers == 0)
		vEvents.push_back(TextEvent(std::move(Text)));
	return Length;
}

void CTerminalInputParser::HandleControlSequence(std::string_view Parameters, std::string_view Intermediates, char Final, std::vector<CTerminalEvent> &vEvents)
{
	const char Prefix = !Parameters.empty() && Parameters[0] >= '<' ? Parameters[0] : '\0';
	const std::vector<std::vector<int>> vvParameters = ParseParameters(Parameters);
	const auto &&AddReply = [&](CTerminalEvent::EType Type) {
		CTerminalEvent Event;
		Event.m_Type = Type;
		for(const std::vector<int> &vParameter : vvParameters)
			Event.m_vValues.push_back(std::max(vParameter[0], 0));
		vEvents.push_back(std::move(Event));
	};

	if(Prefix == '<')
	{
		if((Final == 'M' || Final == 'm') && vvParameters.size() >= 3)
			HandleMouse(vvParameters, Final == 'm', vEvents);
	}
	else if(Prefix == '?')
	{
		if(Final == 'u')
			AddReply(CTerminalEvent::EType::REPLY_KEYBOARD_FLAGS);
		else if(Final == 'c')
			AddReply(CTerminalEvent::EType::REPLY_DEVICE_ATTRIBUTES);
		else if(Final == 'y' && Intermediates == "$" && vvParameters.size() == 2)
			AddReply(CTerminalEvent::EType::REPLY_MODE);
	}
	else if(Prefix == '\0' && Intermediates.empty())
	{
		switch(Final)
		{
		case 'u':
			HandleCodepointKey(vvParameters, vEvents);
			break;
		case '~':
		{
			const int Code = Parameter(vvParameters, 0, 0, 0);
			if(Code == 200)
				m_InPaste = true;
			else if(Code == 27 && vvParameters.size() >= 3)
				HandleCodepointKey({{Parameter(vvParameters, 2, 0, 0)}, vvParameters[1]}, vEvents);
			else
				HandleKeyboard(vvParameters, FindKey(TILDE_KEYS, Code), vEvents);
			break;
		}
		case 'I':
		case 'O':
		{
			CTerminalEvent Event;
			Event.m_Type = CTerminalEvent::EType::FOCUS;
			Event.m_vValues.push_back(Final == 'I' ? 1 : 0);
			vEvents.push_back(std::move(Event));
			break;
		}
		case 'Z':
			vEvents.push_back(KeyEvent(KEY_TAB, CTerminalEvent::EAction::PRESS, TerminalModifier::SHIFT));
			break;
		case 'n':
			AddReply(CTerminalEvent::EType::REPLY_STATUS);
			break;
		case 't':
			if(vvParameters.size() >= 3 && Parameter(vvParameters, 0, 0, 0) == 4)
				AddReply(CTerminalEvent::EType::REPLY_PIXEL_SIZE);
			else if(vvParameters.size() >= 3 && Parameter(vvParameters, 0, 0, 0) == 6)
				AddReply(CTerminalEvent::EType::REPLY_CELL_SIZE);
			break;
		default:
			HandleKeyboard(vvParameters, FindKey(LETTER_KEYS, Final), vEvents);
			break;
		}
	}
}

void CTerminalInputParser::HandleKeyboard(const std::vector<std::vector<int>> &vvParameters, int Key, std::vector<CTerminalEvent> &vEvents) const
{
	if(Key != KEY_UNKNOWN)
		vEvents.push_back(KeyEvent(Key, ParseAction(vvParameters), ParseModifiers(vvParameters)));
}

void CTerminalInputParser::HandleCodepointKey(const std::vector<std::vector<int>> &vvParameters, std::vector<CTerminalEvent> &vEvents) const
{
	const int Codepoint = Parameter(vvParameters, 0, 0, 0);
	const int ShiftedCodepoint = Parameter(vvParameters, 0, 1, 0);
	const int BaseCodepoint = Parameter(vvParameters, 0, 2, 0);
	const int Modifiers = ParseModifiers(vvParameters);
	const CTerminalEvent::EAction Action = ParseAction(vvParameters);

	// iTerm2 before 3.7.0 reports this when caps lock is enabled, but never the release of the key
	if((m_KeyboardFlags & TerminalKeyboardFlag::ASSOCIATED_TEXT) != 0 && Codepoint == 'A' && vvParameters.size() == 1)
		return;

	int Key = KeyFromCodepoint(BaseCodepoint);
	if(Key == KEY_UNKNOWN)
		Key = KeyFromCodepoint(Codepoint);
	if(Key != KEY_UNKNOWN)
		vEvents.push_back(KeyEvent(Key, Action, Modifiers));
	if(Action == CTerminalEvent::EAction::RELEASE)
		return;

	std::string Text;
	if(vvParameters.size() >= 3)
	{
		for(const int TextCodepoint : vvParameters[2])
		{
			if(IsPrintable(TextCodepoint))
				AppendCodepoint(Text, TextCodepoint);
		}
	}
	else if((m_KeyboardFlags & TerminalKeyboardFlag::ASSOCIATED_TEXT) == 0 && (Modifiers & ~TerminalModifier::SHIFT) == 0)
	{
		const int TextCodepoint = (Modifiers & TerminalModifier::SHIFT) != 0 && ShiftedCodepoint != 0 ? ShiftedCodepoint : Codepoint;
		if(IsPrintable(TextCodepoint))
			AppendCodepoint(Text, TextCodepoint);
	}
	if(!Text.empty())
		vEvents.push_back(TextEvent(std::move(Text)));
}

void CTerminalInputParser::HandleMouse(const std::vector<std::vector<int>> &vvParameters, bool Release, std::vector<CTerminalEvent> &vEvents)
{
	const int Code = Parameter(vvParameters, 0, 0, 0);
	// kitty reports when the mouse leaves the window
	if(Code >= 256)
		return;
	int Modifiers = 0;
	if((Code & 4) != 0)
		Modifiers |= TerminalModifier::SHIFT;
	if((Code & 8) != 0)
		Modifiers |= TerminalModifier::ALT;
	if((Code & 16) != 0)
		Modifiers |= TerminalModifier::CTRL;

	CTerminalEvent Position;
	Position.m_Type = CTerminalEvent::EType::MOUSE_POSITION;
	Position.m_X = Parameter(vvParameters, 1, 0, 1);
	Position.m_Y = Parameter(vvParameters, 2, 0, 1);
	Position.m_Modifiers = Modifiers;
	const bool Motion = (Code & 32) != 0;
	const int Button = Code & 3;
	Position.m_NoButtons = Motion && Button == 3 && (Code & (64 | 128)) == 0;
	vEvents.push_back(std::move(Position));

	if((Code & 64) != 0)
	{
		static constexpr int WHEEL_KEYS[] = {KEY_MOUSE_WHEEL_UP, KEY_MOUSE_WHEEL_DOWN, KEY_MOUSE_WHEEL_LEFT, KEY_MOUSE_WHEEL_RIGHT};
		if(!Release)
			vEvents.push_back(KeyEvent(WHEEL_KEYS[Button], CTerminalEvent::EAction::CLICK, Modifiers));
		return;
	}
	if(Motion)
		return;
	static constexpr int BUTTON_KEYS[] = {KEY_MOUSE_1, KEY_MOUSE_3, KEY_MOUSE_2, KEY_UNKNOWN};
	static constexpr int EXTRA_BUTTON_KEYS[] = {KEY_MOUSE_4, KEY_MOUSE_5, KEY_MOUSE_6, KEY_MOUSE_7};
	const int Key = (Code & 128) != 0 ? EXTRA_BUTTON_KEYS[Button] : BUTTON_KEYS[Button];
	if(Key != KEY_UNKNOWN)
		vEvents.push_back(KeyEvent(Key, Release ? CTerminalEvent::EAction::RELEASE : CTerminalEvent::EAction::PRESS, Modifiers));
}

void CTerminalInputParser::HandleString(char Type, std::string_view Content, std::vector<CTerminalEvent> &vEvents)
{
	const auto &&StartsWith = [&](std::string_view Prefix) { return Content.substr(0, Prefix.size()) == Prefix; };
	CTerminalEvent Event;
	if(Type == 'P' && StartsWith(">|"))
	{
		Event.m_Type = CTerminalEvent::EType::REPLY_VERSION;
		Event.m_Text = Content.substr(2);
	}
	else if(Type == '_' && StartsWith("G"))
	{
		Event.m_Type = CTerminalEvent::EType::REPLY_GRAPHICS;
		Event.m_Text = Content.substr(1);
	}
	else if(Type == ']' && StartsWith("1337;ReportCellSize="))
	{
		const size_t Separator = Content.rfind(';');
		if(std::count(Content.begin(), Content.end(), ';') != 3)
			return;
		Event.m_Type = CTerminalEvent::EType::REPLY_SCALE;
		Event.m_vValues.push_back(round_to_int(str_tofloat(std::string(Content.substr(Separator + 1)).c_str()) * 100.0f));
	}
	else
	{
		return;
	}
	vEvents.push_back(std::move(Event));
}
