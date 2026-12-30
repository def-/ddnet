#ifndef ENGINE_CLIENT_TERMINAL_TERMINAL_INPUT_H
#define ENGINE_CLIENT_TERMINAL_TERMINAL_INPUT_H

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace TerminalModifier
{
	inline constexpr int SHIFT = 1 << 0;
	inline constexpr int ALT = 1 << 1;
	inline constexpr int CTRL = 1 << 2;
	inline constexpr int SUPER = 1 << 3;
}

namespace TerminalKeyboardFlag
{
	inline constexpr int DISAMBIGUATE = 1 << 0;
	inline constexpr int EVENT_TYPES = 1 << 1;
	inline constexpr int ALTERNATE_KEYS = 1 << 2;
	inline constexpr int ALL_KEYS = 1 << 3;
	inline constexpr int ASSOCIATED_TEXT = 1 << 4;
	inline constexpr int ALL = DISAMBIGUATE | EVENT_TYPES | ALTERNATE_KEYS | ALL_KEYS | ASSOCIATED_TEXT;
}

class CTerminalEvent
{
public:
	enum class EType
	{
		KEY,
		TEXT,
		PASTE,
		MOUSE_POSITION,
		FOCUS,
		REPLY_KEYBOARD_FLAGS,
		REPLY_DEVICE_ATTRIBUTES,
		REPLY_STATUS,
		REPLY_MODE,
		REPLY_PIXEL_SIZE,
		REPLY_CELL_SIZE,
		REPLY_VERSION,
		REPLY_GRAPHICS,
		REPLY_SCALE,
	};

	enum class EAction
	{
		PRESS,
		REPEAT,
		RELEASE,
		CLICK, // press and release at once
	};

	EType m_Type;
	std::chrono::nanoseconds m_Time{0};
	int m_Key = 0;
	EAction m_Action = EAction::PRESS;
	int m_Modifiers = 0;
	int m_X = 0;
	int m_Y = 0;
	bool m_NoButtons = false; // no mouse button is held during the motion
	std::vector<int> m_vValues;
	std::string m_Text;
};

class CTerminalInputParser
{
public:
	void Feed(const char *pData, size_t Size, std::vector<CTerminalEvent> &vEvents);

	// Must be called when no more input arrived for a while, since an escape
	// key that is not encoded can only be told from a sequence by the timing.
	void Flush(std::vector<CTerminalEvent> &vEvents);

	bool IsPending() const { return !m_Buffer.empty(); }
	void SetKeyboardFlags(int Flags) { m_KeyboardFlags = Flags; }

	static int KeyFromCodepoint(int Codepoint);

private:
	static constexpr size_t MAX_SEQUENCE_LENGTH = 64 * 1024;

	std::string m_Buffer;
	int m_KeyboardFlags = 0;
	bool m_InPaste = false;
	std::string m_PasteText;

	size_t Parse(std::string_view Input, std::vector<CTerminalEvent> &vEvents);
	size_t ParsePaste(std::string_view Input, std::vector<CTerminalEvent> &vEvents);
	size_t ParseControlSequence(std::string_view Input, std::vector<CTerminalEvent> &vEvents);
	size_t ParseString(std::string_view Input, std::vector<CTerminalEvent> &vEvents);
	size_t ParseCharacter(std::string_view Input, int Modifiers, std::vector<CTerminalEvent> &vEvents);

	void HandleControlSequence(std::string_view Parameters, std::string_view Intermediates, char Final, std::vector<CTerminalEvent> &vEvents);
	void HandleKeyboard(const std::vector<std::vector<int>> &vvParameters, int Key, std::vector<CTerminalEvent> &vEvents) const;
	void HandleCodepointKey(const std::vector<std::vector<int>> &vvParameters, std::vector<CTerminalEvent> &vEvents) const;
	static void HandleMouse(const std::vector<std::vector<int>> &vvParameters, bool Release, std::vector<CTerminalEvent> &vEvents);
	static void HandleString(char Type, std::string_view Content, std::vector<CTerminalEvent> &vEvents);
};

#endif
