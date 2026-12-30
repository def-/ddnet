#ifndef ENGINE_CLIENT_TERMINAL_TERMINAL_HELD_KEYS_H
#define ENGINE_CLIENT_TERMINAL_TERMINAL_HELD_KEYS_H

#include <engine/keys.h>

#include <chrono>
#include <vector>

// Decides when keys are released if the terminal does not report it. The only hint is that
// the key that was pressed last is repeated as long as it is held.
class CTerminalHeldKeys
{
public:
	enum class EAction
	{
		PRESS,
		REPEAT,
		RELEASE,
	};

	class CChange
	{
	public:
		int m_Key;
		EAction m_Action;

		bool operator==(const CChange &Other) const { return m_Key == Other.m_Key && m_Action == Other.m_Action; }
	};

	void Press(int Key, std::chrono::nanoseconds Time, std::vector<CChange> &vChanges);
	// Must not be called with a time after a key press that is not handled yet
	void Update(std::chrono::nanoseconds Time, std::vector<CChange> &vChanges);
	// The key stays pressed until it is pressed again, or until it is released if it is currently repeated
	void Hold(int Key);
	// Returns whether the key was pressed
	bool Release(int Key);
	void ReleaseAll() { m_vKeys.clear(); }

private:
	enum class ERepeat
	{
		NO,
		MAYBE, // the key was pressed again if it is not repeated once more
		YES,
	};

	class CKey
	{
	public:
		int m_Key;
		std::chrono::nanoseconds m_ReleaseTime;
		bool m_Hold = false;
	};

	std::vector<CKey> m_vKeys;
	int m_LastKey = KEY_UNKNOWN;
	std::chrono::nanoseconds m_LastTime{0};
	std::chrono::nanoseconds m_LastGap{0};
	ERepeat m_Repeat = ERepeat::NO;

	// Settings of the keyboard, which are learned when a key is held
	std::chrono::nanoseconds m_Delay{0};
	std::chrono::nanoseconds m_Interval = std::chrono::milliseconds(75);

	CKey *Find(int Key);
	std::chrono::nanoseconds MaxInterval() const;
};

#endif
