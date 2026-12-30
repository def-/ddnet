#include "terminal_held_keys.h"

#include <algorithm>

using namespace std::chrono_literals;

// Long enough for the input that is sent every tick
static constexpr std::chrono::nanoseconds SHORT_PRESS_TIME = 60ms;
// It is hardly possible to press a key again this fast
static constexpr std::chrono::nanoseconds MAX_REPEAT_INTERVAL = 130ms;
static constexpr std::chrono::nanoseconds DELAY_TOLERANCE = 40ms;
static constexpr std::chrono::nanoseconds NEVER = std::chrono::nanoseconds::max();

CTerminalHeldKeys::CKey *CTerminalHeldKeys::Find(int Key)
{
	const auto Found = std::find_if(m_vKeys.begin(), m_vKeys.end(), [Key](const CKey &Other) { return Other.m_Key == Key; });
	return Found == m_vKeys.end() ? nullptr : &*Found;
}

std::chrono::nanoseconds CTerminalHeldKeys::MaxInterval() const
{
	return std::min(m_Interval * 3 / 2 + 20ms, MAX_REPEAT_INTERVAL);
}

void CTerminalHeldKeys::Press(int Key, std::chrono::nanoseconds Time, std::vector<CChange> &vChanges)
{
	const std::chrono::nanoseconds Gap = Time - m_LastTime;
	if(Key != m_LastKey)
	{
		// The previous key can still be held, but it is not repeated anymore
		CKey *pPrevious = Find(m_LastKey);
		if(pPrevious != nullptr && pPrevious->m_Hold)
			pPrevious->m_ReleaseTime = NEVER;
		m_Repeat = ERepeat::NO;
		m_LastGap = 0ns;
	}
	else
	{
		// Single repeats can be late, for example with a remote terminal
		if(Gap <= (m_Repeat == ERepeat::YES ? MAX_REPEAT_INTERVAL : MaxInterval()))
		{
			if(m_Repeat != ERepeat::YES && m_LastGap != 0ns)
				m_Delay = m_LastGap;
			m_Interval = std::max(Gap, (m_Interval * 7 + Gap) / 8);
			m_Repeat = ERepeat::YES;
		}
		else
		{
			m_Repeat = std::chrono::abs(Gap - m_Delay) <= DELAY_TOLERANCE ? ERepeat::MAYBE : ERepeat::NO;
		}
		m_LastGap = Gap;
	}
	m_LastKey = Key;
	m_LastTime = Time;

	CKey *pKey = Find(Key);
	if(pKey != nullptr && m_Repeat == ERepeat::NO)
	{
		const bool Hold = pKey->m_Hold;
		Release(Key);
		vChanges.push_back({Key, EAction::RELEASE});
		if(Hold)
			return;
		pKey = nullptr;
	}
	if(pKey == nullptr)
	{
		vChanges.push_back({Key, EAction::PRESS});
		pKey = &m_vKeys.emplace_back(CKey{Key, NEVER});
	}
	else if(m_Repeat == ERepeat::YES)
	{
		vChanges.push_back({Key, EAction::REPEAT});
	}
	pKey->m_ReleaseTime = Time + (m_Repeat == ERepeat::NO ? SHORT_PRESS_TIME : MaxInterval());
}

void CTerminalHeldKeys::Update(std::chrono::nanoseconds Time, std::vector<CChange> &vChanges)
{
	std::erase_if(m_vKeys, [&](const CKey &Key) {
		if(Time < Key.m_ReleaseTime)
			return false;
		vChanges.push_back({Key.m_Key, EAction::RELEASE});
		return true;
	});
}

void CTerminalHeldKeys::Hold(int Key)
{
	CKey *pKey = Find(Key);
	if(pKey == nullptr)
		return;
	pKey->m_Hold = true;
	if(Key != m_LastKey || m_Repeat != ERepeat::YES)
		pKey->m_ReleaseTime = NEVER;
}

bool CTerminalHeldKeys::Release(int Key)
{
	return std::erase_if(m_vKeys, [Key](const CKey &Other) { return Other.m_Key == Key; }) != 0;
}
