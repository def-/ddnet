#include "binds.h"

#include <base/str.h>

#include <engine/console.h>

#include <game/client/components/chat.h>
#include <game/client/components/console.h>
#include <game/client/components/emoticon.h>
#include <game/client/components/menus.h>
#include <game/client/components/scoreboard.h>
#include <game/client/components/spectator.h>
#include <game/client/components/statboard.h>
#include <game/client/gameclient.h>

#include <algorithm>
#include <iterator>
#include <string>

class CTerminalBind
{
public:
	int m_Key;
	const char *m_pCommand;
};

// Replace modifiers, mouse buttons and the keypad, which are not reported by all terminals
static constexpr CTerminalBind TERMINAL_BINDS[] = {
	{KEY_E, "+hook"},
	{KEY_F, "+fire"},
	{KEY_G, "+emote"},
	{KEY_R, "+spectate"},
	{KEY_M, "toggle_scoreboard_cursor"},
	{KEY_PAGEUP, "zoom+"},
	{KEY_PAGEDOWN, "zoom-"},
	{KEY_BACKSPACE, "zoom"},
};

// These ones have no effect while their key is held
static constexpr const char *const PRESS_COMMANDS[] = {"+jump", "+fire", "+weapon", "+nextweapon", "+prevweapon"};

static bool HasCommand(const char *pBind, const char *pCommand)
{
	while(pBind != nullptr)
	{
		pBind = str_skip_whitespaces_const(pBind);
		if(str_startswith(pBind, pCommand) != nullptr)
			return true;
		pBind = str_find(pBind, ";");
		if(pBind != nullptr)
			pBind++;
	}
	return false;
}

const char *CBinds::TerminalBind(int Key)
{
	const CTerminalBind *pBind = std::find_if(std::begin(TERMINAL_BINDS), std::end(TERMINAL_BINDS), [Key](const CTerminalBind &Bind) { return Bind.m_Key == Key; });
	return pBind == std::end(TERMINAL_BINDS) ? "" : pBind->m_pCommand;
}

void CBinds::HoldKey(int Key, const char *pBind)
{
	if(!HasCommand(pBind, "+") || std::any_of(std::begin(PRESS_COMMANDS), std::end(PRESS_COMMANDS), [pBind](const char *pCommand) { return HasCommand(pBind, pCommand); }))
		return;
	Input()->HoldKey(Key);

	// The commands of a group exclude each other, so the previous key does not have to be pressed again
	static constexpr const char *const COMMAND_GROUPS[][4] = {{"+left", "+right"}, {"+scoreboard", "+statboard", "+emote", "+spectate"}};
	for(const auto &apCommands : COMMAND_GROUPS)
	{
		if(std::none_of(std::begin(apCommands), std::end(apCommands), [pBind](const char *pCommand) { return pCommand != nullptr && HasCommand(pBind, pCommand); }))
			continue;
		for(const char *pCommand : apCommands)
		{
			if(pCommand != nullptr)
				ReleaseHeldKeys(pCommand);
		}
	}
}

void CBinds::ReleaseHeldKeys(const char *pCommand)
{
	const std::vector<CBindSlot> vActiveBinds = m_vActiveBinds;
	for(const CBindSlot &Bind : vActiveBinds)
	{
		const std::string BindCopy = Get(Bind);
		if(!HasCommand(BindCopy.c_str(), pCommand))
			continue;
		std::erase(m_vActiveBinds, Bind);
		Input()->ReleaseHeldKey(Bind.m_Key);
		Console()->ExecuteLineStroked(false, BindCopy.c_str(), IConsole::CLIENT_ID_UNSPECIFIED);
	}
}

void CBinds::OnUpdate()
{
	if(Input()->ReportsKeyRelease())
		return;

	// Binds are not released while the chat, console and menus are open. This is done when they
	// are closed, because nobody would remember which keys were held.
	if(GameClient()->m_Chat.IsActive() || GameClient()->m_GameConsole.IsActive() || GameClient()->m_Menus.IsActive() ||
		(Client()->State() != IClient::STATE_ONLINE && Client()->State() != IClient::STATE_DEMOPLAYBACK))
	{
		for(const CBindSlot &Bind : m_vActiveBinds)
			Input()->ReleaseHeldKey(Bind.m_Key);
		m_vInterruptedBinds.insert(m_vInterruptedBinds.end(), m_vActiveBinds.begin(), m_vActiveBinds.end());
		m_vActiveBinds.clear();
		return;
	}
	for(const CBindSlot &Bind : m_vInterruptedBinds)
	{
		const std::string BindCopy = Get(Bind);
		Console()->ExecuteLineStroked(false, BindCopy.c_str(), IConsole::CLIENT_ID_UNSPECIFIED);
	}
	m_vInterruptedBinds.clear();

	// These ones can also be closed in other ways
	if(!GameClient()->m_Scoreboard.IsActive())
		ReleaseHeldKeys("+scoreboard");
	if(!GameClient()->m_Statboard.IsActive())
		ReleaseHeldKeys("+statboard");
	if(!GameClient()->m_Emoticon.IsActive())
		ReleaseHeldKeys("+emote");
	if(!GameClient()->m_Spectator.IsActive())
		ReleaseHeldKeys("+spectate");
}

bool CBinds::IsHeld(const char *pCommand) const
{
	return std::any_of(m_vActiveBinds.begin(), m_vActiveBinds.end(), [&](const CBindSlot &Bind) { return HasCommand(Get(Bind), pCommand); });
}

bool CBinds::IsUnique(int Key) const
{
	const char *pBind = Get(Key, KeyModifier::NONE);
	if(pBind[0] == '\0')
		return false;
	for(int OtherKey = KEY_FIRST; OtherKey < KEY_LAST; OtherKey++)
	{
		if(OtherKey != Key && str_comp(Get(OtherKey, KeyModifier::NONE), pBind) == 0)
			return false;
	}
	return true;
}
