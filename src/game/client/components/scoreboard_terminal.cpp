#include "scoreboard.h"

#include <base/math.h>
#include <base/str.h>
#include <base/time.h>

#include <engine/shared/config.h>
#include <engine/textrender.h>

#include <generated/protocol.h>

#include <game/client/gameclient.h>
#include <game/client/ui.h>
#include <game/localization.h>

#include <algorithm>
#include <string>

static constexpr float ROW_HEIGHT = 20.0f;
static constexpr float MIN_LIST_WIDTH = 250.0f;
static constexpr float NARROW_LIST_WIDTH = 190.0f;
static constexpr float MAX_LIST_WIDTH = 520.0f;

void CScoreboard::RenderTerminal(int NumPlayers)
{
	const CUIRect &Screen = *Ui()->Screen();
	const CNetObj_GameInfo *pGameInfoObj = GameClient()->m_Snap.m_pGameInfoObj;
	const bool GameOver = pGameInfoObj && (pGameInfoObj->m_GameStateFlags & GAMESTATEFLAG_GAMEOVER) != 0;
	const bool Teams = GameClient()->IsTeamPlay();
	const int NumBoards = Teams ? 2 : 1;

	// The space for the spectators and the chat below the lists is only used if there are too many players
	const int ScreenRows = round_to_int(Screen.h / ROW_HEIGHT);
	const int MaxRows = std::max(ScreenRows - 5, 1);
	const auto &&MaxLists = [&](float ListWidth) { return std::max((int)((Screen.w / NumBoards - 20.0f) / ListWidth), 1); };
	int NumLists = std::clamp((NumPlayers + ScreenRows - 13) / std::max(ScreenRows - 12, 1), 1, MaxLists(MIN_LIST_WIDTH));
	if(NumPlayers > NumLists * MaxRows)
		NumLists = std::min((NumPlayers + MaxRows - 1) / MaxRows, MaxLists(NARROW_LIST_WIDTH));
	const int NumRows = std::clamp((NumPlayers + NumLists - 1) / NumLists, 1, MaxRows);
	const float ListWidth = std::min(CUIRect::SnapWidth((Screen.w / NumBoards - 25.0f) / NumLists), MAX_LIST_WIDTH);

	CUIRect Board;
	Board.w = NumLists * ListWidth + 20.0f;
	Board.h = (NumRows + 3) * ROW_HEIGHT;
	Board.x = CUIRect::SnapWidth((Screen.w - NumBoards * Board.w) / 2.0f);
	Board.y = 2.0f * ROW_HEIGHT;
	CUIRect Bottom = {Board.x, Board.y + Board.h, NumBoards * Board.w, Screen.h - Board.y - Board.h};

	if(Teams && GameOver)
	{
		const CUIRect GameOverTitle = {0.0f, ROW_HEIGHT, Screen.w, ROW_HEIGHT};
		RenderGameOverTitle(GameOverTitle, ROW_HEIGHT);
	}

	CScoreboardRenderState RenderState{};
	for(const CNetObj_PlayerInfo *pInfo : GameClient()->m_Snap.m_apInfoByName)
		RenderState.m_HasTeams |= pInfo != nullptr && pInfo->m_Team != TEAM_SPECTATORS && GameClient()->m_Teams.Team(pInfo->m_ClientId) != TEAM_FLOCK;

	for(int Team = TEAM_RED; Team < NumBoards; Team++)
	{
		const char *pTitle = GameOver ? Localize("Game over") : GameClient()->Map()->BaseName();
		ColorRGBA LineColor = Ui()->AccentColor();
		if(Teams)
		{
			LineColor = Team == TEAM_RED ? ColorRGBA(1.0f, 0.4f, 0.4f) : ColorRGBA(0.45f, 0.65f, 1.0f);
			pTitle = GetTeamName(Team);
			if(pTitle == nullptr)
				pTitle = Team == TEAM_RED ? Localize("Red team") : Localize("Blue team");
		}

		char aScore[64] = "";
		if(!UseTime())
			FormatTitleScore(Team, aScore, sizeof(aScore));
		else if(GameClient()->m_MapBestTimeSeconds != FinishTime::UNSET && GameClient()->m_MapBestTimeSeconds != FinishTime::NOT_FINISHED_MILLIS)
			str_time(static_cast<int64_t>(GameClient()->m_MapBestTimeSeconds) * 100 + GameClient()->m_MapBestTimeMillis / 10, ETimeFormat::HOURS_CENTISECS, aScore, sizeof(aScore));

		Ui()->DrawTerminalFrame(&Board, CUi::TERMINAL_POPUP_COLOR.WithAlpha(0.85f), LineColor, pTitle, aScore);
		if(!Teams)
		{
			const CUIRect Title = {Board.x + 30.0f, Board.y, std::min(TextRender()->TextWidth(ROW_HEIGHT, pTitle), Board.w - 60.0f), ROW_HEIGHT};
			RenderTitle(Title, TEAM_RED, pTitle, ROW_HEIGHT);
		}

		CUIRect Lists, List;
		Board.Margin(vec2(10.0f, ROW_HEIGHT), &Lists);
		const int TeamSize = Teams ? GameClient()->m_Snap.m_aTeamSize[Team] : NumPlayers;
		for(int i = 0; i < NumLists; i++)
		{
			Lists.VSplitLeft(ListWidth, &List, &Lists);
			RenderScoreboard(List, Team, i * NumRows, std::min((i + 1) * NumRows, TeamSize), RenderState, NumRows);
		}
		if(TeamSize > NumLists * NumRows)
		{
			char aOthers[64];
			str_format(aOthers, sizeof(aOthers), Localize("%d others…", "Spectators"), TeamSize - NumLists * NumRows);
			const float Width = TextRender()->TextWidth(ROW_HEIGHT, aOthers) + 20.0f;
			const CUIRect Others = {Board.x + CUIRect::SnapWidth((Board.w - Width) / 2.0f), Board.y + Board.h - ROW_HEIGHT, Width, ROW_HEIGHT};
			Ui()->DoLabel(&Others, (std::string("\u00A0") + aOthers + "\u00A0").c_str(), ROW_HEIGHT, TEXTALIGN_ML);
		}
		Board.x += Board.w;
	}

	CUIRect Row = {Bottom.x, Bottom.y - ROW_HEIGHT, Bottom.w - 20.0f, ROW_HEIGHT};
	char aKey[64];
	GameClient()->m_Binds.GetKey("toggle_scoreboard_cursor", aKey, sizeof(aKey));
	RenderRecordingNotification(Row.x + 20.0f, Row.y);
	if(!m_MouseUnlocked && aKey[0] != '\0')
		Ui()->DrawTerminalHints(Row, {{Ui()->TerminalKeyName(aKey), Localize("Show cursor"), ColorRGBA(1.0f, 1.0f, 1.0f, 0.85f)}}, TEXTALIGN_MR);

	if(pGameInfoObj && (pGameInfoObj->m_ScoreLimit || pGameInfoObj->m_TimeLimit || (pGameInfoObj->m_RoundNum && pGameInfoObj->m_RoundCurrent)))
	{
		Bottom.HSplitTop(ROW_HEIGHT, &Row, &Bottom);
		RenderGoals(Row);
	}
	float SpectatorsWidth = 0.0f;
	for(const CNetObj_PlayerInfo *pInfo : GameClient()->m_Snap.m_apInfoByName)
	{
		if(pInfo == nullptr || pInfo->m_Team != TEAM_SPECTATORS)
			continue;
		const CGameClient::CClientData &Client = GameClient()->m_aClients[pInfo->m_ClientId];
		SpectatorsWidth += TextRender()->TextWidth(ROW_HEIGHT, (std::string("000: ") + Client.m_aClan + " " + Client.m_aName).c_str());
	}
	if(SpectatorsWidth > 0.0f)
	{
		SpectatorsWidth += TextRender()->TextWidth(ROW_HEIGHT, Localize("Spectators"));
		Bottom.HSplitTop(SpectatorsWidth <= Bottom.w - 20.0f ? ROW_HEIGHT : 2.0f * ROW_HEIGHT, &Row, &Bottom);
		RenderSpectators(Row);
	}
}

CUi::EPopupMenuFunctionResult CScoreboard::CScoreboardPopupContext::RenderTerminal(CUIRect View)
{
	CUi *pUi = m_pScoreboard->Ui();
	CGameClient::CClientData &Client = m_pScoreboard->GameClient()->m_aClients[m_ClientId];

	CUIRect Row;
	View.HSplitTop(ROW_HEIGHT, &Row, &View);
	pUi->DoLabel(&Row, Client.m_aName, ROW_HEIGHT, TEXTALIGN_ML);

	const auto &&DoAction = [&](CButtonContainer *pId, const char *pText) {
		View.HSplitTop(ROW_HEIGHT, &Row, &View);
		return pUi->DoButton_PopupMenu(pId, pText, &Row, 16.0f, TEXTALIGN_ML, 0.0f, true) != 0;
	};
	if(!m_IsLocal)
	{
		if(DoAction(&m_FriendAction, Client.m_Friend ? Localize("Remove friend") : Localize("Add friend")))
			ToggleFriend();
		if(DoAction(&m_MuteAction, Client.m_ChatIgnore ? Localize("Unmute") : Localize("Mute")))
			Client.m_ChatIgnore ^= 1;
		if(DoAction(&m_EmoticonAction, Client.m_EmoticonIgnore ? Localize("Unmute emoticons") : Localize("Mute emoticons")))
			Client.m_EmoticonIgnore ^= 1;
	}
	if(!m_IsSpectating && DoAction(&m_SpectateButton, IsSpectated() ? Localize("Free-View") : Localize("Spectate")))
		ToggleSpectate();
	return CUi::POPUP_KEEP_OPEN;
}
