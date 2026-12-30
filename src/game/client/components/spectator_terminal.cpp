#include "spectator.h"

#include <base/math.h>
#include <base/str.h>

#include <engine/shared/config.h>
#include <engine/textrender.h>

#include <generated/protocol.h>

#include <game/client/components/multiview.h>
#include <game/client/gameclient.h>
#include <game/localization.h>

#include <algorithm>
#include <vector>

static constexpr float ROW_HEIGHT = 20.0f;
static constexpr float MIN_COLUMN_WIDTH = 150.0f;
static constexpr float MAX_COLUMN_WIDTH = 240.0f;
static constexpr int PREFERRED_ROWS = 16;

bool CSpectator::OnTerminalInput(int Key)
{
	switch(Key)
	{
	case KEY_RETURN:
		m_Active = false; // spectates the selected entry
		return true;
	case KEY_SPACE:
	case KEY_UP:
	case KEY_DOWN:
	case KEY_LEFT:
	case KEY_RIGHT:
		return true;
	default:
		return false;
	}
}

void CSpectator::RenderTerminal()
{
	std::vector<int> vClientIds;
	for(const CNetObj_PlayerInfo *pInfo : GameClient()->m_Snap.m_apInfoByDDTeamName)
	{
		if(pInfo != nullptr && pInfo->m_Team != TEAM_SPECTATORS)
			vClientIds.push_back(pInfo->m_ClientId);
	}

	Ui()->MapScreen();
	const CUIRect &Screen = *Ui()->Screen();
	const int NumPlayers = vClientIds.size();
	const int MaxRows = std::max(round_to_int(Screen.h / ROW_HEIGHT) - 6, 1);
	const int MaxColumns = std::max((int)((Screen.w - 60.0f) / MIN_COLUMN_WIDTH), 1);
	const int Rows = std::min(MaxRows, PREFERRED_ROWS);
	const int NumColumns = std::clamp((NumPlayers + Rows - 1) / Rows, std::min(3, MaxColumns), MaxColumns);
	const int NumRows = std::clamp((NumPlayers + NumColumns - 1) / NumColumns, 1, MaxRows);
	const float ColumnWidth = std::clamp(CUIRect::SnapWidth((Screen.w - 60.0f) / NumColumns), MIN_COLUMN_WIDTH, MAX_COLUMN_WIDTH);

	CUIRect View;
	View.w = NumColumns * ColumnWidth + 40.0f;
	View.h = (NumRows + 4) * ROW_HEIGHT;
	View.x = CUIRect::SnapWidth((Screen.w - View.w) / 2.0f);
	View.y = CUIRect::SnapHeight((Screen.h - View.h) / 2.0f);
	Ui()->DrawTerminalFrame(&View, CUi::TERMINAL_POPUP_COLOR.WithAlpha(0.88f), Ui()->AccentColor(), Localize("Spectate"), nullptr);
	View.Margin(vec2(20.0f, ROW_HEIGHT), &View);

	const vec2 Pointer = Screen.Center() + m_SelectorMouse;
	const bool UsesArrowKeys = !Input()->ReportsKeyRelease();
	const bool Pressed = Input()->KeyPress(KEY_MOUSE_1) || (UsesArrowKeys && Input()->KeyPress(KEY_SPACE));
	std::vector<vec2> vPositions;
	const auto &&DoEntry = [&](const CUIRect &Rect, int SelectorId, bool Current) {
		vPositions.push_back(Rect.Center() - Screen.Center());
		const bool Selected = Rect.Inside(Pointer);
		if(Selected)
			m_SelectedSpectatorId = SelectorId;
		if(Selected || Current)
			Rect.Draw(Selected ? Ui()->AccentColor() : ColorRGBA(1.0f, 1.0f, 1.0f, 0.2f), IGraphics::CORNER_NONE, 0.0f);
		return Selected;
	};

	class CMode
	{
	public:
		int m_Id;
		const char *m_pName;
		bool m_Active;
	};
	std::vector<CMode> vModes = {
		{SPEC_FREEVIEW, Localize("Free-View"), SpectatorId() == SPEC_FREEVIEW},
		{MULTI_VIEW, Localize("Multi-View"), GameClient()->m_MultiView.IsActivated()},
	};
	if(Client()->State() == IClient::STATE_DEMOPLAYBACK && GameClient()->m_Snap.m_LocalClientId >= 0)
		vModes.push_back({SPEC_FOLLOW, Localize("Follow"), SpectatorId() == SPEC_FOLLOW});
	CUIRect ModeRow;
	View.HSplitTop(ROW_HEIGHT, &ModeRow, &View);
	const float ModeWidth = ModeRow.w / vModes.size();
	for(const CMode &Mode : vModes)
	{
		CUIRect Rect;
		ModeRow.VSplitLeft(ModeWidth, &Rect, &ModeRow);
		const bool Selected = DoEntry(Rect, Mode.m_Id, Mode.m_Active);
		Ui()->DoLabel(&Rect, Mode.m_pName, Selected || Mode.m_Active ? 20.0f : 16.0f, TEXTALIGN_MC);
		if(!Selected || !Pressed)
			continue;
		GameClient()->m_MultiView.SetActivated(Mode.m_Id == MULTI_VIEW);
		if(Mode.m_Id != MULTI_VIEW)
			Spectate(Mode.m_Id);
	}
	View.HSplitTop(ROW_HEIGHT, nullptr, &View);

	const CNetObj_GameData *pGameData = GameClient()->IsTeamPlay() ? GameClient()->m_Snap.m_pGameDataObj : nullptr;
	for(int Index = 0; Index < std::min(NumPlayers, NumRows * NumColumns); Index++)
	{
		const int ClientId = vClientIds[Index];
		const CGameClient::CClientData &Player = GameClient()->m_aClients[ClientId];
		const int Team = GameClient()->m_Teams.Team(ClientId);
		const CUIRect Rect = {View.x + Index / NumRows * ColumnWidth, View.y + Index % NumRows * ROW_HEIGHT, ColumnWidth, ROW_HEIGHT};
		if(Team != TEAM_FLOCK)
			Rect.Draw(GameClient()->GetDDTeamColor(Team).WithAlpha(0.3f), IGraphics::CORNER_NONE, 0.0f);
		const bool Selected = DoEntry(Rect, ClientId, SpectatorId() == ClientId);
		if(Selected && Pressed)
			PressPlayer(ClientId);

		CUIRect Tee, Name, Mark;
		Rect.VSplitLeft(30.0f, &Tee, &Name);
		CTeeRenderInfo TeeInfo = Player.m_RenderInfo;
		TeeInfo.m_Size = ROW_HEIGHT;
		RenderTools()->RenderIdleTeeAtCenter(&TeeInfo, Tee.Center());

		const auto &&DoMark = [&](const char *pText, ColorRGBA Color) {
			Name.VSplitRight(20.0f, &Name, &Mark);
			TextRender()->TextColor(Color);
			Ui()->DoLabel(&Mark, pText, 16.0f, TEXTALIGN_ML);
		};
		if(GameClient()->m_MultiView.IsActivated() && GameClient()->m_MultiView.IsViewed(ClientId))
			DoMark("✓", ColorRGBA(0.3f, 1.0f, 0.3f));
		else if(GameClient()->m_MultiView.IsActivated() && GameClient()->m_MultiView.Team() == Team)
			DoMark("×", ColorRGBA(1.0f, 0.4f, 0.4f));
		if(Player.m_Friend)
			DoMark("♥", color_cast<ColorRGBA>(ColorHSLA(g_Config.m_ClMessageFriendColor)));
		if(pGameData != nullptr && pGameData->m_FlagCarrierRed == ClientId)
			DoMark("⚑", ColorRGBA(1.0f, 0.4f, 0.4f));
		if(pGameData != nullptr && pGameData->m_FlagCarrierBlue == ClientId)
			DoMark("⚑", ColorRGBA(0.45f, 0.65f, 1.0f));

		char aName[64];
		char aClientId[16] = "";
		if(g_Config.m_ClShowIds)
			GameClient()->FormatClientId(ClientId, aClientId, EClientIdFormat::INDENT_AUTO);
		str_format(aName, sizeof(aName), "%s%s", aClientId, Player.m_aName);
		const bool Inactive = Client()->State() == IClient::STATE_DEMOPLAYBACK && !GameClient()->m_Snap.m_aCharacters[ClientId].m_Active;
		TextRender()->TextColor(1.0f, 1.0f, 1.0f, Inactive ? 0.4f : 1.0f);
		Ui()->DoLabel(&Name, aName, Selected ? 20.0f : 16.0f, TEXTALIGN_ML);
	}
	TextRender()->TextColor(TextRender()->DefaultTextColor());
	if(UsesArrowKeys && Ui()->MoveSelectorWithArrowKeys(m_SelectorMouse, vPositions, vec2(ColumnWidth, ROW_HEIGHT)))
		GameClient()->StopFollowingPointer();
}
