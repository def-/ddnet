#include "statboard.h"

#include <base/str.h>

#include <engine/shared/config.h>
#include <engine/textrender.h>

#include <generated/protocol.h>

#include <game/client/gameclient.h>
#include <game/localization.h>

#include <algorithm>
#include <string>
#include <vector>

static constexpr float ROW_HEIGHT = 20.0f;
static constexpr float NAME_WIDTH = 190.0f;

void CStatboard::RenderTerminal(const std::vector<const CNetObj_PlayerInfo *> &vpPlayers)
{
	Ui()->MapScreen();

	class CColumn
	{
	public:
		std::string m_Title;
		std::vector<std::string> m_vValues;
		float m_Width;
	};
	std::vector<CColumn> vColumns;
	const auto &&AddColumn = [&](const char *pTitle, auto Format) {
		CColumn Column = {pTitle, {}, TextRender()->TextWidth(16.0f, pTitle)};
		for(const CNetObj_PlayerInfo *pInfo : vpPlayers)
		{
			char aValue[32];
			Format(GameClient()->m_aStats[pInfo->m_ClientId], aValue, sizeof(aValue));
			Column.m_vValues.emplace_back(aValue);
			Column.m_Width = std::max(Column.m_Width, TextRender()->TextWidth(16.0f, aValue));
		}
		Column.m_Width += 20.0f;
		vColumns.push_back(Column);
	};
	using CStats = CGameClient::CClientStats;
	const auto &&AddNumber = [&](const char *pTitle, int CStats::*pValue) {
		AddColumn(pTitle, [pValue](const CStats &Stats, char *pBuf, size_t Size) { str_format(pBuf, Size, "%d", Stats.*pValue); });
	};
	const bool GameWithFlags = GameClient()->m_Snap.m_pGameInfoObj && (GameClient()->m_Snap.m_pGameInfoObj->m_GameFlags & GAMEFLAG_FLAGS) != 0;

	AddNumber(Localize("Frags"), &CStats::m_Frags);
	AddNumber(Localize("Deaths"), &CStats::m_Deaths);
	AddNumber(Localize("Suicides"), &CStats::m_Suicides);
	AddColumn(Localize("Ratio"), [](const CStats &Stats, char *pBuf, size_t Size) {
		if(Stats.m_Deaths == 0)
			str_copy(pBuf, "--", Size);
		else
			str_format(pBuf, Size, "%.2f", (float)Stats.m_Frags / Stats.m_Deaths);
	});
	AddColumn(Localize("Net"), [](const CStats &Stats, char *pBuf, size_t Size) { str_format(pBuf, Size, "%+d", Stats.m_Frags - Stats.m_Deaths); });
	AddColumn(Localize("FPM"), [this](const CStats &Stats, char *pBuf, size_t Size) {
		str_format(pBuf, Size, "%.1f", Stats.GetFPM(Client()->GameTick(g_Config.m_ClDummy), Client()->GameTickSpeed()));
	});
	AddNumber(Localize("Spree"), &CStats::m_CurrentSpree);
	AddNumber(Localize("Best"), &CStats::m_BestSpree);
	if(GameWithFlags)
	{
		AddNumber(Localize("Grabs"), &CStats::m_FlagGrabs);
		AddNumber("⚑", &CStats::m_FlagCaptures);
	}
	for(int Weapon = 0; Weapon < NUM_WEAPONS; Weapon++)
	{
		const auto &&Used = [&](const CNetObj_PlayerInfo *pInfo) {
			const CStats &Stats = GameClient()->m_aStats[pInfo->m_ClientId];
			return Stats.m_aFragsWith[Weapon] != 0 || Stats.m_aDeathsFrom[Weapon] != 0;
		};
		if(std::any_of(vpPlayers.begin(), vpPlayers.end(), Used))
			AddColumn(CGameClient::WeaponName(Weapon), [Weapon](const CStats &Stats, char *pBuf, size_t Size) { str_format(pBuf, Size, "%d/%d", Stats.m_aFragsWith[Weapon], Stats.m_aDeathsFrom[Weapon]); });
	}

	const CUIRect &Screen = *Ui()->Screen();
	CUIRect Board;
	Board.w = NAME_WIDTH + 40.0f;
	for(size_t Column = 0; Column < vColumns.size(); Column++)
	{
		if(Board.w + vColumns[Column].m_Width > Screen.w)
		{
			vColumns.resize(Column);
			break;
		}
		Board.w += vColumns[Column].m_Width;
	}
	const size_t NumRows = std::min(vpPlayers.size(), (size_t)std::max(Screen.h / ROW_HEIGHT - 6.0f, 1.0f));
	Board.h = (NumRows + 3) * ROW_HEIGHT;
	Board.x = CUIRect::SnapWidth((Screen.w - Board.w) / 2.0f);
	Board.y = 2.0f * ROW_HEIGHT;
	Ui()->DrawTerminalFrame(&Board, CUi::TERMINAL_POPUP_COLOR.WithAlpha(0.85f), Ui()->AccentColor(), Localize("Statistics"), nullptr);

	CUIRect Row;
	Board.Margin(vec2(10.0f, ROW_HEIGHT), &Board);
	const auto &&DoValues = [&](const auto &&Value, ColorRGBA Color) {
		SLabelProperties Props;
		Props.SetColor(Color);
		for(const CColumn &Column : vColumns)
		{
			CUIRect Cell;
			Row.VSplitLeft(Column.m_Width, &Cell, &Row);
			Ui()->DoLabel(&Cell, Value(Column).c_str(), 16.0f, TEXTALIGN_MR, Props);
		}
	};
	const ColorRGBA TitleColor = ColorRGBA(1.0f, 1.0f, 1.0f, 0.6f);
	CUIRect Name;
	Board.HSplitTop(ROW_HEIGHT, &Row, &Board);
	Row.VSplitLeft(NAME_WIDTH + 10.0f, &Name, &Row);
	Name.VSplitLeft(30.0f, nullptr, &Name);
	SLabelProperties Props;
	Props.SetColor(TitleColor);
	Ui()->DoLabel(&Name, Localize("Name"), 16.0f, TEXTALIGN_ML, Props);
	DoValues([](const CColumn &Column) { return Column.m_Title; }, TitleColor);

	for(size_t Index = 0; Index < NumRows; Index++)
	{
		const int ClientId = vpPlayers[Index]->m_ClientId;
		const bool Local = GameClient()->m_Snap.m_LocalClientId == ClientId || (GameClient()->m_Snap.m_SpecInfo.m_Active && GameClient()->m_Snap.m_SpecInfo.m_SpectatorId == ClientId);
		Board.HSplitTop(ROW_HEIGHT, &Row, &Board);
		if(Local)
			Row.Draw(ColorRGBA(1.0f, 1.0f, 1.0f, 0.25f), IGraphics::CORNER_NONE, 0.0f);

		CUIRect Tee;
		Row.VSplitLeft(NAME_WIDTH + 10.0f, &Name, &Row);
		Name.VSplitLeft(30.0f, &Tee, &Name);
		CTeeRenderInfo TeeInfo = GameClient()->m_aClients[ClientId].m_RenderInfo;
		TeeInfo.m_Size = ROW_HEIGHT;
		RenderTools()->RenderIdleTeeAtCenter(&TeeInfo, Tee.Center());
		Ui()->DoLabel(&Name, GameClient()->m_aClients[ClientId].m_aName, Local ? 20.0f : 16.0f, TEXTALIGN_ML);
		DoValues([Index](const CColumn &Column) { return Column.m_vValues[Index]; }, TextRender()->DefaultTextColor());
	}
}
