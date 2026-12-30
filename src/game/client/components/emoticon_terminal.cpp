#include "emoticon.h"

#include <base/math.h>

#include <engine/shared/config.h>
#include <engine/textrender.h>

#include <generated/protocol.h>

#include <game/client/gameclient.h>
#include <game/client/ui.h>
#include <game/localization.h>

#include <vector>

class CEmoticonText
{
public:
	const char *m_pText;
	ColorRGBA m_Color; // on a dark background
	ColorRGBA m_BubbleColor;
};

static constexpr ColorRGBA WHITE = ColorRGBA(1.0f, 1.0f, 1.0f);
static constexpr ColorRGBA DARK = ColorRGBA(0.1f, 0.1f, 0.15f);
static constexpr CEmoticonText EMOTICON_TEXTS[NUM_EMOTICONS] = {
	{"OOP!", WHITE, DARK},
	{"!", ColorRGBA(1.0f, 0.4f, 0.4f), ColorRGBA(0.85f, 0.1f, 0.1f)},
	{"♥♥♥", ColorRGBA(1.0f, 0.4f, 0.5f), ColorRGBA(0.85f, 0.1f, 0.2f)},
	{"°•°", ColorRGBA(0.5f, 0.8f, 1.0f), ColorRGBA(0.1f, 0.4f, 0.8f)},
	{"•••", WHITE, DARK},
	{"♪♫", ColorRGBA(0.7f, 1.0f, 0.7f), DARK},
	{"Sorry", WHITE, DARK},
	{"Ghost", WHITE, DARK},
	{"Sushi", ColorRGBA(1.0f, 0.7f, 0.5f), DARK},
	{"Splat", ColorRGBA(1.0f, 0.4f, 0.4f), ColorRGBA(0.85f, 0.1f, 0.1f)},
	{"Devil", ColorRGBA(1.0f, 0.6f, 0.3f), ColorRGBA(0.8f, 0.3f, 0.0f)},
	{"ZOMG", WHITE, DARK},
	{"zzZ", ColorRGBA(0.7f, 0.8f, 1.0f), ColorRGBA(0.2f, 0.3f, 0.6f)},
	{"WTF?", WHITE, DARK},
	{"Eyes", WHITE, DARK},
	{"?", ColorRGBA(0.6f, 0.8f, 1.0f), ColorRGBA(0.1f, 0.3f, 0.7f)},
};

void CEmoticon::RenderTerminalBubble(vec2 Left, int Emoticon, float Alpha) const
{
	const CEmoticonText &Text = EMOTICON_TEXTS[Emoticon];
	const vec2 CellSize = TextRender()->CharacterSize();
	const vec2 Position = Ui()->SnapToCells(Left - vec2(0.0f, CellSize.y / 2.0f));
	Graphics()->DrawRect(Position.x, Position.y, TextRender()->TextWidth(CellSize.y, Text.m_pText) + 2.0f * CellSize.x, CellSize.y, WHITE.WithAlpha(0.9f * Alpha), IGraphics::CORNER_NONE, 0.0f);
	TextRender()->TextColor(Text.m_BubbleColor.WithAlpha(Alpha));
	TextRender()->Text(Position.x + CellSize.x, Position.y, CellSize.y, Text.m_pText);
	TextRender()->TextColor(TextRender()->DefaultTextColor());
}

bool CEmoticon::OnTerminalInput(int Key)
{
	switch(Key)
	{
	case KEY_RETURN:
		m_Active = false; // sends the selected emote
		return true;
	case KEY_UP:
	case KEY_DOWN:
	case KEY_LEFT:
	case KEY_RIGHT:
		return true;
	default:
		return false;
	}
}

void CEmoticon::RenderTerminal(vec2 Center)
{
	std::vector<vec2> vPositions;
	const auto &&DrawCircle = [&](float Radius, ColorRGBA Color) {
		Graphics()->TextureClear();
		Graphics()->QuadsBegin();
		Graphics()->SetColor(Color);
		Graphics()->DrawCircle(Center.x, Center.y, Radius, 64);
		Graphics()->QuadsEnd();
	};
	const auto &&DoEntry = [&](int Index, int Num, float Radius, const char *pText, ColorRGBA Color, bool Selected) {
		vPositions.push_back(direction(2.0f * pi * Index / Num) * Radius);
		const vec2 Position = Center + vPositions.back();
		const float Width = TextRender()->TextWidth(20.0f, pText) + 20.0f;
		const vec2 TopLeft = Ui()->SnapToCells(Position - vec2(Width / 2.0f, 10.0f));
		const CUIRect Rect = {TopLeft.x, TopLeft.y, Width, 20.0f};
		if(Selected)
			Rect.Draw(Ui()->AccentColor(), IGraphics::CORNER_NONE, 0.0f);
		TextRender()->TextColor(Selected ? WHITE : Color);
		Ui()->DoLabel(&Rect, pText, 20.0f, TEXTALIGN_MC);
	};

	DrawCircle(190.0f, CUi::TERMINAL_POPUP_COLOR.WithAlpha(0.8f));
	for(int Emote = 0; Emote < NUM_EMOTICONS; Emote++)
		DoEntry(Emote, NUM_EMOTICONS, 150.0f, EMOTICON_TEXTS[Emote].m_pText, EMOTICON_TEXTS[Emote].m_Color, m_SelectedEmote == Emote);

	if(GameClient()->m_GameInfo.m_AllowEyeWheel && g_Config.m_ClEyeWheel && GameClient()->m_aLocalIds[g_Config.m_ClDummy] >= 0)
	{
		const char *const apEyeEmotes[NUM_EMOTES] = {Localize("Normal"), Localize("Pain"), Localize("Happy"), Localize("Surprise"), Localize("Angry"), Localize("Blink")};
		DrawCircle(115.0f, ColorRGBA(1.0f, 1.0f, 1.0f, 0.12f));
		for(int Emote = 0; Emote < NUM_EMOTES; Emote++)
			DoEntry(Emote, NUM_EMOTES, 70.0f, apEyeEmotes[Emote], WHITE, m_SelectedEyeEmote == Emote);
	}
	else
	{
		m_SelectedEyeEmote = -1;
	}
	TextRender()->TextColor(TextRender()->DefaultTextColor());
	if(!Input()->ReportsKeyRelease() && Ui()->MoveSelectorWithArrowKeys(m_SelectorMouse, vPositions, vec2(1.0f, 1.0f)))
		GameClient()->StopFollowingPointer();
}
