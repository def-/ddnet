#include "controls.h"

#include <base/math.h>

#include <engine/keys.h>
#include <engine/shared/config.h>

#include <game/client/gameclient.h>

#include <algorithm>
#include <cmath>
#include <iterator>

static constexpr int ARROW_KEYS[] = {KEY_RIGHT, KEY_DOWN, KEY_LEFT, KEY_UP}; // clockwise like the angles
static constexpr float AIM_DISTANCE = 200.0f;
static constexpr float FREE_VIEW_STEP = 160.0f;

bool CControls::AimsWithArrowKeys() const
{
	// Players who only move with the arrow keys have to be able to do this
	return !Input()->ReportsKeyRelease() &&
	       std::none_of(std::begin(ARROW_KEYS), std::end(ARROW_KEYS), [this](int Key) { return GameClient()->m_Binds.IsUnique(Key); });
}

// This is not a console command, because the exact angles would also be useful with a normal keyboard and mouse
bool CControls::AimWithKey(int Key)
{
	const bool Spectating = GameClient()->m_Snap.m_SpecInfo.m_Active;
	if(Client()->State() != IClient::STATE_ONLINE || (Spectating && GameClient()->m_Snap.m_SpecInfo.m_SpectatorId >= 0))
		return false;

	vec2 &MousePos = m_aMousePos[g_Config.m_ClDummy];
	const int *pArrowKey = std::find(std::begin(ARROW_KEYS), std::end(ARROW_KEYS), Key);
	if(pArrowKey != std::end(ARROW_KEYS) && AimsWithArrowKeys())
	{
		const int Target = 2 * (pArrowKey - std::begin(ARROW_KEYS));
		if(Spectating)
		{
			MousePos += direction(Target * pi / 4.0f) * FREE_VIEW_STEP * GameClient()->m_Camera.m_Zoom;
		}
		else
		{
			// One of eight directions closer to the arrow, but the opposite direction needs only one step
			const int Current = round_to_int(angle(MousePos) / (pi / 4.0f));
			const int Difference = (Target - Current + 12) % 8 - 4;
			const int Next = Difference == -4 ? Target : Current + std::clamp(Difference, -1, 1);
			MousePos = direction(Next * pi / 4.0f) * AIM_DISTANCE;
		}
	}
	else if((Key == KEY_COMMA || Key == KEY_PERIOD) && !Spectating && GameClient()->m_Binds.Get(Key, KeyModifier::NONE)[0] == '\0')
	{
		MousePos = direction(angle(MousePos) + (Key == KEY_COMMA ? -1.0f : 1.0f) * pi / 36.0f) * AIM_DISTANCE;
	}
	else
	{
		return false;
	}
	GameClient()->StopFollowingPointer();
	m_aMouseInputType[g_Config.m_ClDummy] = EMouseInputType::ABSOLUTE;
	ClampMousePos();
	return true;
}

bool CControls::OnInput(const IInput::CEvent &Event)
{
	return !Input()->ReportsKeyRelease() && (Event.m_Flags & IInput::FLAG_PRESS) != 0 && AimWithKey(Event.m_Key);
}
