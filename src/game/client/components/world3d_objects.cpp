// Tees, weapons, hooks and items of the 3D world.
#include "world3d.h"

#include <base/math.h>

#include <engine/graphics.h>
#include <engine/shared/config.h>

#include <generated/client_data.h>
#include <generated/client_data7.h>
#include <generated/protocol.h>

#include <game/client/animstate.h>
#include <game/client/gameclient.h>
#include <game/client/render.h>
#include <game/mapitems.h>

#include <algorithm>
#include <array>
#include <cmath>

static C3DPicture CreatePicture(const IGraphics::CTextureHandle &Texture)
{
	C3DPicture Picture;
	Picture.m_Texture = Texture.Id();
	return Picture;
}

// part of a skin of version 0.7
static C3DPicture CreatePicture7(const IGraphics::CTextureHandle &Texture, int SpriteId)
{
	const CDataSprite &Sprite = client_data7::g_pData->m_aSprites[SpriteId];
	const float Width = Sprite.m_pSet->m_Gridx;
	const float Height = Sprite.m_pSet->m_Gridy;
	C3DPicture Picture = CreatePicture(Texture);
	Picture.m_aPart = {Sprite.m_X / Width, Sprite.m_Y / Height, Sprite.m_W / Width, Sprite.m_H / Height};
	return Picture;
}

static C3DSprite CreateSprite(const C3DPicture &Picture, vec2 Pos, float Depth, vec2 Size, float Angle, ColorRGBA Color)
{
	C3DSprite Sprite;
	Sprite.m_Pos = vec3(Pos.x, Pos.y, Depth);
	Sprite.m_Size = Size;
	Sprite.m_AxisX = vec3(std::cos(Angle), std::sin(Angle), 0.0f);
	Sprite.m_AxisY = vec3(-std::sin(Angle), std::cos(Angle), 0.0f);
	Sprite.m_Color = Color;
	Sprite.m_Picture = Picture;
	return Sprite;
}

// turns an object so that its front side looks into the given direction
static vec3 TurnTo(const vec3 &Axis, const vec3 &Front)
{
	// the shortest rotation from the z axis to the new front
	const vec3 RotationAxis = cross(vec3(0.0f, 0.0f, 1.0f), Front);
	const float Cos = Front.z;
	return Axis * Cos + cross(RotationAxis, Axis) + RotationAxis * (dot(RotationAxis, Axis) / (1.0f + Cos));
}

static void Turn(C3DSprite *pSprite, const vec3 &Front)
{
	pSprite->m_AxisX = TurnTo(pSprite->m_AxisX, Front);
	pSprite->m_AxisY = TurnTo(pSprite->m_AxisY, Front);
}

bool CWorld3D::RendersObjects() const
{
	return m_WorldStarted && g_Config.m_Cl3dTees && !m_ObjectIsHidden;
}

void CWorld3D::StartObject()
{
	++m_ObjectOrder;
	m_ObjectIsHidden = false;
}

void CWorld3D::StartPlayer(int ClientId)
{
	StartObject();
	m_ObjectIsHidden = ClientId >= 0 && m_HiddenPlayers.test(ClientId);
}

void CWorld3D::FindHiddenPlayers()
{
	// Many players can stand at the same place, for example at the start of a map. Only the last ones
	// of them are seen, so it would be a waste of time to draw all of them in 3D.
	static constexpr int MAX_PLAYERS = 4;
	static constexpr float SAME_PLACE = 8.0f;
	const auto &aCharacters = GameClient()->m_Snap.m_aCharacters;
	const auto &aClients = GameClient()->m_aClients;
	m_HiddenPlayers.reset();
	for(int ClientId = 0; ClientId < MAX_CLIENTS; ++ClientId)
	{
		if(!aCharacters[ClientId].m_Active || ClientId == GameClient()->m_Snap.m_LocalClientId || ClientId == GameClient()->m_Snap.m_SpecInfo.m_SpectatorId)
			continue;
		int NumAbove = 0;
		for(int Other = ClientId + 1; Other < MAX_CLIENTS && NumAbove < MAX_PLAYERS; ++Other)
		{
			if(aCharacters[Other].m_Active && !GameClient()->IsOtherTeam(Other) && distance(aClients[Other].m_RenderPos, aClients[ClientId].m_RenderPos) < SAME_PLACE)
				++NumAbove;
		}
		m_HiddenPlayers.set(ClientId, NumAbove == MAX_PLAYERS);
	}
}

void CWorld3D::RenderSprites(C3DSprite *pSprites, size_t Num)
{
	for(size_t i = 0; i < Num; ++i)
		pSprites[i].m_Order = m_ObjectOrder;
	Graphics()->Render3DSprites(pSprites, Num);
}

bool CWorld3D::RenderTee(const CAnimState *pAnim, const CTeeRenderInfo *pInfo, int Emote, vec2 Dir, vec2 Pos, float Alpha)
{
	if(!RendersObjects())
		return false;
	const CTeeRenderInfo::CSixup &Sixup = pInfo->m_aSixup[g_Config.m_ClDummy];
	const bool IsSixup = Sixup.PartTexture(protocol7::SKINPART_BODY).IsValid();
	const CSkin::CSkinTextures *pTextures = pInfo->m_CustomColoredSkin ? &pInfo->m_ColorableRenderSkin : &pInfo->m_OriginalRenderSkin;
	if(!IsSixup && !pTextures->m_Body.IsValid())
		return false;

	// the tee covers its weapon
	++m_ObjectOrder;

	float AnimScale, BaseSize, BodyScale;
	CRenderTools::GetRenderTeeAnimScaleAndBaseSize(pInfo, AnimScale, BaseSize);
	CRenderTools::GetRenderTeeBodyScale(BaseSize, BodyScale);
	std::array<C3DSprite, 7> aSprites;
	size_t Num = 0;

	// The body is turned, so the eyes are seen at the same place where they are painted in 2D. It
	// looks at the viewer if the direction is zero.
	const vec2 BodyPos = Pos + vec2(pAnim->GetBody()->m_X, pAnim->GetBody()->m_Y) * AnimScale;
	const vec2 ToViewer = (m_Frame.m_Eye - BodyPos) / m_Frame.m_EyeDistance;
	const vec3 Front = normalize(vec3(ToViewer.x + Dir.x * 0.36f, ToViewer.y + Dir.y * 0.27f, 1.0f));
	const auto &&AddBodyPart = [&](const C3DPicture &Picture, const C3DPicture &Shape, const ColorRGBA &Color) -> C3DSprite & {
		C3DSprite &Part = aSprites[Num++];
		Part = CreateSprite(Picture, BodyPos, 0.0f, vec2(64.0f, 64.0f) * BodyScale, pAnim->GetBody()->m_Angle * pi * 2, Color.WithAlpha(Alpha));
		Turn(&Part, Front);
		Part.m_Shape = Shape;
		Part.m_Gloss = 0.45f;
		Part.m_Outline = 2.2f * BodyScale;
		Part.m_Rim = 6.5f * BodyScale;
		return Part;
	};
	if(IsSixup)
	{
		// the painted shadow and outline are not needed, because the body has real ones
		const IGraphics::CTextureHandle &BodyTexture = Sixup.PartTexture(protocol7::SKINPART_BODY);
		C3DSprite &Body = AddBodyPart(CreatePicture7(BodyTexture, client_data7::SPRITE_TEE_BODY), CreatePicture7(BodyTexture, client_data7::SPRITE_TEE_BODY_OUTLINE), Sixup.m_aColors[protocol7::SKINPART_BODY]);
		Body.m_Marking = CreatePicture7(Sixup.PartTexture(protocol7::SKINPART_MARKING), client_data7::SPRITE_TEE_MARKING);
		const ColorRGBA &MarkingColor = Sixup.m_aColors[protocol7::SKINPART_MARKING];
		Body.m_MarkingColor = ColorRGBA(MarkingColor.r * MarkingColor.a, MarkingColor.g * MarkingColor.a, MarkingColor.b * MarkingColor.a, MarkingColor.a);

		const bool IsBot = Sixup.m_BotTexture.IsValid();
		int Eyes = client_data7::SPRITE_TEE_EYES_NORMAL;
		switch(IsBot ? (int)EMOTE_SURPRISE : Emote)
		{
		case EMOTE_PAIN: Eyes = client_data7::SPRITE_TEE_EYES_PAIN; break;
		case EMOTE_HAPPY: Eyes = client_data7::SPRITE_TEE_EYES_HAPPY; break;
		case EMOTE_SURPRISE: Eyes = client_data7::SPRITE_TEE_EYES_SURPRISE; break;
		case EMOTE_ANGRY: Eyes = client_data7::SPRITE_TEE_EYES_ANGRY; break;
		default: break;
		}
		// this picture contains both eyes
		Body.m_Eyes = CreatePicture7(Sixup.PartTexture(protocol7::SKINPART_EYES), Eyes);
		Body.m_EyeColor = IsBot ? Sixup.m_BotColor : Sixup.m_aColors[protocol7::SKINPART_EYES];
		Body.m_NumEyes = 1;
		Body.m_aEyePos[0] = vec2(0.0f, -0.05f * BaseSize);
		Body.m_EyeSize = vec2(0.60f, Emote == EMOTE_BLINK && !IsBot ? 0.075f : 0.30f) * BaseSize;

		const IGraphics::CTextureHandle &DecorationTexture = Sixup.PartTexture(protocol7::SKINPART_DECORATION);
		if(DecorationTexture.IsValid())
			AddBodyPart(CreatePicture7(DecorationTexture, client_data7::SPRITE_TEE_DECORATION), CreatePicture7(DecorationTexture, client_data7::SPRITE_TEE_DECORATION_OUTLINE), Sixup.m_aColors[protocol7::SKINPART_DECORATION]);
		if(IsBot)
		{
			const vec2 Offset = vec2(0.0f, -16.0f) * AnimScale;
			AddBodyPart(CreatePicture7(Sixup.m_BotTexture, client_data7::SPRITE_TEE_BOT_FOREGROUND), CreatePicture7(Sixup.m_BotTexture, client_data7::SPRITE_TEE_BOT_BACKGROUND), ColorRGBA(1.0f, 1.0f, 1.0f)).m_Pos += vec3(Offset.x, Offset.y, 0.0f);
			AddBodyPart(CreatePicture7(Sixup.m_BotTexture, client_data7::SPRITE_TEE_BOT_GLOW), C3DPicture(), Sixup.m_BotColor).m_Pos += vec3(Offset.x, Offset.y, 0.0f);
		}
		if(Sixup.m_HatTexture.IsValid())
		{
			C3DSprite &Hat = AddBodyPart(CreatePicture7(Sixup.m_HatTexture, client_data7::SPRITE_TEE_HATS_TOP1 + Sixup.m_HatSpriteIndex), C3DPicture(), ColorRGBA(1.0f, 1.0f, 1.0f));
			Hat.m_FlipX = Dir.x < 0.0f;
			// it covers the forehead
			Hat.m_Pos += Front * (9.0f * BodyScale);
			Hat.m_Thickness = 1.4f;
			Hat.m_Outline = 1.3f * BodyScale;
		}
	}
	else
	{
		int Eye = 0;
		switch(Emote)
		{
		case EMOTE_PAIN: Eye = SPRITE_TEE_EYE_PAIN - SPRITE_TEE_EYE_NORMAL; break;
		case EMOTE_HAPPY: Eye = SPRITE_TEE_EYE_HAPPY - SPRITE_TEE_EYE_NORMAL; break;
		case EMOTE_SURPRISE: Eye = SPRITE_TEE_EYE_SURPRISE - SPRITE_TEE_EYE_NORMAL; break;
		case EMOTE_ANGRY: Eye = SPRITE_TEE_EYE_ANGRY - SPRITE_TEE_EYE_NORMAL; break;
		default: break;
		}
		const float EyeSeparation = (0.075f - 0.010f * absolute(Dir.x)) * BaseSize;
		C3DSprite &Body = AddBodyPart(CreatePicture(pTextures->m_Body), CreatePicture(pTextures->m_BodyOutline), pInfo->m_ColorBody);
		Body.m_Eyes = CreatePicture(pTextures->m_aEyes[Eye]);
		Body.m_NumEyes = 2;
		Body.m_aEyePos = {vec2(-EyeSeparation, -0.05f * BaseSize), vec2(EyeSeparation, -0.05f * BaseSize)};
		Body.m_EyeSize = vec2(0.40f, Emote == EMOTE_BLINK ? 0.15f : 0.40f) * BaseSize;
	}

	const float FeetBrightness = !pInfo->m_GotAirJump && g_Config.m_ClAirjumpindicator ? 0.5f : 1.0f;
	const ColorRGBA &FeetColor = IsSixup ? Sixup.m_aColors[protocol7::SKINPART_FEET] : pInfo->m_ColorFeet;
	for(const bool IsFrontFoot : {false, true})
	{
		const CAnimKeyframe *pFoot = IsFrontFoot ? pAnim->GetFrontFoot() : pAnim->GetBackFoot();
		C3DSprite &Foot = aSprites[Num++];
		const ColorRGBA Color = ColorRGBA(FeetColor.r * FeetBrightness, FeetColor.g * FeetBrightness, FeetColor.b * FeetBrightness, Alpha);
		const vec2 Size = IsSixup ? vec2(BaseSize, BaseSize) / 2.1f : vec2(BaseSize, BaseSize / 2.0f);
		const IGraphics::CTextureHandle &Texture7 = Sixup.PartTexture(protocol7::SKINPART_FEET);
		const C3DPicture Picture = IsSixup ? CreatePicture7(Texture7, client_data7::SPRITE_TEE_FOOT) : CreatePicture(pTextures->m_Feet);
		Foot = CreateSprite(Picture, Pos + vec2(pFoot->m_X, pFoot->m_Y) * AnimScale, (IsFrontFoot ? 13.0f : -11.0f) * AnimScale, Size, pFoot->m_Angle * pi * 2, Color);
		Foot.m_Shape = IsSixup ? CreatePicture7(Texture7, client_data7::SPRITE_TEE_FOOT_OUTLINE) : CreatePicture(pTextures->m_FeetOutline);
		Foot.m_Gloss = 0.35f;
		Foot.m_Outline = 2.0f * AnimScale;
		Foot.m_Rim = 6.0f * AnimScale;
		Foot.m_Thickness = 1.25f;
		Foot.m_FlipX = !IsSixup && Dir.x < 0.0f && pInfo->m_FeetFlipped;
	}
	RenderSprites(aSprites.data(), Num);
	return true;
}

bool CWorld3D::RenderHand(const CTeeRenderInfo *pInfo, vec2 Pos, float Angle, float Alpha)
{
	if(!RendersObjects())
		return false;
	const CTeeRenderInfo::CSixup &Sixup = pInfo->m_aSixup[g_Config.m_ClDummy];
	const IGraphics::CTextureHandle &Texture7 = Sixup.PartTexture(protocol7::SKINPART_HANDS);
	C3DSprite Hand;
	if(Texture7.IsValid())
	{
		Hand = CreateSprite(CreatePicture7(Texture7, client_data7::SPRITE_TEE_HAND), Pos, 5.0f, vec2(30.0f, 30.0f) * pInfo->m_Size / 64.0f, Angle, Sixup.m_aColors[protocol7::SKINPART_HANDS].WithAlpha(Alpha));
		Hand.m_Shape = CreatePicture7(Texture7, client_data7::SPRITE_TEE_HAND_OUTLINE);
	}
	else
	{
		const CSkin::CSkinTextures *pTextures = pInfo->m_CustomColoredSkin ? &pInfo->m_ColorableRenderSkin : &pInfo->m_OriginalRenderSkin;
		Hand = CreateSprite(CreatePicture(pTextures->m_Hands), Pos, 5.0f, vec2(20.0f, 20.0f), Angle, pInfo->m_ColorBody.WithAlpha(Alpha));
		Hand.m_Shape = CreatePicture(pTextures->m_HandsOutline);
	}
	Hand.m_Gloss = 0.4f;
	Hand.m_Outline = 1.4f;
	Hand.m_Rim = 4.0f;
	RenderSprites(&Hand, 1);
	return true;
}

bool CWorld3D::RenderWeapon(int Weapon, vec2 Pos, float Angle, bool Flipped, float Alpha)
{
	if(!RendersObjects())
		return false;
	float ScaleX, ScaleY;
	Graphics()->GetSpriteScale(g_pData->m_Weapons.m_aId[Weapon].m_pSpriteBody, ScaleX, ScaleY);
	const vec2 Size = vec2(ScaleX, ScaleY) * g_pData->m_Weapons.m_aId[Weapon].m_VisualSize;
	C3DSprite Sprite = CreateSprite(CreatePicture(GameClient()->m_GameSkin.m_aSpriteWeapons[Weapon]), Pos, 0.0f, Size, Angle, ColorRGBA(1.0f, 1.0f, 1.0f, Alpha));
	Sprite.m_FlipY = Flipped;
	Sprite.m_Gloss = Weapon == WEAPON_HAMMER ? 0.25f : 0.5f;
	Sprite.m_Outline = 1.6f;
	// the details of the other weapons are as thin as their outline
	Sprite.m_Rim = Weapon == WEAPON_HAMMER ? 4.0f : 0.0f;
	RenderSprites(&Sprite, 1);
	return true;
}

bool CWorld3D::RenderHook(vec2 HookPos, vec2 Dir, float Length, float Alpha)
{
	if(!RendersObjects())
		return false;

	static constexpr float LINK_LENGTH = 24.0f;
	static constexpr size_t MAX_LINKS = 128;
	const float Angle = angle(Dir) + pi;
	const ColorRGBA Color = ColorRGBA(1.0f, 1.0f, 1.0f, Alpha);
	std::array<C3DSprite, MAX_LINKS + 1> aSprites;
	size_t Num = 0;
	aSprites[Num] = CreateSprite(CreatePicture(GameClient()->m_GameSkin.m_SpriteHookHead), HookPos, 0.0f, vec2(24.0f, 16.0f), Angle, Color);
	aSprites[Num].m_Gloss = 1.0f;
	aSprites[Num].m_FlatOutline = true;
	++Num;
	for(float Distance = LINK_LENGTH; Distance < Length && Num < aSprites.size(); Distance += LINK_LENGTH)
	{
		C3DSprite &Link = aSprites[Num];
		Link = CreateSprite(CreatePicture(GameClient()->m_GameSkin.m_SpriteHookChain), HookPos + Dir * Distance, 0.0f, vec2(LINK_LENGTH, 16.0f), Angle, Color);
		Link.m_Gloss = 1.0f;
		Link.m_FlatOutline = true;
		++Num;
	}
	RenderSprites(aSprites.data(), Num);
	return true;
}

bool CWorld3D::RenderProjectile(int Weapon, vec2 Pos, float Angle, float Alpha)
{
	if(!RendersObjects())
		return false;
	StartObject();
	C3DSprite Sprite = CreateSprite(CreatePicture(GameClient()->m_GameSkin.m_aSpriteWeaponProjectiles[Weapon]), Pos, 0.0f, vec2(32.0f, 32.0f), Angle, ColorRGBA(1.0f, 1.0f, 1.0f, Alpha));
	Sprite.m_Gloss = 0.8f;
	RenderSprites(&Sprite, 1);
	AddShadow(Pos, 8.0f, Alpha);
	return true;
}

bool CWorld3D::RenderPickup(int Type, int Weapon, vec2 Pos, int Flags)
{
	if(!RendersObjects())
		return false;

	IGraphics::CTextureHandle Texture;
	int SpriteId = -1;
	float Size = 64.0f;
	float ScaleX, ScaleY;
	if(Type == POWERUP_HEALTH)
	{
		Texture = GameClient()->m_GameSkin.m_SpritePickupHealth;
		SpriteId = SPRITE_PICKUP_HEALTH;
	}
	else if(Type == POWERUP_ARMOR)
	{
		Texture = GameClient()->m_GameSkin.m_SpritePickupArmor;
		SpriteId = SPRITE_PICKUP_ARMOR;
	}
	else if(Type == POWERUP_FREEZE)
	{
		Texture = GameClient()->m_GameSkin.m_SpritePickupFreeze;
		SpriteId = SPRITE_PICKUP_FREEZE;
	}
	else if(Type == POWERUP_NINJA)
	{
		Texture = GameClient()->m_GameSkin.m_SpritePickupNinja;
		SpriteId = SPRITE_PICKUP_NINJA;
		Size = 128.0f;
	}
	else if(Type >= POWERUP_ARMOR_SHOTGUN && Type <= POWERUP_ARMOR_LASER)
	{
		Texture = GameClient()->m_GameSkin.m_aSpritePickupWeaponArmor[Type - POWERUP_ARMOR_SHOTGUN];
		SpriteId = SPRITE_PICKUP_ARMOR_SHOTGUN + Type - POWERUP_ARMOR_SHOTGUN;
	}
	else if(Type == POWERUP_WEAPON)
	{
		Texture = GameClient()->m_GameSkin.m_aSpritePickupWeapons[Weapon];
		Size = g_pData->m_Weapons.m_aId[Weapon].m_VisualSize;
	}
	else
	{
		return false;
	}
	if(SpriteId >= 0)
		Graphics()->GetSpriteScale(SpriteId, ScaleX, ScaleY);
	else
		Graphics()->GetSpriteScale(g_pData->m_Weapons.m_aId[Weapon].m_pSpriteBody, ScaleX, ScaleY);

	StartObject();
	const bool Rotated = (Flags & PICKUPFLAG_ROTATE) != 0;
	C3DSprite Sprite = CreateSprite(CreatePicture(Texture), Pos, 0.0f, vec2(ScaleX, ScaleY) * Size, Rotated ? pi / 2.0f : 0.0f, ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f));
	Sprite.m_FlipX = (Flags & (Rotated ? PICKUPFLAG_YFLIP : PICKUPFLAG_XFLIP)) != 0;
	Sprite.m_FlipY = (Flags & (Rotated ? PICKUPFLAG_XFLIP : PICKUPFLAG_YFLIP)) != 0;
	// pickups swing from side to side
	const float Yaw = 0.75f * std::sin(m_AnimationTime * 1.7f + (Pos.x + Pos.y) / 57.0f);
	Turn(&Sprite, vec3(std::sin(Yaw), 0.0f, std::cos(Yaw)));
	const bool IsWeapon = Type == POWERUP_WEAPON || Type == POWERUP_NINJA;
	Sprite.m_Thickness = IsWeapon ? 1.0f : 0.55f; // hearts and shields would look like balls from the side
	Sprite.m_Gloss = 0.9f;
	Sprite.m_Outline = 1.6f;
	Sprite.m_Rim = IsWeapon ? 0.0f : 4.0f;
	RenderSprites(&Sprite, 1);
	AddShadow(Pos, std::min(ScaleX, ScaleY) * Size * 0.4f, 0.8f);
	return true;
}

bool CWorld3D::RenderFlag(int Team, vec2 Pos)
{
	if(!RendersObjects())
		return false;
	StartObject();
	C3DSprite Sprite = CreateSprite(CreatePicture(Team == TEAM_RED ? GameClient()->m_GameSkin.m_SpriteFlagRed : GameClient()->m_GameSkin.m_SpriteFlagBlue), Pos, -6.0f, vec2(42.0f, 84.0f), 0.0f, ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f));
	const float Yaw = 0.3f * std::sin(m_AnimationTime * 1.3f + Pos.x / 97.0f);
	Turn(&Sprite, vec3(std::sin(Yaw), 0.0f, std::cos(Yaw)));
	Sprite.m_Thickness = 0.6f;
	RenderSprites(&Sprite, 1);
	return true;
}

void CWorld3D::RenderBeam(vec2 From, vec2 To, float Width, ColorRGBA Color)
{
	if(!m_WorldStarted)
		return;
	const float Strength = std::clamp(Width / 7.0f, 0.0f, 1.0f);
	const vec2 Way = To - From;
	const float Length = length(Way);
	if(Strength <= 0.0f || Length <= 0.0f)
		return;

	// light around the beam
	const vec2 Dir = Way / Length;
	const vec2 Side = vec2(Dir.y, -Dir.x) * (Width + 26.0f * Strength);
	const ColorRGBA Center = Color.WithMultipliedAlpha(0.55f * Strength);
	const ColorRGBA Edge = Color.WithAlpha(0.0f);
	Graphics()->BlendAdditive();
	Graphics()->TextureClear();
	Graphics()->QuadsBegin();
	for(const vec2 &Offset : {Side, -Side})
	{
		Graphics()->SetColor4(Center, Center, Edge, Edge);
		const IGraphics::CFreeformItem Glow(From, To, From + Offset, To + Offset);
		Graphics()->QuadsDrawFreeform(&Glow, 1);
	}
	Graphics()->QuadsEnd();
	Graphics()->BlendNormal();

	C3DLight Light;
	Light.m_Pos = vec3(From.x, From.y, 4.0f);
	Light.m_End = vec3(To.x, To.y, 4.0f);
	Light.m_Radius = 190.0f;
	Light.m_Color = Color.WithMultipliedAlpha(1.1f * Strength);
	AddLight(Light);
}

void CWorld3D::AddLight(const C3DLight &Light)
{
	if(m_Active)
		m_vNextLights.push_back(Light);
}

void CWorld3D::AddFlash(vec2 Pos, float Radius, ColorRGBA Color, float Duration)
{
	if(!m_Enabled)
		return;
	CFlash Flash;
	Flash.m_Light.m_Pos = vec3(Pos.x, Pos.y, 24.0f);
	Flash.m_Light.m_End = Flash.m_Light.m_Pos;
	Flash.m_Light.m_Radius = Radius;
	Flash.m_Light.m_Color = Color;
	Flash.m_StartTime = m_AnimationTime;
	Flash.m_Duration = Duration;
	m_vFlashes.push_back(Flash);
}

void CWorld3D::AddShadow(vec2 Pos, float Radius, float Strength)
{
	C3DShadow Shadow;
	Shadow.m_Pos = vec3(Pos.x, Pos.y, 0.0f);
	Shadow.m_Radius = Radius;
	Shadow.m_Strength = Strength;
	m_vNextShadows.push_back(Shadow);
}

void CWorld3D::SetupLights()
{
	m_vLights.swap(m_vNextLights);
	m_vNextLights.clear();
	m_vFlashes.erase(std::remove_if(m_vFlashes.begin(), m_vFlashes.end(), [&](const CFlash &Flash) { return m_AnimationTime < Flash.m_StartTime || m_AnimationTime > Flash.m_StartTime + Flash.m_Duration; }), m_vFlashes.end());
	for(const CFlash &Flash : m_vFlashes)
	{
		const float Fade = 1.0f - (m_AnimationTime - Flash.m_StartTime) / Flash.m_Duration;
		C3DLight Light = Flash.m_Light;
		Light.m_Color = Light.m_Color.WithMultipliedAlpha(Fade * Fade);
		m_vLights.push_back(Light);
	}

	// only the strongest lights that reach the screen are used
	const vec2 Center = (m_Frame.m_ViewTopLeft + m_Frame.m_ViewBottomRight) / 2.0f;
	const vec2 HalfSize = (m_Frame.m_ViewBottomRight - m_Frame.m_ViewTopLeft) / 2.0f;
	const auto &&Importance = [&](const C3DLight &Light) {
		vec2 Closest = vec2(Light.m_Pos.x, Light.m_Pos.y);
		closest_point_on_line(vec2(Light.m_Pos.x, Light.m_Pos.y), vec2(Light.m_End.x, Light.m_End.y), Center, Closest);
		const vec2 Outside = vec2(std::max(absolute(Closest.x - Center.x) - HalfSize.x, 0.0f), std::max(absolute(Closest.y - Center.y) - HalfSize.y, 0.0f));
		return Light.m_Color.a * std::max(1.0f - length(Outside) / std::max(Light.m_Radius, 1.0f), 0.0f);
	};
	m_vLights.erase(std::remove_if(m_vLights.begin(), m_vLights.end(), [&](const C3DLight &Light) { return Importance(Light) <= 0.01f; }), m_vLights.end());
	const size_t Num = std::min(m_vLights.size(), m_Frame.m_aLights.size());
	std::partial_sort(m_vLights.begin(), m_vLights.begin() + Num, m_vLights.end(), [&](const C3DLight &A, const C3DLight &B) { return Importance(A) > Importance(B); });
	std::copy_n(m_vLights.begin(), Num, m_Frame.m_aLights.begin());
	m_Frame.m_NumLights = Num;
}

void CWorld3D::RenderShadows()
{
	// the most important ones come first
	m_vShadows.clear();
	for(int ClientId = 0; ClientId < MAX_CLIENTS; ++ClientId)
	{
		if(!GameClient()->m_Snap.m_aCharacters[ClientId].m_Active)
			continue;
		C3DShadow Shadow;
		const vec2 Pos = GameClient()->m_aClients[ClientId].m_RenderPos;
		Shadow.m_Pos = vec3(Pos.x, Pos.y, 0.0f);
		Shadow.m_Radius = 24.0f;
		Shadow.m_Strength = GameClient()->IsOtherTeam(ClientId) ? g_Config.m_ClShowOthersAlpha / 100.0f : 1.0f;
		m_vShadows.push_back(Shadow);
	}
	m_vShadows.insert(m_vShadows.end(), m_vNextShadows.begin(), m_vNextShadows.end());
	m_vNextShadows.clear();
	if(g_Config.m_Cl3dShadows == 0)
		return;

	static constexpr float BORDER = 200.0f;
	m_vShadows.erase(std::remove_if(m_vShadows.begin(), m_vShadows.end(), [&](const C3DShadow &Shadow) {
		return Shadow.m_Pos.x < m_Frame.m_ViewTopLeft.x - BORDER || Shadow.m_Pos.y < m_Frame.m_ViewTopLeft.y - BORDER ||
		       Shadow.m_Pos.x > m_Frame.m_ViewBottomRight.x + BORDER || Shadow.m_Pos.y > m_Frame.m_ViewBottomRight.y + BORDER;
	}),
		m_vShadows.end());
	static constexpr size_t MAX_SHADOWS = 128;
	if(m_vShadows.size() > MAX_SHADOWS)
		m_vShadows.resize(MAX_SHADOWS);

	// many objects at the same place do not keep away more light than one
	for(size_t i = 0; i < m_vShadows.size(); ++i)
	{
		C3DShadow &Shadow = m_vShadows[i];
		for(size_t Other = 0; Other < i; ++Other)
		{
			const C3DShadow &Before = m_vShadows[Other];
			const vec2 Way = vec2(Shadow.m_Pos.x - Before.m_Pos.x, Shadow.m_Pos.y - Before.m_Pos.y);
			if(length_squared(Way) < Before.m_Radius * Before.m_Radius)
				Shadow.m_Strength *= 1.0f - (1.0f - length(Way) / Before.m_Radius) * std::min(Before.m_Radius / Shadow.m_Radius, 1.0f) * std::min(Before.m_Strength, 1.0f);
		}
	}
	m_vShadows.erase(std::remove_if(m_vShadows.begin(), m_vShadows.end(), [](const C3DShadow &Shadow) { return Shadow.m_Strength < 0.03f; }), m_vShadows.end());
	for(C3DShadow &Shadow : m_vShadows)
		Shadow.m_Strength *= g_Config.m_Cl3dShadows / 100.0f;
	Graphics()->Render3DShadows(m_vShadows.data(), m_vShadows.size());
}
