#include "world3d.h"

#include <base/math.h>

#include <engine/graphics.h>
#include <engine/shared/config.h>

#include <game/client/components/maplayers.h>
#include <game/client/gameclient.h>
#include <game/layers.h>
#include <game/mapitems.h>

#include <algorithm>
#include <cmath>

static constexpr float TILE_SIZE = 32.0f;
static constexpr float BACK_DEPTH = -96.0f;
static constexpr float FREEZE_DEPTH = -20.0f;
static constexpr float STANDING_DEPTH = -12.0f;

void CWorld3D::CFinish::OnRender()
{
	GameClient()->m_World3D.Finish();
}

void CWorld3D::OnInterfacesInit(CGameClient *pClient)
{
	CComponent::OnInterfacesInit(pClient);
	m_Map.OnInterfacesInit(pClient);
}

void CWorld3D::OnMapLoad()
{
	m_Map.Clear();
	if(g_Config.m_Cl3d && Graphics()->Is3DSupported())
		m_Map.Prepare();
}

void CWorld3D::OnStateChange(int NewState, int OldState)
{
	if(NewState < IClient::STATE_ONLINE)
		m_Map.Clear();
}

bool CWorld3D::ShouldRender() const
{
	if(!g_Config.m_Cl3d || !Graphics()->Is3DSupported())
		return false;
	return Client()->State() == IClient::STATE_ONLINE || Client()->State() == IClient::STATE_DEMOPLAYBACK;
}

vec2 CWorld3D::AtDepth(vec2 Pos, float Depth) const
{
	return m_Frame.m_Eye + (Pos - m_Frame.m_Eye) * (1.0f - Depth / m_Frame.m_EyeDistance);
}

void CWorld3D::MoveEye(float FrameTime)
{
	const vec2 Center = GameClient()->m_Camera.m_Center;
	const vec2 Way = Center - m_LastCenter;
	m_LastCenter = Center;
	if(g_Config.m_Cl3dSway == 0)
	{
		m_EyeOffset = vec2(0.0f, 0.0f);
		return;
	}
	if(FrameTime <= 0.0f)
		return;

	// The eye stays behind when moving, so the sides that are ahead can be seen. The plane of the game
	// stays in place, no matter where the eye is.
	static constexpr float MAX_WAY = 10.0f * TILE_SIZE; // everything above is a teleport
	static constexpr float FAST = 1500.0f;
	static constexpr float MOUSE_RANGE = 400.0f;
	const vec2 Velocity = length(Way) < MAX_WAY ? Way / FrameTime / FAST : vec2(0.0f, 0.0f);
	const vec2 Mouse = GameClient()->m_Controls.m_aMousePos[g_Config.m_ClDummy] / MOUSE_RANGE;
	vec2 Target = Velocity * -6.0f + Mouse / std::max(length(Mouse), 1.0f) * -1.5f;
	Target = Target / std::max(length(Target) / 7.0f, 1.0f) * (g_Config.m_Cl3dSway / 100.0f);
	const vec2 EyeOffset = m_EyeOffset + (Target - m_EyeOffset) * (1.0f - std::exp(-FrameTime / 0.3f));
	// The position of the mouse can be invalid for a moment, this must not stay in the smoothed offset.
	m_EyeOffset = std::isfinite(EyeOffset.x) && std::isfinite(EyeOffset.y) ? EyeOffset : vec2(0.0f, 0.0f);
}

void CWorld3D::SetupFrame()
{
	const vec2 Center = GameClient()->m_Camera.m_Center;
	const float Zoom = GameClient()->m_Camera.m_Zoom;
	const CScreenRect View = Graphics()->MapScreenToWorld(Center.x, Center.y, 100.0f, 100.0f, 100.0f, 0.0f, 0.0f, Graphics()->ScreenAspect(), Zoom);

	C3DFrame &Frame = m_Frame;
	Frame.m_ViewTopLeft = View.m_TopLeft;
	Frame.m_ViewBottomRight = View.m_BottomRight;
	Frame.m_Eye = Center + (m_EyeOffset - vec2(0.0f, g_Config.m_Cl3dTilt)) * TILE_SIZE * Zoom;
	Frame.m_BackDepth = BACK_DEPTH * g_Config.m_Cl3dDepth / 100.0f;
	Frame.m_FreezeDepth = FREEZE_DEPTH * g_Config.m_Cl3dDepth / 100.0f;
	Frame.m_EyeDistance = std::max(34.0f * TILE_SIZE * Zoom, 6.0f * TILE_SIZE);

	// The shape of the terrain has to be known for everything that can be seen at the back of the
	// world and for things outside of the screen that throw shadows. It always has the same size, so
	// its pictures do not have to be created again when zooming.
	const vec2 ViewSize = View.Size();
	const float Margin = 0.14f * ViewSize.x;
	const float Scale = std::clamp(g_Config.m_Cl3dShape / 100.0f, 0.1f, 2.0f);
	static constexpr int BLOCK = 16;
	Frame.m_ShapeWidth = std::clamp(round_to_int(Graphics()->ScreenWidth() * Scale / BLOCK) * BLOCK, 256, 4096);
	Frame.m_ShapeHeight = std::max(round_to_int(Frame.m_ShapeWidth * (ViewSize.y + Margin) / (ViewSize.x + Margin) / BLOCK), 1) * BLOCK;
	const vec2 ShapeTopLeft = AtDepth(View.m_TopLeft, Frame.m_BackDepth);
	const vec2 ShapeBottomRight = AtDepth(View.m_BottomRight, Frame.m_BackDepth);
	float Texel = std::max((ShapeBottomRight.x - ShapeTopLeft.x + Margin) / Frame.m_ShapeWidth, (ShapeBottomRight.y - ShapeTopLeft.y + Margin) / Frame.m_ShapeHeight);
	// The sides of all tiles get the same colors if every tile is covered by a whole number of pixels.
	const int TilePixels = TILE_SIZE / Texel;
	if(TilePixels >= 8)
	{
		const int Step = TilePixels >= 16 ? 4 : 2; // also for smaller versions of the picture
		Texel = TILE_SIZE / (TilePixels - TilePixels % Step);
	}
	// The pixels stay at the same place in the world when the camera moves, this avoids flickering. It has to be
	// true for the smaller versions of the picture, too, so it only moves by whole blocks of pixels.
	const float BlockSize = BLOCK * Texel;
	const vec2 Middle = (ShapeTopLeft + ShapeBottomRight) / 2.0f;
	Frame.m_ShapeTopLeft.x = std::round((Middle.x - Frame.m_ShapeWidth * Texel / 2.0f) / BlockSize) * BlockSize;
	Frame.m_ShapeTopLeft.y = std::round((Middle.y - Frame.m_ShapeHeight * Texel / 2.0f) / BlockSize) * BlockSize;
	Frame.m_ShapeBottomRight = Frame.m_ShapeTopLeft + vec2(Frame.m_ShapeWidth, Frame.m_ShapeHeight) * Texel;
	Frame.m_CoversTees = m_Map.CoversTees();
	const uint8_t TerrainFlags = g_Config.m_ClOverlayEntities < 100 ? m_Map.TerrainFlags(Frame.m_ShapeTopLeft, Frame.m_ShapeBottomRight) : 0;
	Frame.m_HasTranslucentTerrain = (TerrainFlags & Map3DFlag::TRANSLUCENT) != 0;
	Frame.m_HasHalfTranslucentTerrain = (TerrainFlags & Map3DFlag::HALF_TRANSLUCENT) != 0;
	Frame.m_HasDarkTerrain = (TerrainFlags & Map3DFlag::DARK) != 0;

	// Flat surfaces that look at the viewer keep the colors of the map.
	Frame.m_SunDirection = normalize(vec3(-0.36f, -0.46f, 0.81f));
	Frame.m_SideColor = ColorRGBA(0.21f, 0.22f, 0.25f, 1.0f);
	Frame.m_SkyColor = ColorRGBA(0.33f, 0.37f, 0.44f, 1.0f);
	Frame.m_GroundColor = ColorRGBA(0.13f, 0.12f, 0.12f, 1.0f);
	Frame.m_SunColor = ColorRGBA((1.0f - Frame.m_SideColor.r) / Frame.m_SunDirection.z, (1.0f - Frame.m_SideColor.g) / Frame.m_SunDirection.z, (1.0f - Frame.m_SideColor.b) / Frame.m_SunDirection.z, 1.0f);
	Frame.m_FreezeColor = ColorRGBA(0.62f, 0.80f, 0.98f, g_Config.m_ClOverlayEntities ? 0.0f : g_Config.m_Cl3dFreeze / 100.0f);
	Frame.m_Time = Client()->LocalTime();
	Frame.m_Shadows = g_Config.m_Cl3dShadows / 100.0f;
	Frame.m_Occlusion = g_Config.m_Cl3dShadows > 0 ? 1.0f : 0.0f;
	Frame.m_Bloom = g_Config.m_Cl3dGlow / 100.0f;
	Frame.m_Blur = g_Config.m_Cl3dBlur / 100.0f;
	Frame.m_Vignette = 0.18f;
	Frame.m_Antialiasing = g_Config.m_Cl3dAntialiasing != 0;
	Frame.m_RenderScale = g_Config.m_Cl3dScale / 100.0f;
	Frame.m_DebugView = g_Config.m_Dbg3d;

	SetupLights();
}

void CWorld3D::OnRender()
{
	m_Active = false;
	m_WorldStarted = false;
	m_HasEntitiesBackground = false;
	m_Enabled = false;
	if(!ShouldRender())
		return;
	if(!m_Map.IsPrepared())
		m_Map.Prepare();
	if(!m_Map.IsReady())
		return;
	m_Enabled = true;
	if(!std::isfinite(GameClient()->m_Camera.m_Center.x) || !std::isfinite(GameClient()->m_Camera.m_Center.y))
		return;
	const float FrameTime = std::clamp(LocalTime() - m_LastLocalTime, 0.0f, 0.1f);
	m_LastLocalTime = LocalTime();
	m_AnimationTime += FrameTime * GameClient()->GetAnimationPlaybackSpeed();
	m_ObjectOrder = 0;
	MoveEye(FrameTime);
	SetupFrame();
	Graphics()->ClipDisable();
	Graphics()->Begin3D(m_Frame);
	m_Active = true;
}

const CWorld3D::CLayerInfo *CWorld3D::LayerInfo(const CRenderLayer &Layer) const
{
	const CMapItemGroup *pGroup = Layers()->GetGroup(Layer.GetGroup());
	return pGroup == nullptr ? nullptr : m_Map.LayerInfo(pGroup->m_StartLayer + Layer.GetLayer());
}

float CWorld3D::AreaDepth(EArea Area) const
{
	switch(Area)
	{
	case EArea::WALL:
		return m_Frame.m_BackDepth;
	case EArea::FREEZE:
		return m_Frame.m_FreezeDepth;
	case EArea::STANDING:
		// a bit behind the tees
		return STANDING_DEPTH * g_Config.m_Cl3dDepth / 100.0f;
	default:
		return m_Frame.m_FrontDepth;
	}
}

static void SetClip(C3DLayer *pLayer, const CMapItemGroup *pGroup, const CScreenRect &Rect)
{
	if(g_Config.m_GfxNoclip || pGroup->m_Version < 2 || !pGroup->m_UseClipping)
		return;
	const vec2 Size = Rect.Size();
	pLayer->m_Clip = true;
	const vec2 TopLeft = vec2(pGroup->m_ClipX, pGroup->m_ClipY);
	const vec2 BottomRight = TopLeft + vec2(pGroup->m_ClipW, pGroup->m_ClipH);
	pLayer->m_ClipTopLeft = (TopLeft - Rect.m_TopLeft) / Size;
	pLayer->m_ClipBottomRight = (BottomRight - Rect.m_TopLeft) / Size;
}

static C3DLayer PartOfLayer(E3DPart Part, float Depth)
{
	C3DLayer Layer3D;
	Layer3D.m_Part = Part;
	Layer3D.m_Depth = Depth;
	return Layer3D;
}

static E3DPart TerrainPart(const CWorld3DMap::CLayerInfo &Info)
{
	return Info.m_IsAfterForeground ? E3DPart::TERRAIN_AFTER_FOREGROUND : E3DPart::TERRAIN;
}

void CWorld3D::RenderWorldLayer(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params, C3DLayer Layer3D, bool Shape)
{
	// the same part of the world that is seen at this depth
	const CScreenRect Rect = Shape ?
					 CScreenRect(m_Frame.m_ShapeTopLeft, m_Frame.m_ShapeBottomRight) :
					 CScreenRect(AtDepth(m_Frame.m_ViewTopLeft, Layer3D.m_Depth), AtDepth(m_Frame.m_ViewBottomRight, Layer3D.m_Depth));

	Layer3D.m_Index = Info.m_Index;
	SetClip(&Layer3D, Info.m_pGroup, Rect);
	Graphics()->Set3DLayer(Layer3D);

	Graphics()->MapScreen(Rect.Move(vec2(Info.m_pGroup->m_OffsetX, Info.m_pGroup->m_OffsetY)));
	if(Layer.DoRender(Params))
		Layer.Render(Params);
}

void CWorld3D::RenderDecoration(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params)
{
	for(const CLayerPart &Part : Info.m_vParts)
	{
		C3DLayer Layer3D = PartOfLayer(E3DPart::NO_TERRAIN, AreaDepth(Part.m_Area));
		Layer3D.m_AreaMask = Info.m_AreaMask;
		Layer3D.m_AreaBits = Part.m_AreaBits;
		if(Info.m_HasThickness && (Part.m_Area == EArea::STANDING || Part.m_Area == EArea::FLOATING))
		{
			// darker copies behind the picture look like its sides
			static constexpr float STEP = 2.0f;
			const int NumCopies = Part.m_Area == EArea::STANDING ? 4 : 2;
			for(int Copy = NumCopies; Copy > 0; --Copy)
			{
				C3DLayer Behind = Layer3D;
				Behind.m_Depth -= Copy * STEP * g_Config.m_Cl3dDepth / 100.0f;
				Behind.m_Shade = 0.55f;
				RenderWorldLayer(Layer, Info, Params, Behind, false);
			}
		}
		RenderWorldLayer(Layer, Info, Params, Layer3D, false);
	}
}

void CWorld3D::RenderPlainLayer(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params)
{
	C3DLayer Layer3D;
	SetClip(&Layer3D, Info.m_pGroup, CScreenRect(m_Frame.m_ViewTopLeft, m_Frame.m_ViewBottomRight));
	Graphics()->Set3DLayer(Layer3D);

	const int ParallaxZoom = std::clamp(std::max(Info.m_pGroup->m_ParallaxX, Info.m_pGroup->m_ParallaxY), 0, 100);
	Graphics()->MapScreen(Graphics()->MapScreenToWorld(Params.m_Center.x, Params.m_Center.y, Info.m_pGroup->m_ParallaxX, Info.m_pGroup->m_ParallaxY, (float)ParallaxZoom,
		Info.m_pGroup->m_OffsetX, Info.m_pGroup->m_OffsetY, Graphics()->ScreenAspect(), Params.m_Zoom));
	if(Layer.DoRender(Params))
		Layer.Render(Params);
}

void CWorld3D::RenderBack(CMapLayers &MapLayers)
{
	CMapLayers &FrontLayers = GameClient()->m_MapLayersForeground;
	const CRenderLayerParams &Params = MapLayers.PrepareRender();
	const CRenderLayerParams &FrontParams = FrontLayers.PrepareRender();
	const bool Entities = Params.m_EntityOverlayVal == 100;

	const auto &&ForEachLayer = [&](CMapLayers &CurrentLayers, auto &&Function) {
		for(const auto &pLayer : CurrentLayers.RenderLayers())
		{
			if(pLayer->IsGroup())
				continue;
			const CLayerInfo *pInfo = LayerInfo(*pLayer);
			if(pInfo != nullptr)
				Function(*pLayer, *pInfo);
		}
	};
	const auto &&RenderTerrain = [&](bool Shape) {
		const auto &&RenderLayer = [&](CRenderLayer &Layer, const CLayerInfo &Info, CRenderLayerParams LayerParams) {
			if(Info.m_Place != EPlace::BACK && Info.m_Place != EPlace::FRONT)
				return;
			if(Info.m_IsEntities ? (Shape && !Entities) : !Info.m_HasTerrain)
				return;
			if(Shape && !Entities)
				LayerParams.m_EntityOverlayVal = 0;
			RenderWorldLayer(Layer, Info, LayerParams, PartOfLayer(TerrainPart(Info), m_Frame.m_FrontDepth), Shape);
		};
		ForEachLayer(MapLayers, [&](CRenderLayer &Layer, const CLayerInfo &Info) { RenderLayer(Layer, Info, Params); });
		ForEachLayer(FrontLayers, [&](CRenderLayer &Layer, const CLayerInfo &Info) { RenderLayer(Layer, Info, FrontParams); });
	};

	Graphics()->Start3DPass(E3DPass::TERRAIN_SHAPE);
	RenderTerrain(true);

	Graphics()->Start3DPass(E3DPass::BACKGROUND);
	if(m_HasEntitiesBackground)
	{
		Graphics()->Set3DLayer(C3DLayer());
		GameClient()->m_Background.RenderFlat();
	}
	if(!Entities)
	{
		ForEachLayer(MapLayers, [&](CRenderLayer &Layer, const CLayerInfo &Info) {
			if(Info.m_Place == EPlace::BACKGROUND)
				RenderPlainLayer(Layer, Info, Params);
		});
	}

	if(m_Frame.NeedsBehindTerrain())
	{
		Graphics()->Start3DPass(E3DPass::BEHIND_TERRAIN);
		ForEachLayer(MapLayers, [&](CRenderLayer &Layer, const CLayerInfo &Info) {
			if(Info.m_Place == EPlace::BACK && !Info.m_IsEntities)
				RenderWorldLayer(Layer, Info, Params, PartOfLayer(E3DPart::NO_TERRAIN, m_Frame.m_FrontDepth), false);
		});
	}

	Graphics()->Start3DPass(E3DPass::BACK_LAYERS);
	ForEachLayer(MapLayers, [&](CRenderLayer &Layer, const CLayerInfo &Info) {
		if(Info.m_Place != EPlace::BACK)
			return;
		if(Info.m_IsEntities)
		{
			if(Params.m_EntityOverlayVal > 0)
				RenderWorldLayer(Layer, Info, Params, PartOfLayer(E3DPart::NO_TERRAIN, 0.0f), false);
			return;
		}
		if(!Entities)
			RenderDecoration(Layer, Info, Params);
	});

	Graphics()->Start3DPass(E3DPass::TERRAIN_FRONT);
	RenderTerrain(false);

	Graphics()->Start3DPass(E3DPass::WORLD);
	m_WorldStarted = true;
	FindHiddenPlayers();
	RenderShadows();
	Graphics()->MapScreenToInterface(Params.m_Center.x, Params.m_Center.y, Params.m_Zoom);
}

void CWorld3D::RenderFront(CMapLayers &MapLayers)
{
	const CRenderLayerParams &Params = MapLayers.PrepareRender();
	Graphics()->Start3DPass(E3DPass::FRONT_LAYERS);
	for(const auto &pLayer : MapLayers.RenderLayers())
	{
		if(pLayer->IsGroup())
			continue;
		const CLayerInfo *pInfo = LayerInfo(*pLayer);
		if(pInfo == nullptr)
			continue;
		if(pInfo->m_Place == EPlace::FOREGROUND)
		{
			RenderPlainLayer(*pLayer, *pInfo, Params);
		}
		else if(pInfo->m_IsEntities)
		{
			RenderWorldLayer(*pLayer, *pInfo, Params, PartOfLayer(E3DPart::NO_TERRAIN, 0.0f), false);
		}
		else
		{
			if(pInfo->m_HasTerrain)
				RenderWorldLayer(*pLayer, *pInfo, Params, PartOfLayer(TerrainPart(*pInfo), m_Frame.m_FrontDepth), false);
			RenderWorldLayer(*pLayer, *pInfo, Params, PartOfLayer(E3DPart::NOT_COVERED, m_Frame.m_FrontDepth), false);
		}
	}
	Graphics()->MapScreenToInterface(Params.m_Center.x, Params.m_Center.y, Params.m_Zoom);
}

bool CWorld3D::RenderMapLayers(CMapLayers &MapLayers)
{
	if(!m_Active)
		return false;
	if(&MapLayers == &GameClient()->m_Background)
	{
		// the shape of the terrain has to be drawn first
		m_HasEntitiesBackground = true;
		return true;
	}
	if(&MapLayers == &GameClient()->m_MapLayersBackground)
	{
		RenderBack(MapLayers);
		return true;
	}
	if(&MapLayers == &GameClient()->m_MapLayersForeground)
	{
		RenderFront(MapLayers);
		return true;
	}
	return false;
}

void CWorld3D::Finish()
{
	if(!m_Active)
		return;
	Graphics()->End3D();
	m_Active = false;
	m_WorldStarted = false;
	// names are not part of the picture of the world, they stay sharp
	GameClient()->m_NamePlates.OnRender();
}
