#ifndef GAME_CLIENT_COMPONENTS_WORLD3D_H
#define GAME_CLIENT_COMPONENTS_WORLD3D_H

#include <base/color.h>
#include <base/vmath.h>

#include <engine/graphics3d.h>
#include <engine/shared/protocol.h>

#include <game/client/component.h>
#include <game/client/components/world3d_map.h>
#include <game/map/render_layer.h>

#include <array>
#include <bitset>
#include <cstdint>
#include <vector>

class CAnimState;
class CMapLayers;
class CTeeRenderInfo;

/**
 * Draws the world with depth, see engine/graphics3d.h. Only the look of the world changes: the plane
 * of the game is seen exactly like in 2D, the simulation and everything that is sent to the server
 * are not affected.
 *
 * Every map can be drawn in 3D without preparing it. The layers of the map are still drawn by
 * @link CRenderLayer @endlink, this component only decides which part of a layer belongs to the front
 * side of the terrain and how far all other parts are away.
 */
class CWorld3D : public CComponent
{
	/**
	 * Finishes the 3D picture after everything in the world has been drawn.
	 */
	class CFinish : public CComponent
	{
	public:
		int Sizeof() const override { return sizeof(*this); }
		void OnRender() override;
	};

public:
	CFinish m_Finish;

	int Sizeof() const override { return sizeof(*this); }
	void OnInterfacesInit(CGameClient *pClient) override;
	void OnMapLoad() override;
	void OnStateChange(int NewState, int OldState) override;
	void OnRender() override;

	/**
	 * @return `true` while the world is being drawn in 3D.
	 */
	bool IsActive() const { return m_Active; }

	/**
	 * Draws the layers of a map in 3D.
	 *
	 * @return `false` if the layers have to be drawn in 2D.
	 */
	bool RenderMapLayers(CMapLayers &MapLayers);

	// Solid versions of the objects that are drawn as flat pictures in 2D. The functions return `false`
	// if the 2D version has to be drawn instead.

	bool RendersObjects() const;
	/**
	 * Everything that is drawn until this function is called again belongs to one object. Its parts are
	 * put together in space. Objects cover all objects that have been drawn before, like in 2D.
	 */
	void StartObject();
	/**
	 * Same as @link StartObject @endlink for the parts of a player.
	 */
	void StartPlayer(int ClientId);
	bool RenderTee(const CAnimState *pAnim, const CTeeRenderInfo *pInfo, int Emote, vec2 Dir, vec2 Pos, float Alpha);
	bool RenderHand(const CTeeRenderInfo *pInfo, vec2 Pos, float Angle, float Alpha);
	bool RenderWeapon(int Weapon, vec2 Pos, float Angle, bool Flipped, float Alpha);
	bool RenderHook(vec2 HookPos, vec2 Dir, float Length, float Alpha);
	bool RenderProjectile(int Weapon, vec2 Pos, float Angle, float Alpha);
	bool RenderPickup(int Type, int Weapon, vec2 Pos, int Flags);
	bool RenderFlag(int Team, vec2 Pos);
	/**
	 * Draws the glow of a laser and lets it light the world. The laser itself is drawn like in 2D.
	 */
	void RenderBeam(vec2 From, vec2 To, float Width, ColorRGBA Color);

	/**
	 * Lights the world in the next frame.
	 */
	void AddLight(const C3DLight &Light);
	/**
	 * Adds a light that fades out.
	 */
	void AddFlash(vec2 Pos, float Radius, ColorRGBA Color, float Duration);

private:
	using EPlace = CWorld3DMap::EPlace;
	using EArea = CWorld3DMap::EArea;
	using CLayerPart = CWorld3DMap::CLayerPart;
	using CLayerInfo = CWorld3DMap::CLayerInfo;

	class CFlash
	{
	public:
		C3DLight m_Light;
		float m_StartTime;
		float m_Duration;
	};

	CWorld3DMap m_Map;
	bool m_Enabled = false;
	bool m_Active = false;
	bool m_WorldStarted = false;
	bool m_HasEntitiesBackground = false;
	int m_ObjectOrder = 0;
	bool m_ObjectIsHidden = false; // the current object is drawn in 2D
	std::bitset<MAX_CLIENTS> m_HiddenPlayers;
	float m_AnimationTime = 0.0f;
	float m_LastLocalTime = 0.0f;
	vec2 m_LastCenter = vec2(0.0f, 0.0f);
	/**
	 * Moves the position of the viewer, in tiles.
	 */
	vec2 m_EyeOffset = vec2(0.0f, 0.0f);
	C3DFrame m_Frame;
	std::vector<C3DLight> m_vLights;
	std::vector<C3DLight> m_vNextLights;
	std::vector<CFlash> m_vFlashes;
	std::vector<C3DShadow> m_vShadows;
	std::vector<C3DShadow> m_vNextShadows;

	bool ShouldRender() const;
	void MoveEye(float FrameTime);
	void SetupFrame();
	void SetupLights();

	vec2 AtDepth(vec2 Pos, float Depth) const;
	const CLayerInfo *LayerInfo(const CRenderLayer &Layer) const;
	float AreaDepth(EArea Area) const;
	void RenderWorldLayer(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params, C3DLayer Layer3D, bool Shape);
	/**
	 * Draws everything of a layer behind the tees that does not belong to the terrain.
	 */
	void RenderDecoration(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params);
	void RenderPlainLayer(CRenderLayer &Layer, const CLayerInfo &Info, const CRenderLayerParams &Params);
	void RenderBack(CMapLayers &MapLayers);
	void RenderFront(CMapLayers &MapLayers);
	void Finish();

	void RenderSprites(C3DSprite *pSprites, size_t Num);
	void RenderShadows();
	void FindHiddenPlayers();
	void AddShadow(vec2 Pos, float Radius, float Strength);
};

#endif
