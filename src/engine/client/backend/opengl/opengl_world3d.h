#ifndef ENGINE_CLIENT_BACKEND_OPENGL_OPENGL_WORLD3D_H
#define ENGINE_CLIENT_BACKEND_OPENGL_OPENGL_WORLD3D_H

#include <base/detect.h>

#if !defined(CONF_BACKEND_OPENGL_ES)

#include "opengl_sl_program.h"

#include <engine/graphics3d.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

class IStorage;

/**
 * Draws the world of the game with depth using OpenGL 3.3, see engine/graphics3d.h.
 *
 * The layers of the map are still drawn by the normal functions of the backend, but with the programs
 * from this class and into its pictures. The state of OpenGL which the backend relies on has to be
 * restored by the backend after every call of a function that draws.
 */
class COpenGLWorld3D
{
public:
	/**
	 * Uniforms with the properties of the current layer.
	 */
	class CLayerLocations
	{
	public:
		int m_Layer = -1;
		int m_Area = -1;
		int m_Target = -1;
	};
	template<typename TProgram>
	class CLayerProgram : public TProgram
	{
	public:
		CLayerLocations m_LayerLocations;
	};
	using CTileProgram = CLayerProgram<CGLSLTileProgram>;
	using CQuadProgram = CLayerProgram<CGLSLQuadProgram>;

	/**
	 * A texture of the backend with everything that is needed to use it.
	 */
	class CTextureInfo
	{
	public:
		TWGLuint m_Texture = 0;
		int m_Width = 0;
		int m_Height = 0;
	};
	class CSpriteTextures
	{
	public:
		CTextureInfo m_Picture;
		CTextureInfo m_Shape;
		CTextureInfo m_Marking;
		CTextureInfo m_Eyes;
	};

	bool Init(IStorage *pStorage, int MaxQuads);
	void Shutdown();

	void SetMap(int Width, int Height, const C3DCell *pCells, const uint8_t *pFreezeColors, const uint8_t *pFreezeShapes);
	void OnTextureDestroy(int Slot);

	/**
	 * Starts a frame if there is something to draw, see @link IsActive @endlink.
	 *
	 * @return `false` if the pictures that are needed could not be created.
	 */
	bool Begin(const C3DFrame &Frame, int ScreenX, int ScreenY, int ScreenWidth, int ScreenHeight, const ColorRGBA &ClearColor);
	void StartPass(E3DPass Pass);
	void SetLayer(const C3DLayer &Layer);
	void End();
	bool IsActive() const { return m_Active; }

	/**
	 * @return The program that has to be used for tiles of the current layer or `nullptr` if they are
	 * drawn like in 2D.
	 */
	CTileProgram *TileProgram(bool Textured, bool Border);
	/**
	 * @return The program that has to be used for quads of the current layer or `nullptr` if they are
	 * drawn like in 2D.
	 */
	CQuadProgram *QuadProgram(bool Textured, bool Grouped);
	/**
	 * Has to be called after the backend has set the state for the program.
	 */
	void PrepareLayer(const CLayerLocations &Locations);

	void DrawShadows(const C3DShadow *pShadows, int Num);

	/**
	 * Has to be called for all pictures before drawing them between @link BeginSprites @endlink and
	 * @link EndSprites @endlink.
	 */
	void PrepareSprite(const C3DSprite &Sprite, const CSpriteTextures &Textures);
	void BeginSprites();
	void DrawSprite(const C3DSprite &Sprite, const CSpriteTextures &Textures);
	void EndSprites();

	/**
	 * Scale from pixels of the screen to pixels of the current picture.
	 */
	float ScreenScale() const { return m_Frame.m_RenderScale; }

private:
	enum class ELayerVariant
	{
		SHAPE,
		SURFACE,
		FLAT,
		NUM,
	};

	enum class ESampler
	{
		NEAREST,
		LINEAR,
		MIPMAP,
		NUM,
	};

	class CTarget
	{
	public:
		TWGLuint m_Texture = 0;
		TWGLuint m_Framebuffer = 0;
		int m_Width = 0;
		int m_Height = 0;
	};

	class CProgram : public CGLSLProgram
	{
	public:
		void SetSampler(const char *pName, int Unit);
		int Location(const char *pName);

	private:
		std::map<std::string, int> m_Locations;
	};

	class CInflation
	{
	public:
		TWGLuint m_Shape = 0;
		TWGLuint m_Paint = 0; // the picture without its painted outline
	};
	/**
	 * Slots of the textures of the picture and its shape, position of the picture in its texture.
	 */
	using CInflationKey = std::tuple<int, int, float, float>;

	IStorage *m_pStorage = nullptr;
	bool m_Active = false;
	C3DFrame m_Frame;
	C3DLayer m_Layer;
	E3DPass m_Pass = E3DPass::TERRAIN_SHAPE;

	// where the finished picture goes
	int m_ScreenFramebuffer = 0;
	int m_ScreenX = 0;
	int m_ScreenY = 0;
	int m_ScreenWidth = 0;
	int m_ScreenHeight = 0;
	int m_Width = 0;
	int m_Height = 0;
	ColorRGBA m_ClearColor;

	TWGLuint m_VertexArray = 0;
	TWGLuint m_FrameBuffer = 0; // uniform buffer
	std::array<TWGLuint, (size_t)ESampler::NUM> m_aSamplers = {};

	TWGLuint m_MapTexture = 0;
	TWGLuint m_FreezeTexture = 0;
	TWGLuint m_FreezeShapeTexture = 0;
	int m_MapWidth = 0;
	int m_MapHeight = 0;
	bool m_MapHasFreeze = false;

	CTarget m_Shape;
	CTarget m_Holes;
	std::array<CTarget, 2> m_aFilled;
	CTarget m_Mask;
	std::array<CTarget, 2> m_aSeeds;
	std::array<CTarget, 2> m_aHalfSeeds;
	std::array<CTarget, 2> m_aFields;
	// Only used if there is translucent terrain. They have half of the size, because its edges have less contrast.
	CTarget m_TranslucentMask;
	std::array<CTarget, 2> m_aTranslucentFields;
	CTarget m_Color; // art of the world
	CTarget m_Behind; // what is behind half translucent terrain, only used if there is some
	TWGLuint m_SurfaceTexture = 0;
	TWGLuint m_WorldFramebuffer = 0; // color, surface and depth
	CTarget m_Lit; // the lit world
	CTarget m_World; // the lit world without tees, only used if the terrain covers them
	TWGLuint m_DepthTexture = 0;
	TWGLuint m_LitDepthFramebuffer = 0;
	CTarget m_Final;
	CTarget m_Half; // half of the size
	std::array<CTarget, 2> m_aSmall; // quarter of the size, for blurred pictures
	std::array<std::array<CTarget, 2>, 3> m_aaBloom;

	std::unique_ptr<CProgram> m_pHolesProgram;
	std::unique_ptr<CProgram> m_pFillProgram;
	std::unique_ptr<CProgram> m_pMaskProgram;
	std::unique_ptr<CProgram> m_pSeedProgram;
	std::unique_ptr<CProgram> m_pReduceProgram;
	std::unique_ptr<CProgram> m_pFloodProgram;
	std::unique_ptr<CProgram> m_pEnlargeProgram;
	std::unique_ptr<CProgram> m_pFieldProgram;
	std::unique_ptr<CProgram> m_pFieldSmoothProgram;
	std::unique_ptr<CProgram> m_pSidesProgram;
	std::unique_ptr<CProgram> m_pTranslucentProgram;
	std::unique_ptr<CProgram> m_pWorldProgram;
	std::unique_ptr<CProgram> m_pFreezeProgram;
	std::unique_ptr<CProgram> m_pShadowProgram;
	std::unique_ptr<CProgram> m_pSpriteProgram;
	std::unique_ptr<CProgram> m_pInflateSeedProgram;
	std::unique_ptr<CProgram> m_pInflateDistanceProgram;
	std::unique_ptr<CProgram> m_pInflateRimProgram;
	std::unique_ptr<CProgram> m_pInflateWayProgram;
	std::unique_ptr<CProgram> m_pInflatePaintProgram;
	std::unique_ptr<CProgram> m_pInflateSmoothProgram;
	std::unique_ptr<CProgram> m_pInflateStartProgram;
	std::unique_ptr<CProgram> m_pInflateProgram;
	std::unique_ptr<CProgram> m_pBlurProgram;
	std::unique_ptr<CProgram> m_pFinalProgram;
	std::unique_ptr<CProgram> m_pAntialiasProgram;
	std::unique_ptr<CProgram> m_pCopyProgram;
	// first index is the variant, second one is 1 for textured, third one is 1 for borders or groups
	std::array<std::array<std::array<std::unique_ptr<CTileProgram>, 2>, 2>, (size_t)ELayerVariant::NUM> m_aaapTilePrograms;
	std::array<std::array<std::array<std::unique_ptr<CQuadProgram>, 2>, 2>, (size_t)ELayerVariant::NUM> m_aaapQuadPrograms;

	std::map<CInflationKey, CInflation> m_Inflations;
	TWGLuint m_InflateFramebuffer = 0;
	int m_InflationsLeft = 0; // how many can be calculated in the current frame

	TWGLuint LoadShader(const std::vector<const char *> &vpFiles, int Type, const std::string &Defines);
	bool LinkProgram(CGLSLProgram *pProgram, const std::vector<const char *> &vpVertexFiles, const std::vector<const char *> &vpFragmentFiles, const std::string &Defines);
	std::unique_ptr<CProgram> LoadProgram(const char *pVertexFile, const char *pFragmentFile, bool NeedsLight);
	bool LoadLayerPrograms(int MaxQuads);

	bool CreateTarget(CTarget *pTarget, int Width, int Height, int Format, bool Mipmaps = false);
	void DestroyTarget(CTarget *pTarget);
	bool ResizeScreenTargets(int Width, int Height);
	bool ResizeShapeTargets(int Width, int Height);
	bool ResizeTranslucentTargets(int Width, int Height);
	void DestroyTargets();

	void UploadFrame();
	void Bind(int Unit, TWGLuint Texture, ESampler Sampler);
	void Target(TWGLuint Framebuffer, int Width, int Height);
	void DrawFull();
	void Halve(TWGLuint Source);
	void Blur(TWGLuint Source, std::array<CTarget, 2> &aTargets, float Threshold, float Spread);

	void FillSmallHoles();
	void CalculateField(bool Translucent);
	void DrawSides(bool HalfTranslucent);
	void DrawTranslucentSides();
	void LightWorld(bool Front);
	void FillFreeze();
	bool GetLayerVariant(ELayerVariant &Variant) const;

	void DestroyInflation(CInflation *pInflation);
	CInflation Inflate(const C3DSprite &Sprite, const CSpriteTextures &Textures);
	static CInflationKey InflationKey(const C3DSprite &Sprite);
};

#endif

#endif
