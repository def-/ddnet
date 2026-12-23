#ifndef ENGINE_GRAPHICS3D_H
#define ENGINE_GRAPHICS3D_H

#include <base/color.h>
#include <base/vmath.h>

#include <array>
#include <cstdint>

// The world of the game can be drawn with depth. Positions are in the same world units that are
// used everywhere else in the client, i.e. 32 units are one tile and y points downwards. The depth
// z is 0 in the plane in which the game takes place and grows towards the viewer.
//
// The eye looks perpendicular onto the plane of the game through a shifted lens. Everything in the
// plane z = 0 is therefore seen exactly where the 2D rendering would draw it, no matter where the
// eye is. Any other plane is only scaled and moved, so the layers of a map can be drawn with the
// same functions as in 2D by changing the mapping of the screen.

/**
 * Passes of the 3D rendering, in the order in which they have to be started in every frame.
 */
enum class E3DPass
{
	/**
	 * Art of the solid tiles seen from the front. The shape of the terrain is derived from it.
	 */
	TERRAIN_SHAPE,
	/**
	 * Everything that is far behind the world, drawn like in 2D.
	 */
	BACKGROUND,
	/**
	 * The background and the layers of the world behind the tees like in 2D. This is seen through half translucent
	 * terrain and reflected by the sides of dark terrain. It is only needed if there is some, see
	 * @link C3DFrame::NeedsBehindTerrain @endlink.
	 */
	BEHIND_TERRAIN,
	/**
	 * Layers of the world behind the tees. The sides of the terrain are drawn before them.
	 */
	BACK_LAYERS,
	/**
	 * Art of the solid tiles on the front side of the terrain.
	 */
	TERRAIN_FRONT,
	/**
	 * The world has been lit, everything is drawn on top of it from now on.
	 */
	WORLD,
	/**
	 * Freeze is filled and the layers in front of the tees follow.
	 */
	FRONT_LAYERS,
};

/**
 * Part of a layer that should be drawn.
 */
enum class E3DPart
{
	ALL,
	/**
	 * Only what belongs to the front side of the terrain. The lit terrain is shown instead of the art in
	 * the pass @link E3DPass::FRONT_LAYERS @endlink, so it covers the tees, see @link C3DFrame::m_CoversTees @endlink.
	 */
	TERRAIN,
	/**
	 * The same for a layer that is drawn after a layer of the foreground. Where it is translucent, the lit terrain
	 * must not cover the foreground, so it does not contain the art of this layer there and the art itself is shown.
	 */
	TERRAIN_AFTER_FOREGROUND,
	/**
	 * Only what does not belong to the front side of the terrain. This includes walls behind it.
	 */
	NO_TERRAIN,
	/**
	 * The same, but only where the art on the front side of the terrain does not cover it.
	 */
	NOT_COVERED,
};

/**
 * Selects how the following tiles and quads are drawn.
 */
class C3DLayer
{
public:
	/**
	 * Position of the layer in the map, compared with the lowest terrain layer of each tile.
	 */
	int m_Index = 0;
	E3DPart m_Part = E3DPart::ALL;
	float m_Depth = 0.0f;
	/**
	 * Only tiles are drawn whose @link C3DCell::m_aAreaBits @endlink are equal to @link m_AreaBits @endlink
	 * at the bits of this mask.
	 */
	int m_AreaMask = 0;
	int m_AreaBits = 0;
	/**
	 * Brightness of a copy that is drawn behind the layer to give it some thickness. Only the opaque
	 * parts of the layer are drawn if this is less than 1.
	 */
	float m_Shade = 1.0f;
	/**
	 * Clip region as a fraction of the size of the target.
	 */
	bool m_Clip = false;
	vec2 m_ClipTopLeft = vec2(0.0f, 0.0f);
	vec2 m_ClipBottomRight = vec2(1.0f, 1.0f);
};

namespace Map3DFlag
{
	inline constexpr uint8_t SOLID = 1 << 0;
	/**
	 * All kinds of freeze.
	 */
	inline constexpr uint8_t FREEZE = 1 << 1;
	/**
	 * The art of this solid tile is translucent like glass.
	 */
	inline constexpr uint8_t TRANSLUCENT = 1 << 2;
	/**
	 * The art of this solid tile is not opaque, but more than what is behind it can be seen.
	 */
	inline constexpr uint8_t HALF_TRANSLUCENT = 1 << 3;
	/**
	 * Grass grows on top of this tile if there is no other tile above it.
	 */
	inline constexpr uint8_t GRASS = 1 << 4;
	/**
	 * The art of this solid tile is almost black, so light alone does not make its sides look different from its front.
	 */
	inline constexpr uint8_t DARK = 1 << 5;
}

/**
 * Freeze does not always fill the whole tile. All different shapes are parts of one picture, which has one
 * byte for each pixel that tells how much of it is filled.
 */
namespace Freeze3DShape
{
	/**
	 * Width and height of a shape in pixels.
	 */
	inline constexpr int SIZE = 32;
	/**
	 * Number of shapes next to each other.
	 */
	inline constexpr int NUM_COLUMNS = 16;
	/**
	 * Width and height of the picture in pixels.
	 */
	inline constexpr int PICTURE_SIZE = SIZE * NUM_COLUMNS;
	/**
	 * Index for freeze that fills the whole tile. There are fewer shapes than this.
	 */
	inline constexpr uint8_t FILLED = 255;
}

/**
 * Largest width and height of a map that can be drawn in 3D, in tiles.
 */
inline constexpr int MAX_3D_MAP_SIZE = 8192;

/**
 * Properties of a tile of the map which are needed by the 3D rendering. This is also the layout of the
 * data that is uploaded.
 */
class C3DCell
{
public:
	/**
	 * See @link Map3DFlag @endlink.
	 */
	uint8_t m_Flags;
	/**
	 * Index of the lowest layer that belongs to the terrain. For freeze it is the index of its shape
	 * instead, see @link Freeze3DShape @endlink.
	 */
	uint8_t m_TerrainLayer;
	/**
	 * Tells to which part of a layer the tile belongs if the parts have different depths. The layers
	 * use different bits.
	 */
	std::array<uint8_t, 2> m_aAreaBits;
};

/**
 * A light with the shape of a line. It is a point if both ends are at the same place.
 */
class C3DLight
{
public:
	vec3 m_Pos = vec3(0.0f, 0.0f, 0.0f);
	vec3 m_End = vec3(0.0f, 0.0f, 0.0f);
	float m_Radius = 0.0f;
	ColorRGBA m_Color = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
};

/**
 * Everything that stays the same while one frame is drawn.
 */
class C3DFrame
{
public:
	static constexpr int MAX_LIGHTS = 24;

	// camera
	vec2 m_Eye = vec2(0.0f, 0.0f);
	float m_EyeDistance = 1024.0f;
	vec2 m_ViewTopLeft = vec2(0.0f, 0.0f);
	vec2 m_ViewBottomRight = vec2(0.0f, 0.0f);

	// part of the world for which the shape of the terrain is determined
	vec2 m_ShapeTopLeft = vec2(0.0f, 0.0f);
	vec2 m_ShapeBottomRight = vec2(0.0f, 0.0f);
	int m_ShapeWidth = 0;
	int m_ShapeHeight = 0;
	float m_ShapeRange = 112.0f;

	// depths of the world
	float m_FrontDepth = 16.0f;
	float m_BackDepth = -96.0f;
	float m_FreezeDepth = -20.0f;
	float m_EdgeRadius = 10.0f;

	// light
	vec3 m_SunDirection = vec3(0.0f, 0.0f, 1.0f);
	ColorRGBA m_SunColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	ColorRGBA m_SkyColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	ColorRGBA m_SideColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	ColorRGBA m_GroundColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	ColorRGBA m_FreezeColor = ColorRGBA(0.8f, 0.9f, 1.0f, 0.5f);
	std::array<C3DLight, MAX_LIGHTS> m_aLights;
	int m_NumLights = 0;
	float m_Time = 0.0f;

	// strength of the effects, 0 turns them off
	float m_Shadows = 1.0f;
	float m_Occlusion = 1.0f;
	float m_Bloom = 1.0f;
	float m_Blur = 0.0f;
	float m_Vignette = 0.0f;
	bool m_Antialiasing = true;
	/**
	 * Tells if there are layers in front of the tees that belong to the terrain.
	 */
	bool m_CoversTees = false;
	/**
	 * Tells if there are tiles with @link Map3DFlag::TRANSLUCENT @endlink that can be seen. They are treated
	 * like all other tiles otherwise.
	 */
	bool m_HasTranslucentTerrain = false;
	/**
	 * The same for @link Map3DFlag::HALF_TRANSLUCENT @endlink.
	 */
	bool m_HasHalfTranslucentTerrain = false;
	/**
	 * The same for @link Map3DFlag::DARK @endlink.
	 */
	bool m_HasDarkTerrain = false;
	/**
	 * @return `true` if the pass @link E3DPass::BEHIND_TERRAIN @endlink is needed.
	 */
	bool NeedsBehindTerrain() const { return m_HasHalfTranslucentTerrain || m_HasDarkTerrain; }
	/**
	 * Resolution of the world relative to the resolution of the screen.
	 */
	float m_RenderScale = 1.0f;
	/**
	 * Shows an intermediate result instead of the finished frame.
	 */
	int m_DebugView = 0;
};

/**
 * A picture that fills a texture or a part of it.
 */
class C3DPicture
{
public:
	int m_Texture = -1;
	/**
	 * Position and size of the part, the whole texture has the size 1.
	 */
	std::array<float, 4> m_aPart = {0.0f, 0.0f, 1.0f, 1.0f};
};

/**
 * A picture that is inflated to a solid object: a disc becomes a ball.
 */
class C3DSprite
{
public:
	vec3 m_Pos = vec3(0.0f, 0.0f, 0.0f);
	vec2 m_Size = vec2(64.0f, 64.0f);
	/**
	 * Depth of the object relative to its natural depth.
	 */
	float m_Thickness = 1.0f;
	/**
	 * Unit vectors of the object, the third one is perpendicular to them.
	 */
	vec3 m_AxisX = vec3(1.0f, 0.0f, 0.0f);
	vec3 m_AxisY = vec3(0.0f, 1.0f, 0.0f);

	C3DPicture m_Picture;
	/**
	 * Picture whose opaque part gives the object its shape in addition to @link m_Picture @endlink.
	 */
	C3DPicture m_Shape;
	ColorRGBA m_Color = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	bool m_FlipX = false;
	bool m_FlipY = false;

	/**
	 * Is painted onto the object and has the same size as @link m_Picture @endlink.
	 */
	C3DPicture m_Marking;
	ColorRGBA m_MarkingColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);

	/**
	 * Is painted onto the object at the positions of the eyes. The second eye is mirrored.
	 */
	C3DPicture m_Eyes;
	ColorRGBA m_EyeColor = ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f);
	int m_NumEyes = 0;
	std::array<vec2, 2> m_aEyePos = {vec2(0.0f, 0.0f), vec2(0.0f, 0.0f)};
	vec2 m_EyeSize = vec2(0.0f, 0.0f);

	/**
	 * Largest width of the dark outline that is painted at the rim of the picture. It is replaced by the
	 * color next to it, because the outline of a solid object depends on the direction of the view.
	 */
	float m_Rim = 0.0f;
	/**
	 * Only the bright parts of the picture become solid. The dark ones are shown flat behind them, which
	 * keeps parts apart that are only separated by an outline, like the links of a chain.
	 */
	bool m_FlatOutline = false;

	float m_Gloss = 0.3f;
	/**
	 * Width of the outline that is drawn instead.
	 */
	float m_Outline = 0.0f;
	/**
	 * Objects with a higher order cover all objects with a lower order.
	 */
	int m_Order = 0;
};

/**
 * A ball that throws a soft shadow onto the world.
 */
class C3DShadow
{
public:
	vec3 m_Pos = vec3(0.0f, 0.0f, 0.0f);
	float m_Radius = 0.0f;
	float m_Strength = 1.0f;
};

#endif
