// Shared by all shaders of the 3D rendering. Lengths are in tiles, y points downwards and z towards
// the viewer. The game takes place in the plane z = 0.
layout(std140) uniform Frame3D
{
	vec4 gEye; // xy: position, z: distance to the plane of the game
	vec4 gView; // xy: top left corner of the screen in the plane of the game, zw: size
	vec4 gScreen; // xy: size of the picture in pixels, zw: 1 / size
	vec4 gShape; // xy: top left corner of the terrain shape, zw: size
	vec4 gShapePx; // xy: size of the terrain shape in pixels, z: tiles per pixel, w: largest distance
	vec4 gSlab; // depth of x: front of the terrain, y: its back, z: back of freeze, w: radius of the edges
	vec4 gSun; // xyz: direction to the sun, w: strength of the shadows
	vec4 gSunColor;
	vec4 gSkyColor;
	vec4 gSideColor;
	vec4 gGroundColor;
	vec4 gFreezeColor;
	vec4 gMap; // xy: size of the map, z: time in seconds, w: number of lights
	vec4 gEffect; // x: ambient occlusion, 1 if there is y: translucent, z: half translucent, w: dark terrain
	vec4 gLightPos[24]; // xyz: start of the light, w: radius
	vec4 gLightEnd[24]; // xyz: its end
	vec4 gLightColor[24];
};

const float FAR_AWAY = -9.0; // depth of everything that is not part of the world

vec2 ScreenToGame(vec2 Pixel)
{
	vec2 Uv = Pixel * gScreen.zw;
	return gView.xy + vec2(Uv.x, 1.0 - Uv.y) * gView.zw;
}

vec2 GameToScreenUv(vec2 Game)
{
	vec2 Uv = (Game - gView.xy) / gView.zw;
	return vec2(Uv.x, 1.0 - Uv.y);
}

// position at the given depth which is seen at a position of the plane of the game
vec2 AtDepth(vec2 Game, float Depth)
{
	return gEye.xy + (Game - gEye.xy) * (1.0 - Depth / gEye.z);
}

vec2 ShapeUv(vec2 Pos)
{
	vec2 Uv = (Pos - gShape.xy) / gShape.zw;
	return vec2(Uv.x, 1.0 - Uv.y);
}

vec2 ShapeUvToPos(vec2 Uv)
{
	return gShape.xy + vec2(Uv.x, 1.0 - Uv.y) * gShape.zw;
}

// see Map3DFlag
const int SOLID = 1;
const int FREEZE = 2;
const int TRANSLUCENT = 4;
const int HALF_TRANSLUCENT = 8;
const int GRASS = 16;
const int DARK = 32;

// see Freeze3DShape
const float FREEZE_SHAPE_SIZE = 32.0;
const int FREEZE_SHAPE_COLUMNS = 16;
const int FREEZE_FILLED = 255;

// see C3DCell
ivec4 CellInfo(sampler2D CellSampler, vec2 Pos)
{
	ivec2 Cell = clamp(ivec2(floor(Pos)), ivec2(0), ivec2(gMap.xy) - 1);
	return ivec4(texelFetch(CellSampler, Cell, 0) * 255.0 + 0.5);
}

int FlagsAt(sampler2D CellSampler, vec2 Pos)
{
	return CellInfo(CellSampler, Pos).x;
}

// tells how much of a small area is filled with freeze
float FreezeAt(sampler2D CellSampler, sampler2D ShapeSampler, vec2 Pos)
{
	ivec4 Cell = CellInfo(CellSampler, Pos);
	if((Cell.x & FREEZE) == 0)
		return 0.0;
	if((Cell.x & SOLID) != 0 || Cell.y == FREEZE_FILLED)
		return 1.0;
	// the shapes next to each other must not be mixed
	const float BORDER = 0.5 / FREEZE_SHAPE_SIZE;
	vec2 PosInShape = clamp(fract(Pos), BORDER, 1.0 - BORDER);
	vec2 Shape = vec2(Cell.y % FREEZE_SHAPE_COLUMNS, Cell.y / FREEZE_SHAPE_COLUMNS);
	return textureLod(ShapeSampler, (Shape + PosInShape) / float(FREEZE_SHAPE_COLUMNS), 0.0).r;
}

const float NO_OUTLINE = 30000.0;
// The size of holes is stored as a part of 4 tiles. It is 0 for the art and 1 if there is a way out of the terrain.
const float HOLE_SCALE = 0.25;

// Takes the ways to the outlines from another pixel if they are shorter. xy leads to the outline of the
// terrain and zw to the one of freeze, Way leads to the other pixel.
void TakeCloser(inout vec4 Best, vec4 Seed, vec2 Way)
{
	vec4 New = Seed + vec4(Way, Way);
	if(Seed.x < NO_OUTLINE * 0.5 && dot(New.xy, New.xy) < dot(Best.xy, Best.xy))
		Best.xy = New.xy;
	if(Seed.z < NO_OUTLINE * 0.5 && dot(New.zw, New.zw) < dot(Best.zw, Best.zw))
		Best.zw = New.zw;
}

float Luminance(vec3 Color)
{
	return dot(Color, vec3(0.299, 0.587, 0.114));
}

float Hash(vec2 Pos)
{
	vec3 P = fract(vec3(Pos.xyx) * 0.1031);
	P += dot(P, P.yzx + 33.33);
	return fract((P.x + P.y) * P.z);
}
