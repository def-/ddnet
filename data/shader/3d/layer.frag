// Tiles and quads of the map, drawn as flat pictures at the depth of their layer. The vertex shaders
// are the ones of the 2D rendering.
#if defined(TW_TILE_TEXTURED)
uniform sampler2DArray gTextureSampler;
#elif defined(TW_QUAD_TEXTURED)
uniform sampler2D gTextureSampler;
#endif
uniform sampler2D gCellSampler;
#ifdef TW_3D_FLAT
uniform sampler2D gWorldSampler;
uniform sampler2D gFrontSampler; // front side of the terrain without its light
#endif

#ifdef TW_3D_QUAD
#ifndef TW_QUAD_GROUPED
uniform vec4 gVertColors[TW_MAX_QUADS];
flat in int QuadIndex;
#else
uniform vec4 gVertColors[1];
#define QuadIndex 0
#endif
noperspective in vec4 QuadColor;
#ifdef TW_QUAD_TEXTURED
noperspective in vec2 TexCoord;
#endif
#else
uniform vec4 gVertColor;
#ifdef TW_TILE_TEXTURED
#ifdef TW_3D_BORDER
noperspective centroid in vec3 TexCoord;
#else
noperspective in vec3 TexCoord;
#endif
#endif
#endif

uniform vec4 gLayer; // x: depth, y: index, z: part (see below), w: brightness of copies that give the layer some thickness
uniform ivec2 gLayerArea; // only tiles are drawn whose bits (y) are the same at this mask (x)
uniform vec4 gTarget; // position of a pixel in the layer: xy + pixel * zw

// see E3DPart
const int PART_ALL = 0;
const int PART_TERRAIN = 1;
const int PART_TERRAIN_AFTER_FOREGROUND = 2;
const int PART_NOT_COVERED = 4;

#if defined(TW_3D_SHAPE)
out vec4 Color;
#elif defined(TW_3D_SURFACE)
layout(location = 0) out vec4 Color;
layout(location = 1) out vec4 Surface; // xy: normal, z: depth
#else
out vec4 Color;
#endif

// The edge of a tile can lie in the tile next to it because of rounding errors. There would be gaps if
// it was not drawn as a part of its own tile.
vec2 MiddleOfTile(vec2 Pos)
{
#if defined(TW_TILE_TEXTURED) && !defined(TW_3D_QUAD)
	mat2 ToTexture = mat2(dFdx(TexCoord.xy) / gTarget.z, dFdy(TexCoord.xy) / gTarget.w);
#ifdef TW_3D_BORDER
	return Pos + inverse(ToTexture) * (0.5 - fract(TexCoord.xy));
#else
	return Pos + inverse(ToTexture) * (0.5 - TexCoord.xy);
#endif
#else
	return Pos;
#endif
}

bool IsHidden(vec2 Pos)
{
	ivec2 Cell = clamp(ivec2(floor(Pos)), ivec2(0), ivec2(gMap.xy) - 1);
	vec4 Info = floor(texelFetch(gCellSampler, Cell, 0) * 255.0 + 0.5);
	if(((int(Info.z) | (int(Info.w) << 8)) & gLayerArea.x) != gLayerArea.y)
		return true;
	bool Terrain = (int(Info.x) & 1) != 0 && gLayer.y >= Info.y;
	return Terrain != (int(gLayer.z) <= PART_TERRAIN_AFTER_FOREGROUND);
}

void main()
{
	// The texture has to be read before pixels are discarded, because the level of detail is undefined
	// next to discarded pixels.
#ifdef TW_3D_QUAD
	vec4 C = QuadColor * gVertColors[QuadIndex];
#ifdef TW_QUAD_TEXTURED
	C *= texture(gTextureSampler, TexCoord);
#endif
#else
	vec4 C = gVertColor;
#ifdef TW_TILE_TEXTURED
#ifdef TW_3D_BORDER
	C *= textureGrad(gTextureSampler, vec3(fract(TexCoord.xy), TexCoord.z), dFdx(TexCoord.xy), dFdy(TexCoord.xy));
#else
	C *= texture(gTextureSampler, TexCoord);
#endif
#endif
#endif
	vec2 Pos = gTarget.xy + gl_FragCoord.xy * gTarget.zw;
	vec2 Middle = MiddleOfTile(Pos);
	int Part = int(gLayer.z);
	if(Part != PART_ALL && IsHidden(Middle))
		discard;
	bool IsTerrain = Part == PART_TERRAIN || Part == PART_TERRAIN_AFTER_FOREGROUND;
	bool ShowsOwnArt = Part == PART_TERRAIN_AFTER_FOREGROUND && C.a < 0.99;

#if defined(TW_3D_SHAPE)
	Color = vec4(C.rgb * C.a, C.a);
#elif defined(TW_3D_SURFACE)
	if(gLayer.w < 1.0)
	{
		vec3 Side = C.rgb * gLayer.w;
		// dark text has to stay readable
		if(gLayer.x > 0.0)
			Side = mix(vec3(0.5), Side, smoothstep(0.1, 0.35, Luminance(C.rgb)));
		// something translucent would get more opaque with every copy
		C = vec4(Side, smoothstep(0.85, 0.97, C.a));
	}
	if(C.a < 0.004 || ShowsOwnArt)
		discard;
	vec2 Normal = vec2(0.0);
	if(IsTerrain)
	{
		// the edges of the terrain are round
		float Round = clamp(1.0 + Terrain(Pos) / gSlab.w, 0.0, 1.0);
		if(Round > 0.0)
			Normal = TerrainNormal(Pos) * Round * 0.96;
	}
	Color = C;
	Surface = vec4(Normal, gLayer.x, C.a);
#else
	// the terrain is not only the art of this layer, but it covers the tees where the art does
	if(IsTerrain && !ShowsOwnArt)
		C.rgb = texelFetch(gWorldSampler, ivec2(gl_FragCoord.xy), 0).rgb;
	// this layer is behind the art of the terrain, although it is drawn later
	if(Part == PART_NOT_COVERED)
		C.a *= 1.0 - texelFetch(gFrontSampler, ivec2(gl_FragCoord.xy), 0).a;
	Color = C;
#endif
}
