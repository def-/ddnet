// The sides of the terrain. It is the shape of the front pulled into the depth, so following the way
// of the view through the slab leads to the side that is seen.
uniform sampler2D gShapeSampler;
uniform sampler2D gCellSampler;
uniform sampler2D gSurfaceSampler;
uniform float gHalfTranslucent; // 1 for the sides which are as translucent as the front, 0 for all others

layout(location = 0) out vec4 Color;
layout(location = 1) out vec4 Surface;

// The outline of the art and the one of the distance field are not exactly the same, so the sides
// begin this far inside. The front side covers them where it is opaque.
const float EDGE = 0.1;

vec4 Art(vec2 Pos, float Lod)
{
	vec4 C = textureLod(gShapeSampler, ShapeUv(Pos), Lod);
	return vec4(C.rgb / max(C.a, 0.02), C.a);
}

// Tells if the terrain is covered by something: 0 if it is not, otherwise how far the color of the rim is
// away from the color of the ground below it. y: 1 for grass, 0 for something else like snow.
vec2 Cover(vec3 Rim, vec2 Pos, vec2 Normal)
{
	vec4 Below = Art(Pos - Normal * 0.75, 3.0);
	if(Below.a < 0.6 || Normal.y > -0.5)
		return vec2(0.0);
	float Top = smoothstep(0.5, 0.8, -Normal.y);
	if((FlagsAt(gCellSampler, Pos - Normal * 0.3) & GRASS) != 0)
	{
		// stones often have an outline with another color, but it is thinner than grass
		vec3 Deeper = Art(Pos - Normal * 0.2, 2.0).rgb;
		float Difference = min(length(Rim - Below.rgb), length(Deeper - Below.rgb));
		float Outline = smoothstep(0.7, 1.1, length(Rim - Deeper) / max(Difference, 0.01));
		return vec2(smoothstep(0.08, 0.2, Difference) * (1.0 - Outline) * Top, 1.0);
	}
	// other tilesets: something green on top of ground with another color
	vec3 Difference = Rim / max(Luminance(Rim), 0.03) - Below.rgb / max(Luminance(Below.rgb), 0.03);
	float Green = smoothstep(0.06, 0.16, (Rim.g - max(Rim.r, Rim.b)) / max(Rim.g, 0.03));
	return vec2(smoothstep(0.15, 0.35, length(Difference)) * Top, Green);
}

bool IsHalfTranslucent(vec2 Pos)
{
	return gEffect.z > 0.5 && (FlagsAt(gCellSampler, Pos) & HALF_TRANSLUCENT) != 0;
}

// Opacity of the terrain at a position at its outline, without the soft edge of the art.
float OpacityAt(vec2 Pos, vec2 Normal)
{
	float Opacity = 0.0;
	for(int i = 1; i <= 4; ++i)
		Opacity = max(Opacity, Art(Pos - Normal * (0.11 * float(i)), 0.0).a);
	return clamp(Opacity, 0.05, 1.0);
}

const float BLADE_ROW = 0.19;
const float BLADE_WIDTH = 0.12;
const float BLADE_HEIGHT = 0.28;
const float BLADE_LIGHT = 0.95; // average brightness

// The view crosses some rows of blades before it reaches the ground at the depth T. Rise is how fast it
// comes closer to the ground. The result is the brightness, how much of the ground is covered and the depth
// of the blades that cover it.
vec3 Blades(vec2 Start, vec2 Way, float T, float Rise, float Size, float Pixel)
{
	float Deep = min(T, gSlab.x - gSlab.y);
	float Row = max(ceil((T - BLADE_HEIGHT * Size / Rise) / BLADE_ROW), 0.0);
	float Light = 0.0, Covered = 0.0, First = T;
	// details that are not much larger than a pixel would flicker when moving
	float Contrast = 1.0 - smoothstep(0.12, 0.45, Pixel / BLADE_WIDTH) * 0.8;
	for(int i = 0; i < 12 && Covered < 0.97; ++i, Row += 1.0)
	{
		float Depth = Row * BLADE_ROW;
		if(Depth > Deep)
			break;
		float Height = (T - Depth) * Rise / (BLADE_HEIGHT * Size);
		float X = Start.x + Way.x * Depth;
		float Wind = sin(gMap.z * 1.7 + X * 0.6 + Row * 0.35) * 0.35;
		float Along = X / BLADE_WIDTH + Row * 0.39;
		float Cell = floor(Along);
		float RowCovered = 0.0, RowLight = 0.0;
		for(int j = -1; j <= 1; ++j)
		{
			float Id = Cell + float(j);
			float A = Hash(vec2(Id, Row)), B = Hash(vec2(Row + 17.0, Id));
			float F = Height / mix(0.4, 1.0, A);
			if(F >= 1.0)
				continue;
			float Middle = Id + 0.5 + (B - 0.5) * 0.5 + ((B - 0.5) * 1.4 + Wind) * F * F;
			float C = clamp((0.55 * (1.0 - F) - abs(Along - Middle)) * BLADE_WIDTH / Pixel + 0.5, 0.0, 1.0);
			if(C > RowCovered)
			{
				RowCovered = C;
				RowLight = mix(BLADE_LIGHT, mix(0.62, 1.3, F) * mix(0.82, 1.14, A), Contrast);
			}
		}
		Light += (1.0 - Covered) * RowCovered * RowLight;
		Covered += (1.0 - Covered) * RowCovered;
		if(Covered > 0.5 && First == T)
			First = Depth;
	}
	return vec3(Light, Covered, First);
}

void main()
{
	vec2 Game = ScreenToGame(gl_FragCoord.xy);
	vec2 Way = (Game - gEye.xy) / gEye.z; // sideways for each tile into the depth
	float Slope = max(length(Way), 1e-4);
	float Deep = gSlab.x - gSlab.y;

	vec2 Pos = AtDepth(Game, gSlab.x);
	float Dist = Terrain(Pos);
	if(Dist <= -EDGE)
		discard; // the front side is seen, everything behind it is seen through its holes like in 2D
	if(Dist > Slope * Deep)
		discard;

	float T = 0.0, LastT = 0.0, LastDist = Dist;
	vec2 Start = Pos;
	bool Above = false; // the ground is not reached before the back, but maybe grass on top of it
	for(int i = 0; i < 72 && Dist > 0.0; ++i)
	{
		if(T >= Deep)
		{
			if(Dist > BLADE_HEIGHT || Way.y < 0.03)
				discard;
			Above = true;
			break;
		}
		LastT = T;
		LastDist = Dist;
		T = min(T + max(Dist, gShapePx.z) / Slope, Deep);
		Dist = Terrain(Start + Way * T);
	}
	if(Dist > 0.0 && !Above)
		discard;
	float Round = 0.9999;
	if(Above)
	{
		T = Deep + Dist / Way.y;
		Pos = Start + Way * T;
	}
	else if(T > 0.0)
	{
		T = mix(LastT, T, LastDist / max(LastDist - Dist, 1e-6));
		Pos = Start + Way * T;
	}
	else
	{
		Round = clamp(1.0 + Dist / gSlab.w, 0.0, 1.0) * 0.96;
	}

	vec2 Normal = TerrainNormal(Pos);
	if(IsHalfTranslucent(Pos - Normal * 0.3) != (gHalfTranslucent > 0.5))
		discard;
	float Opacity = gHalfTranslucent > 0.5 ? OpacityAt(Pos, Normal) : 1.0;

	// The color comes from the rim of the front, its details from further inside.
	vec2 In = Pos - Normal * 0.10;
	vec4 Rim = Art(In, 0.5);
	if(Rim.a < 0.6 * Opacity)
		Rim = Art(In - Normal * 0.06, 1.5);
	// The inside of the terrain, because a dark outline that is painted around it would make the sides black.
	vec4 Inner = Art(Pos - Normal * 0.34, 2.0);
	// the end of a filled hole, see field_fill.frag
	if(max(Rim.a, Inner.a) < 0.15 * Opacity)
		discard;
	float Ratio = Luminance(Rim.rgb) / max(Luminance(Inner.rgb), 0.01);
	float Outline = 1.0 - smoothstep(0.15, 0.4, Ratio);
	// It is often opaque although the terrain is not.
	if(gHalfTranslucent > 0.5 && Inner.a > 0.3)
		Opacity = mix(Opacity, Inner.a, Outline);
	float HasInner = step(0.6 * Opacity, Inner.a);
	Outline *= HasInner;
	vec2 Covering = Cover(mix(Rim.rgb, Inner.rgb, Outline * 0.85), Pos, Normal) * (1.0 - Outline);
	// The sides are never much darker than the inside, no matter how much of the outline is hit. Only grass and
	// the like keep their color.
	Rim.rgb = mix(Rim.rgb, Inner.rgb, clamp((0.85 - Ratio) / max(1.0 - Ratio, 0.01), 0.0, 1.0) * HasInner * (1.0 - Covering.x));

	float Pixel = gView.z * gScreen.z;
	float Rise = -dot(Way, Normal);
	float Grass = Covering.x * Covering.y * (1.0 - smoothstep(0.35, 0.8, Pixel / BLADE_WIDTH)) * smoothstep(0.02, 0.06, Rise);
	vec3 Blade = vec3(0.0, 0.0, T);
	if(Grass > 0.05)
		Blade = Blades(Start, Way, T, Rise, sqrt(Covering.x), Pixel);
	if(Above && (Blade.y * Grass < 0.5 || Normal.y > -0.9))
		discard;
	float Depth = gSlab.x - min(Grass > 0.5 ? Blade.z : T, Deep);

	float Fold = abs(fract(T * 0.5 + 0.02) * 2.0 - 1.0); // 1 .. 0 .. 1 while going 2 tiles deep
	vec2 Inside = Pos - Normal * (0.12 + 0.75 * (1.0 - Fold));
	vec4 Fine = Art(Inside, 0.0);
	vec4 Coarse = Art(Inside, 4.0);
	float Detail = 1.0;
	if(Fine.a > 0.95 * Opacity && Coarse.a > 0.5 * Opacity)
		Detail = clamp((Luminance(Fine.rgb) + 0.05) / (Luminance(Coarse.rgb) + 0.05), 0.6, 1.5);
	Detail = mix(mix(1.0, Detail, 0.55 * (1.0 - Covering.x)), Blade.x + (1.0 - Blade.y) * 0.55, Grass);
	Color = vec4(Rim.rgb * Detail, 1.0);
	Surface = vec4(Normal * Round, Depth, 1.0);
	gl_FragDepth = (8.0 - Depth) / 64.0;
	if(gHalfTranslucent > 0.5)
	{
		// something else stands in front of it
		if(texelFetch(gSurfaceSampler, ivec2(gl_FragCoord.xy), 0).z > Depth + 0.02)
			discard;
		vec3 Light = LightToColor(WorldLight(vec3(Pos, Depth), vec3(Normal * Round, sqrt(1.0 - Round * Round))));
		// the front side already covers a part of its rim
		float Front = min(textureLod(gShapeSampler, ShapeUv(Start), 0.0).a, 0.99);
		float Covered = clamp((Opacity - Front) / (1.0 - Front), 0.0, 1.0);
		// what is seen through the side gets darker like the side itself, so it can be told from the front
		float Through = (1.0 - Covered) * mix(1.0, min(Luminance(Light), 1.0), Covered / Opacity);
		Color = vec4(Color.rgb * Light * Covered, 1.0 - Through);
	}
}
