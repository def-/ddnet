// light of the world, needs the distance field of the terrain
uniform sampler2D gFieldSampler; // x: distance to the terrain, y: distance to freeze, negative inside
uniform sampler2D gTranslucentSampler; // x: distance to the translucent terrain, has half of the size

float Terrain(vec2 Pos)
{
	return textureLod(gFieldSampler, ShapeUv(Pos), 0.0).x;
}

float Translucent(vec2 Pos)
{
	return textureLod(gTranslucentSampler, ShapeUv(Pos), 0.0).x;
}

// directions away from the terrain
vec2 TerrainNormal(vec2 Pos)
{
	float E = gShapePx.z * 1.5;
	vec2 G = vec2(Terrain(Pos + vec2(E, 0.0)) - Terrain(Pos - vec2(E, 0.0)), Terrain(Pos + vec2(0.0, E)) - Terrain(Pos - vec2(0.0, E)));
	return G / max(length(G), 1e-5);
}

vec2 TranslucentNormal(vec2 Pos)
{
	float E = gShapePx.z * 3.0;
	vec2 G = vec2(Translucent(Pos + vec2(E, 0.0)) - Translucent(Pos - vec2(E, 0.0)), Translucent(Pos + vec2(0.0, E)) - Translucent(Pos - vec2(0.0, E)));
	return G / max(length(G), 1e-5);
}

// part of the sun that is not covered by the terrain
float SunVisibility(vec2 Pos, float Depth)
{
	float Height = gSlab.x - Depth;
	if(Height < 0.02 || gSun.w <= 0.0)
		return 1.0;
	vec2 Dir = gSun.xy / gSun.z;
	float Slope = max(length(Dir), 0.05);
	float Visible = 1.0;
	float T = 0.04;
	for(int i = 0; i < 12; ++i)
	{
		float Dist = Terrain(Pos + Dir * T);
		Visible = min(Visible, 0.5 + 0.5 * Dist * 6.0 / (T * Slope + 0.12));
		if(Visible <= 0.0)
			break;
		T += clamp(Dist / Slope, 0.10, 0.7);
		if(T > Height)
			break;
	}
	Visible = clamp(Visible, 0.0, 1.0);
	return mix(1.0, Visible * Visible * (3.0 - 2.0 * Visible), gSun.w);
}

// part of the surroundings that is not covered by the terrain
float Openness(vec2 Pos, float Depth, vec3 Normal)
{
	float Height = max(gSlab.x - Depth, 0.0);
	if(Height < 0.02 || gEffect.x <= 0.0)
		return 1.0;
	float Sum = 0.0, Weight = 0.0, Step = 0.22, W = 1.0;
	for(int i = 0; i < 4; ++i)
	{
		float Reach = min(Step, max(Height, 0.25) * 1.3);
		float Dist = Terrain(Pos + Normal.xy * Reach);
		// everything in front of the terrain is open
		float Above = clamp((Normal.z * Reach) / Height, 0.0, 1.0);
		Sum += W * mix(clamp(Dist / (Reach * 0.95), 0.0, 1.0), 1.0, Above * Above);
		Weight += W;
		Step *= 2.1;
		W *= 0.82;
	}
	return mix(1.0, 0.22 + 0.78 * Sum / Weight, gEffect.x);
}

vec3 Ambient(vec3 Normal)
{
	vec3 Side = gSideColor.rgb;
	return Normal.y < 0.0 ? mix(Side, gSkyColor.rgb, Normal.y * Normal.y) : mix(Side, gGroundColor.rgb, Normal.y * Normal.y);
}

vec3 PointLights(vec3 Pos, vec3 Normal)
{
	vec3 Sum = vec3(0.0);
	int Num = int(gMap.w);
	for(int i = 0; i < Num; ++i)
	{
		vec3 Way = gLightEnd[i].xyz - gLightPos[i].xyz;
		vec3 To = gLightPos[i].xyz - Pos;
		To += Way * clamp(-dot(To, Way) / max(dot(Way, Way), 1e-4), 0.0, 1.0);
		float Dist2 = dot(To, To);
		float Radius = gLightPos[i].w;
		if(Dist2 > Radius * Radius)
			continue;
		float Dist = sqrt(Dist2);
		float Fall = 1.0 - Dist / Radius;
		// lights are soft, they also reach surfaces that are turned away a bit
		float Facing = clamp((dot(Normal, To) / max(Dist, 0.01) + 0.35) / 1.35, 0.0, 1.0);
		Sum += gLightColor[i].rgb * (Fall * Fall * Facing);
	}
	return Sum;
}

vec3 WorldLight(vec3 Pos, vec3 Normal)
{
	vec3 Light = gSunColor.rgb * max(dot(Normal, gSun.xyz), 0.0) * SunVisibility(Pos.xy + Normal.xy * 0.06, Pos.z);
	Light += Ambient(Normal) * Openness(Pos.xy, Pos.z, Normal);
	return Light + PointLights(Pos, Normal);
}

// The colors of the art are not linear, so neither is the light that is multiplied with them. Light
// with a strength of 1 leaves the colors untouched.
vec3 LightToColor(vec3 Light)
{
	return pow(max(Light, 0.0), vec3(0.4545));
}
