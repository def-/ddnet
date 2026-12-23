// Fills freeze with something like ice: the view is followed through the slab like for the sides of
// the terrain. The color is taken from what the map shows there.
uniform sampler2D gSurfaceSampler;
uniform sampler2D gDepthSampler;
uniform sampler2D gBlurSampler; // blurred picture of the world without tees
uniform sampler2D gFreezeSampler; // color of the art at each tile of freeze
uniform sampler2D gCellSampler;

noperspective in vec2 Uv;
out vec4 Color;

float Freeze(vec2 Pos)
{
	return textureLod(gFieldSampler, ShapeUv(Pos), 0.0).y;
}

ivec2 CellAt(vec2 Pos)
{
	return clamp(ivec2(floor(Pos)), ivec2(0), ivec2(gMap.xy) - 1);
}

void main()
{
	vec2 Game = ScreenToGame(gl_FragCoord.xy);
	vec2 Way = (Game - gEye.xy) / gEye.z;
	float Slope = max(length(Way), 1e-4);
	vec2 Start = AtDepth(Game, gSlab.x);
	float Deep = gSlab.x - gSlab.z;
	float Dist = Freeze(Start);
	if(Dist > Slope * Deep)
		discard;

	ivec2 Pixel = ivec2(gl_FragCoord.xy);
	float Behind = texelFetch(gSurfaceSampler, Pixel, 0).z;
	bool Object = texelFetch(gDepthSampler, Pixel, 0).r < 1.0;
	float End = min(Deep, gSlab.x - (Object ? 0.15 : Behind));
	// pictures at the front are also covered a bit
	if(!Object && Dist <= 0.0)
		End = max(End, min(0.4, Deep));
	if(End <= 0.02)
		discard;

	// entrance
	float T = 0.0, LastT = 0.0, LastDist = Dist;
	for(int i = 0; i < 40 && Dist > 0.0; ++i)
	{
		if(T >= End)
			discard;
		LastT = T;
		LastDist = Dist;
		T = min(T + max(Dist, gShapePx.z) / Slope, End);
		Dist = Freeze(Start + Way * T);
	}
	if(Dist > 0.0)
		discard;
	bool Side = T > 0.0;
	if(Side)
		T = mix(LastT, T, LastDist / max(LastDist - Dist, 1e-6));
	vec2 Pos = Start + Way * T;

	// length of the way through freeze, there may be gaps
	const int STEPS = 12;
	float Step = (End - T) / float(STEPS);
	float Soft = max(Slope * Step, gShapePx.z);
	float Thick = 0.0;
	for(int i = 0; i < STEPS; ++i)
		Thick += Step * clamp(0.5 - Freeze(Start + Way * (T + Step * (float(i) + 0.5))) / Soft, 0.0, 1.0);

	float E = gShapePx.z * 1.5;
	vec2 G = vec2(Freeze(Pos + vec2(E, 0.0)) - Freeze(Pos - vec2(E, 0.0)), Freeze(Pos + vec2(0.0, E)) - Freeze(Pos - vec2(0.0, E)));
	G /= max(length(G), 1e-5);
	float Round = Side ? 1.0 : clamp(1.0 + Dist / 0.22, 0.0, 1.0);
	// there is no edge where the terrain begins
	if((FlagsAt(gCellSampler, Pos + G * (0.15 - min(Dist, 0.0))) & SOLID) != 0)
		Round = 0.0;
	vec4 Tint = texelFetch(gFreezeSampler, CellAt(Pos - G * (Side ? 0.25 : 0.0)), 0);
	// the surface is not perfectly flat
	vec2 Wave = vec2(sin(Pos.x * 0.9 + 1.3 * sin(Pos.y * 0.7)), cos(Pos.y * 0.8 + 1.5 * sin(Pos.x * 0.5))) * 0.035;
	vec3 Normal = normalize(vec3(G * Round * 0.97 + Wave, sqrt(max(1.0 - Round * Round * 0.94, 0.0))));

	vec3 P = vec3(Pos, gSlab.x - T);
	vec3 View = normalize(vec3(gEye.xy, gEye.z) - P);
	vec3 Half = normalize(View + gSun.xyz);
	float Facing = max(dot(Normal, View), 0.0);
	float Fresnel = 0.03 + 0.97 * pow(1.0 - Facing, 4.0);
	vec3 Art = texture(gBlurSampler, Uv).rgb;
	vec3 Ice = mix(Art * 1.15 + 0.02, Tint.rgb, 0.3 + 0.4 * Tint.a);
	Ice *= LightToColor(gSunColor.rgb * max(dot(Normal, gSun.xyz), 0.0) + Ambient(Normal));
	float Fog = 1.0 - exp(-Thick * gFreezeColor.a * (0.5 + Tint.a));
	vec3 Shine = gSkyColor.rgb * Fresnel * 0.45 + gSunColor.rgb * (pow(max(dot(Normal, Half), 0.0), 80.0) * mix(0.25, 0.9, Round) + Round * (Side ? 0.0 : 1.0) * 0.10);
	// premultiplied: the shine is added, the fog covers
	Color = vec4(Ice * Fog + Shine * smoothstep(0.0, 0.12, Thick), Fog);
}
