// Lights the world. This is done in two steps, because the front side of the terrain can be translucent:
// first everything behind it, then the front side itself.
uniform sampler2D gColorSampler;
uniform sampler2D gSurfaceSampler;
uniform sampler2D gBlurSampler; // blurred background
uniform sampler2D gShapeSampler;
uniform sampler2D gBehindSampler; // like in 2D, but without the terrain
uniform sampler2D gCellSampler;
uniform float gBlurAmount;
uniform float gFront; // 1 for the front side of the terrain, its colors are premultiplied

noperspective in vec2 Uv;
layout(location = 0) out vec4 Color;

float Difference(vec3 A, vec3 B)
{
	vec3 D = abs(A - B);
	return max(max(D.r, D.g), D.b);
}

// 1 for black, 0 for everything that is bright enough to see the light on it
float Darkness(vec3 Art)
{
	return 1.0 - smoothstep(0.08, 0.25, Difference(Art, vec3(0.0)));
}

// a gentle shine on the round edges
vec3 EdgeShine(vec3 Pos, vec3 Normal)
{
	vec3 View = normalize(vec3(gEye.xy, gEye.z) - Pos);
	vec3 Half = normalize(View + gSun.xyz);
	float Edge = 1.0 - Normal.z;
	return gSunColor.rgb * (pow(max(dot(Normal, Half), 0.0), 24.0) * 0.16 * smoothstep(0.01, 0.12, Edge));
}

// The shine must not reveal dark terrain that cannot be seen in 2D, because everything around it is dark, too.
float EdgeVisibility(vec3 Art, vec2 Outside)
{
	if(gEffect.w < 0.5)
		return 1.0;
	float Contrast = Difference(Art, textureLod(gBehindSampler, GameToScreenUv(Outside), 0.0).rgb);
	return mix(1.0, smoothstep(0.0, 0.06, Contrast), Darkness(Art));
}

// Light does not make a difference between the sides and the front of black terrain, so nobody could see where it
// ends. Its sides reflect a bit of what is seen at the same place in 2D if this makes them easier to recognize.
vec3 AddReflection(vec3 Lit, vec3 Art, vec3 Light, vec2 FrontPos)
{
	vec3 Reflecting = Lit + textureLod(gBehindSampler, GameToScreenUv(FrontPos), 0.0).rgb * Light * (0.7 * Darkness(Art));
	float Better = Difference(Reflecting, Art) / max(Difference(Lit, Art), 0.004);
	return mix(Lit, Reflecting, smoothstep(1.0, 1.15, Better));
}

void main()
{
	ivec2 Pixel = ivec2(gl_FragCoord.xy);
	vec4 C = texelFetch(gColorSampler, Pixel, 0);
	vec2 Game = ScreenToGame(gl_FragCoord.xy);
	vec2 FrontPos = AtDepth(Game, gSlab.x);
	float FrontDist = Terrain(FrontPos);

	if(gFront > 0.5)
	{
		if(C.a < 0.004)
			discard;
		vec3 Pos = vec3(FrontPos, gSlab.x);
		vec3 Normal = vec3(0.0, 0.0, 1.0);
		bool IsTranslucent = gEffect.y > 0.5 && (FlagsAt(gCellSampler, FrontPos) & TRANSLUCENT) != 0;
		float Round = clamp(1.0 + (IsTranslucent ? Translucent(FrontPos) : FrontDist) / gSlab.w, 0.0, 1.0) * 0.96;
		vec3 Shine = vec3(0.0);
		if(Round > 0.0)
		{
			vec2 Outwards = IsTranslucent ? TranslucentNormal(FrontPos) : TerrainNormal(FrontPos);
			Normal.xy = Outwards * Round;
			Normal.z = sqrt(max(1.0 - dot(Normal.xy, Normal.xy), 0.0));
			Shine = EdgeShine(Pos, Normal) * (C.a * EdgeVisibility(C.rgb / C.a, FrontPos + Outwards * (0.1 - FrontDist)));
		}
		if(Round < 0.2)
		{
			// the brightness of the art gives flat sides some relief
			vec4 Right = texelFetch(gColorSampler, Pixel + ivec2(1, 0), 0), Up = texelFetch(gColorSampler, Pixel + ivec2(0, 1), 0);
			float L = Luminance(C.rgb);
			vec2 G = vec2(Luminance(Right.rgb) - L, L - Luminance(Up.rgb)) * step(0.99, min(min(Right.a, Up.a), C.a));
			Normal = normalize(vec3(Normal.xy - G, 1.0));
		}
		Color = vec4(C.rgb * LightToColor(WorldLight(Pos, Normal)) + Shine, C.a);
		return;
	}

	float FrontOpacity = textureLod(gShapeSampler, ShapeUv(FrontPos), 0.0).a;
	// not seen at all
	if(FrontDist < -0.12 && FrontOpacity > 0.995)
	{
		Color = vec4(0.0, 0.0, 0.0, 1.0);
		return;
	}
	// The art of half translucent terrain often only fits to what is behind it if both are not moved apart. The same is
	// true for black terrain with an outline that is only a gap in the art.
	if(gEffect.z + gEffect.w > 0.5 && FrontDist < 0.0 && (FlagsAt(gCellSampler, FrontPos) & (HALF_TRANSLUCENT | DARK)) != 0)
	{
		Color = vec4(texelFetch(gBehindSampler, Pixel, 0).rgb, 1.0);
		return;
	}
	vec4 S = texelFetch(gSurfaceSampler, Pixel, 0);
	// 0 for the background, 1 for the world
	float World = smoothstep(FAR_AWAY + 1.0, gSlab.y - 0.6, S.z);
	vec3 Back = mix(C.rgb, texture(gBlurSampler, Uv).rgb, gBlurAmount);
	vec3 Result = Back;
	if(World > 0.0)
	{
		float Depth = clamp(S.z, gSlab.y - 0.1, gSlab.x);
		vec3 Normal = vec3(S.xy, sqrt(max(1.0 - dot(S.xy, S.xy), 0.0)));
		vec3 Pos = vec3(AtDepth(Game, Depth), Depth);
		vec3 Light = WorldLight(Pos, Normal);
		// something that is seen through translucent terrain or through holes does not lie in its shadow
		Light = mix(Light, vec3(mix(0.92, 0.8, smoothstep(0.05, 0.3, FrontOpacity))), smoothstep(-0.05, -0.12, FrontDist));
		Light = LightToColor(Light);
		vec3 Lit = C.rgb * Light;
		if(gEffect.w > 0.5 && Normal.z < 0.5)
			Lit = AddReflection(Lit, C.rgb, Light, FrontPos);
		Lit += EdgeShine(Pos, Normal) * (EdgeVisibility(C.rgb, FrontPos) * smoothstep(gSlab.x - 0.3, gSlab.x, Depth));
		Result = mix(Back, Lit, World);
	}
	Color = vec4(Result, 1.0);
}
