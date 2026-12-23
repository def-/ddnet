// The sides of terrain that is translucent like glass. The view is followed through the slab. It crosses
// more than one side, because the ones behind the first one can also be seen.
uniform sampler2D gSurfaceSampler;
uniform sampler2D gShapeSampler;

out vec4 Color;

void main()
{
	vec2 Game = ScreenToGame(gl_FragCoord.xy);
	vec2 Way = (Game - gEye.xy) / gEye.z; // sideways for each tile into the depth
	float Slope = max(length(Way), 1e-4);
	vec2 Start = AtDepth(Game, gSlab.x);
	float Behind = texelFetch(gSurfaceSampler, ivec2(gl_FragCoord.xy), 0).z;
	float Deep = gSlab.x - clamp(Behind, gSlab.y, gSlab.x);
	float Dist = Translucent(Start);
	if(abs(Dist) > Slope * Deep)
		discard;
	// covered by the front side of other terrain
	if(Terrain(Start) < -0.12 && textureLod(gShapeSampler, ShapeUv(Start), 0.0).a > 0.995)
		discard;

	vec4 Sum = vec4(0.0); // premultiplied, from the front to the back
	float T = 0.0;
	for(int i = 0; i < 64 && Sum.a < 0.97; ++i)
	{
		float LastT = T, LastDist = Dist;
		T += max(abs(Dist), gShapePx.z) / Slope;
		if(T > Deep)
			break;
		Dist = Translucent(Start + Way * T);
		bool Outside = LastDist > 0.0;
		if((Dist > 0.0) == Outside)
			continue;

		float Depth = mix(LastT, T, LastDist / (LastDist - Dist));
		vec2 Pos = Start + Way * Depth;
		vec2 Normal = TranslucentNormal(Pos);
		// the art of the front is repeated along the depth, like at the sides of other terrain
		float Fold = abs(fract(Depth * 0.5 + 0.02) * 2.0 - 1.0);
		vec4 Art = textureLod(gShapeSampler, ShapeUv(Pos - Normal * (0.12 + 0.75 * (1.0 - Fold))), 0.5);
		vec3 Lit = Art.rgb * LightToColor(WorldLight(vec3(Pos, gSlab.x - Depth), vec3((Outside ? Normal : -Normal) * 0.9999, 0.014)));
		Sum += (1.0 - Sum.a) * vec4(Lit, Art.a);
	}
	if(Sum.a < 0.004)
		discard;
	Color = Sum;
}
