// darkens the world where a ball keeps the light away, multiplied with the picture
uniform sampler2D gSurfaceSampler;

flat in vec4 Ball;
flat in float Strength;
out vec4 Color;

void main()
{
	vec4 S = texelFetch(gSurfaceSampler, ivec2(gl_FragCoord.xy), 0);
	if(S.z < gSlab.y - 0.6)
		discard;
	vec3 Normal = vec3(S.xy, sqrt(max(1.0 - dot(S.xy, S.xy), 0.0)));
	float Depth = min(S.z, Ball.z);
	vec3 Pos = vec3(AtDepth(ScreenToGame(gl_FragCoord.xy), S.z), Depth);
	vec3 To = Ball.xyz - Pos;
	float Dist = length(To);
	// the sun
	float Along = dot(To, gSun.xyz);
	float Aside = sqrt(max(Dist * Dist - Along * Along, 0.0));
	float Soft = 0.18 + 0.22 * max(Along, 0.0);
	float Sun = Along > 0.0 ? 1.0 - smoothstep(Ball.w - Soft, Ball.w + Soft * 0.8, Aside) : 0.0;
	Sun *= clamp(dot(Normal, gSun.xyz) * 4.0, 0.0, 1.0);
	// the surroundings
	float Near = clamp(dot(Normal, To) / max(Dist, 0.01) * 0.6 + 0.4, 0.0, 1.0) * min(Ball.w * Ball.w / max(Dist * Dist, 0.01), 1.0);
	float Front = 1.0 - smoothstep(gSlab.x - 0.15, gSlab.x, S.z) * smoothstep(0.8, 0.995, Normal.z);
	float Shade = (0.42 * Sun * gSun.w + 0.55 * Near * Near) * Front * Strength;
	Color = vec4(vec3(1.0 - clamp(Shade, 0.0, 0.75)), 1.0);
}
