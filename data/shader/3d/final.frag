// glow, soft limit of bright colors, vignette
uniform sampler2D gPictureSampler;
uniform sampler2D gBloomSampler;
uniform vec4 gFinal; // x: glow, y: vignette

noperspective in vec2 Uv;
out vec4 Color;

void main()
{
	vec3 C = texture(gPictureSampler, Uv).rgb;
	C += texture(gBloomSampler, Uv).rgb * gFinal.x;
	// only very bright colors are changed, so white areas do not become gray
	const float LIMIT = 0.92;
	vec3 Over = max(C - LIMIT, 0.0);
	C = min(C, vec3(LIMIT)) + (1.0 - LIMIT) * (1.0 - exp(-Over / (1.0 - LIMIT)));
	vec2 V = Uv * 2.0 - 1.0;
	C *= 1.0 - gFinal.y * smoothstep(0.5, 2.0, dot(V, V));
	C += (Hash(gl_FragCoord.xy) - 0.5) / 255.0;
	Color = vec4(C, Luminance(C));
}
