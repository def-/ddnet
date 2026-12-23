uniform sampler2D gPictureSampler;
uniform vec2 gWay; // distance between two samples
uniform float gThreshold; // only keeps what is brighter

noperspective in vec2 Uv;
out vec4 Color;

vec3 Get(vec2 Pos)
{
	vec3 C = texture(gPictureSampler, Pos).rgb;
	if(gThreshold > 0.0)
	{
		float L = max(C.r, max(C.g, C.b));
		C *= clamp((L - gThreshold) / max(L, 0.001), 0.0, 1.0);
		C = min(C, vec3(4.0));
	}
	return C;
}

void main()
{
	vec3 Sum = Get(Uv) * 0.2270270270;
	Sum += (Get(Uv + gWay * 1.3846153846) + Get(Uv - gWay * 1.3846153846)) * 0.3162162162;
	Sum += (Get(Uv + gWay * 3.2307692308) + Get(Uv - gWay * 3.2307692308)) * 0.0702702703;
	Color = vec4(Sum, 1.0);
}
