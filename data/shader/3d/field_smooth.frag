// rounds the corners a bit, which also keeps the light on the edges calm
uniform sampler2D gFieldSampler;
uniform vec4 gFieldPx; // like gShapePx for the size of the field

noperspective in vec2 Uv;
out vec2 Result;

void main()
{
	vec2 E = 1.0 / gFieldPx.xy;
	vec2 Sum = texture(gFieldSampler, Uv).xy * 4.0;
	Sum += (texture(gFieldSampler, Uv + vec2(E.x, 0.0)).xy + texture(gFieldSampler, Uv - vec2(E.x, 0.0)).xy + texture(gFieldSampler, Uv + vec2(0.0, E.y)).xy + texture(gFieldSampler, Uv - vec2(0.0, E.y)).xy) * 2.0;
	Sum += texture(gFieldSampler, Uv + E).xy + texture(gFieldSampler, Uv - E).xy + texture(gFieldSampler, Uv + vec2(E.x, -E.y)).xy + texture(gFieldSampler, Uv + vec2(-E.x, E.y)).xy;
	Result = Sum / 16.0;
}
