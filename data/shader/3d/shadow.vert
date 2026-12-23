// covers everything that the shadow of a ball can reach
uniform vec4 gBall; // xyz: position, w: radius
uniform float gStrength;

flat out vec4 Ball;
flat out float Strength;

void main()
{
	vec2 Slant = gSun.xy / gSun.z;
	vec2 Low = vec2(1e9), High = vec2(-1e9);
	for(int i = 0; i < 2; ++i)
	{
		float Depth = i == 0 ? gBall.z : gSlab.y;
		vec2 P = gBall.xy - Slant * (gBall.z - Depth);
		vec2 Q = gEye.xy + (P - gEye.xy) / (1.0 - Depth / gEye.z);
		Low = min(Low, Q - gBall.w * 2.2);
		High = max(High, Q + gBall.w * 2.2);
	}
	vec2 Game = vec2((gl_VertexID & 1) != 0 ? High.x : Low.x, (gl_VertexID & 2) != 0 ? High.y : Low.y);
	vec2 Uv = (Game - gView.xy) / gView.zw;
	Ball = gBall;
	// objects at places that look like terrain have no shadow
	Strength = gStrength * smoothstep(-0.25, 0.0, Terrain(gBall.xy));
	gl_Position = vec4(Uv.x * 2.0 - 1.0, 1.0 - Uv.y * 2.0, 0.0, 1.0);
}
