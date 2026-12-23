// First guess for the solution of laplace(u) = -1 with u = 0 outside of the shape: a quarter of the harmonic
// mean of d(x) * d(-x), where d is the distance to the outline in direction x. This is already the solution
// for ellipses and stripes.
uniform sampler2D gDistanceSampler; // y: distance to the outline of the shape
uniform vec4 gGrid; // xy: size of the grid

noperspective in vec2 Uv;
out vec2 Result; // same as in inflate.frag

// Distance to the outline in the given direction, Way is the distance to it in any direction.
float Reach(vec2 Dir, float Way)
{
	Dir.y *= gGrid.x / gGrid.y;
	for(int i = 0; i < 12; ++i)
	{
		vec2 P = Uv + Dir * Way;
		if(any(lessThan(P, vec2(0.0))) || any(greaterThan(P, vec2(1.0))))
			break;
		Way += max(textureLod(gDistanceSampler, P, 0.0).y, 0.0);
	}
	return max(Way, 0.25 / gGrid.x);
}

void main()
{
	Result = vec2(0.0, textureLod(gDistanceSampler, Uv, 0.0).y);
	float Shape = clamp(Result.y * gGrid.x + 0.5, 0.0, 1.0);
	if(Shape <= 0.0)
		return;
	const int NUM = 16;
	float Way = max(Result.y, 0.0);
	float Sum = 0.0;
	for(int i = 0; i < NUM; ++i)
	{
		float Angle = 3.14159265 * (float(i) + 0.5) / float(NUM);
		vec2 Dir = vec2(cos(Angle), sin(Angle));
		Sum += 1.0 / (Reach(Dir, Way) * Reach(-Dir, Way));
	}
	Result.x = Shape * 0.25 * float(NUM) / Sum;
}
