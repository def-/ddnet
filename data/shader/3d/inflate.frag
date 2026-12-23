// One step of solving laplace(u) = -1 with u = 0 outside of the shape.
uniform sampler2D gInflateSampler;
uniform sampler2D gDistanceSampler; // y: distance to the outline of the shape
uniform vec4 gGrid; // xy: size of the grid, z: square of the distance between two points, w: 1 to enlarge the solution of a smaller grid

noperspective in vec2 Uv;
out vec2 Result; // x: inflation relative to the square of the width, y: distance to the outline relative to the width

float U(ivec2 P)
{
	if(P.x < 0 || P.y < 0 || P.x >= int(gGrid.x) || P.y >= int(gGrid.y))
		return 0.0;
	return texelFetch(gInflateSampler, P, 0).x;
}

void main()
{
	Result.y = texture(gDistanceSampler, Uv).y;
	float Shape = clamp(Result.y * gGrid.x + 0.5, 0.0, 1.0);
	if(gGrid.w > 0.5)
	{
		Result.x = texture(gInflateSampler, Uv).x * Shape;
		return;
	}
	ivec2 P = ivec2(gl_FragCoord.xy);
	Result.x = Shape * (U(P + ivec2(1, 0)) + U(P - ivec2(1, 0)) + U(P + ivec2(0, 1)) + U(P - ivec2(0, 1)) + gGrid.z) * 0.25;
}
