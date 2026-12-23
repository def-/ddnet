// Finds the outline that is painted at the rim of a picture: everything dark that is connected to the
// outside. Every step goes one pixel further.
uniform sampler2D gRimSampler;
uniform vec4 gGrid; // xy: size of the grid, z: largest width of the outline, w: 1 in the last step

out vec4 Result; // x: 1 at the outline and outside, others: same as in inflate_distance.frag

bool IsRim(ivec2 Pos)
{
	return any(lessThan(Pos, ivec2(0))) || any(greaterThanEqual(Pos, ivec2(gGrid.xy))) || texelFetch(gRimSampler, Pos, 0).x > 0.5;
}

void main()
{
	const float DARK = 0.17;
	ivec2 Pos = ivec2(gl_FragCoord.xy);
	Result = texelFetch(gRimSampler, Pos, 0);
	if(Result.x > 0.5)
		return;
	bool Next = IsRim(Pos + ivec2(1, 0)) || IsRim(Pos - ivec2(1, 0)) || IsRim(Pos + ivec2(0, 1)) || IsRim(Pos - ivec2(0, 1));
	if(gGrid.w > 0.5) // the colors are mixed next to the outline
		Next = Next || IsRim(Pos + ivec2(1, 1)) || IsRim(Pos + ivec2(1, -1)) || IsRim(Pos + ivec2(-1, 1)) || IsRim(Pos + ivec2(-1, -1));
	else
		Next = Next && Result.z < DARK && Result.y < gGrid.z;
	Result.x = Next ? 1.0 : 0.0;
}
