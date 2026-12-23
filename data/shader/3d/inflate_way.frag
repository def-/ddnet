// finds the closest part of the picture that does not belong to its painted outline
uniform sampler2D gRimSampler;
uniform vec4 gGrid; // xy: size of the grid, z: largest width of the outline

out vec4 Result; // y: distance to the outline of the shape, zw: way to the closest color as part of the size of the picture

const int REACH = 18;

void main()
{
	ivec2 Pos = ivec2(gl_FragCoord.xy), Size = ivec2(gGrid.xy);
	vec2 Rim = texelFetch(gRimSampler, Pos, 0).xy;
	Result = vec4(0.0, Rim.y, 0.0, 0.0);
	if(Rim.x < 0.5)
		return;
	int Best = REACH * REACH + 1;
	ivec2 Way = ivec2(0);
	for(int y = -REACH; y <= REACH; ++y)
	{
		for(int x = -REACH; x <= REACH; ++x)
		{
			ivec2 Other = Pos + ivec2(x, y);
			int Dist2 = x * x + y * y;
			if(Dist2 < Best && all(greaterThanEqual(Other, ivec2(0))) && all(lessThan(Other, Size)) && texelFetch(gRimSampler, Other, 0).x < 0.5)
			{
				Best = Dist2;
				Way = ivec2(x, y);
			}
		}
	}
	// thin parts of the picture are dark, but they are no outline
	if(sqrt(float(Best)) / gGrid.x + Rim.y < gGrid.z + 3.0 / gGrid.x)
		Result.zw = vec2(Way) / gGrid.xy;
}
