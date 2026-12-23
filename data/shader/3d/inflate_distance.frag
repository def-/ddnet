// distance to the outline of the shape
uniform sampler2D gSeedSampler;
uniform vec4 gGrid; // xy: size of the grid

out vec4 Result; // x: 1 outside of the shape, y: distance relative to the width of the picture, positive inside, z: brightness

const int REACH = 14;

void main()
{
	ivec2 Pos = ivec2(gl_FragCoord.xy), Size = ivec2(gGrid.xy);
	vec2 Seed = texelFetch(gSeedSampler, Pos, 0).xy;
	bool Inside = Seed.x >= 0.5;
	float Dist = float(REACH);
	for(int y = -REACH; y <= REACH; ++y)
	{
		for(int x = -REACH; x <= REACH; ++x)
		{
			ivec2 Other = Pos + ivec2(x, y);
			bool Exists = all(greaterThanEqual(Other, ivec2(0))) && all(lessThan(Other, Size));
			float Cover = Exists ? texelFetch(gSeedSampler, Other, 0).x : 0.0;
			// part of the pixel on this side of the outline, which runs through it if it is less than 1
			float Same = Inside ? Cover : 1.0 - Cover;
			if(Same < 1.0)
				Dist = min(Dist, length(vec2(x, y)) + Same - 0.5);
		}
	}
	Result = vec4(Inside ? 0.0 : 1.0, (Inside ? Dist : -Dist) / gGrid.x, Seed.y, 0.0);
}
