// The closest outline for each pixel after flooding with half of the size. The surroundings of the outlines
// are exact, because all of their points are used there.
uniform sampler2D gSeedSampler; // full size, only at the outlines
uniform sampler2D gHalfSampler; // half of the size

out vec4 Result;

void main()
{
	ivec2 P = ivec2(gl_FragCoord.xy);
	ivec2 Last = textureSize(gSeedSampler, 0) - 1, LastHalf = textureSize(gHalfSampler, 0) - 1;
	Result = vec4(NO_OUTLINE);
	for(int i = 0; i < 4; ++i)
	{
		ivec2 Half = clamp(((P - 1) >> 1) + ivec2(i & 1, i >> 1), ivec2(0), LastHalf);
		TakeCloser(Result, texelFetch(gHalfSampler, Half, 0), vec2(Half * 2 - P) + 0.5);
	}
	for(int y = -1; y <= 1; ++y)
	{
		for(int x = -1; x <= 1; ++x)
		{
			ivec2 Q = P + ivec2(x, y);
			if(Q.x >= 0 && Q.y >= 0 && Q.x <= Last.x && Q.y <= Last.y)
				TakeCloser(Result, texelFetch(gSeedSampler, Q, 0), vec2(x, y));
		}
	}
}
