// The outlines for flooding, which is done with half of the size: each pixel takes the closest one of its
// four pixels.
uniform sampler2D gSeedSampler;

out vec4 Result;

void main()
{
	ivec2 P = ivec2(gl_FragCoord.xy) * 2;
	ivec2 Last = textureSize(gSeedSampler, 0) - 1;
	Result = vec4(NO_OUTLINE);
	for(int i = 0; i < 4; ++i)
	{
		ivec2 Way = ivec2(i & 1, i >> 1);
		ivec2 Q = P + Way;
		if(Q.x <= Last.x && Q.y <= Last.y)
			TakeCloser(Result, texelFetch(gSeedSampler, Q, 0), vec2(Way) - 0.5);
	}
}
