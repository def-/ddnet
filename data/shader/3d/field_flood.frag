// jump flooding: every pass takes the closest outline from nine pixels that are gStep apart
uniform sampler2D gSeedSampler; // half of the size
uniform int gStep;

out vec4 Result;

void main()
{
	ivec2 P = ivec2(gl_FragCoord.xy);
	ivec2 Last = textureSize(gSeedSampler, 0) - 1;
	Result = vec4(NO_OUTLINE);
	for(int y = -1; y <= 1; ++y)
	{
		for(int x = -1; x <= 1; ++x)
		{
			ivec2 Way = ivec2(x, y) * gStep;
			ivec2 Q = P + Way;
			if(Q.x >= 0 && Q.y >= 0 && Q.x <= Last.x && Q.y <= Last.y)
				TakeCloser(Result, texelFetch(gSeedSampler, Q, 0), vec2(Way) * 2.0);
		}
	}
}
