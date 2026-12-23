// turns the closest points of the outlines into signed distances in tiles
uniform sampler2D gSeedSampler;
uniform sampler2D gMaskSampler;
uniform sampler2D gCellSampler;
uniform sampler2D gFreezeShapeSampler;
uniform vec4 gFieldPx; // like gShapePx for the size of the field

out vec2 Result;

void main()
{
	ivec2 P = ivec2(gl_FragCoord.xy);
	ivec2 Last = textureSize(gSeedSampler, 0) - 1;
	vec4 Best = vec4(NO_OUTLINE);
	for(int y = -1; y <= 1; ++y)
	{
		for(int x = -1; x <= 1; ++x)
		{
			ivec2 Q = P + ivec2(x, y);
			if(Q.x >= 0 && Q.y >= 0 && Q.x <= Last.x && Q.y <= Last.y)
				TakeCloser(Best, texelFetch(gSeedSampler, Q, 0), vec2(x, y) * gFieldPx.z / gShapePx.z);
		}
	}
	Result = min(vec2(length(Best.xy), length(Best.zw)) * gShapePx.z, vec2(gShapePx.w));
	if(texelFetch(gMaskSampler, P, 0).r > 0.5)
		Result.x = -Result.x;
	if(FreezeAt(gCellSampler, gFreezeShapeSampler, ShapeUvToPos(gl_FragCoord.xy / gFieldPx.xy)) > 0.5)
		Result.y = -Result.y;
}
