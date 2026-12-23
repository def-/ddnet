// smooths the colors that have been put in the place of the painted outline
uniform sampler2D gPaintSampler; // see inflate_paint.frag
uniform sampler2D gWaySampler; // see inflate_way.frag

noperspective in vec2 Uv;
out vec4 Color;

void main()
{
	vec2 Way = texelFetch(gWaySampler, ivec2(Uv * vec2(textureSize(gWaySampler, 0))), 0).zw * vec2(textureSize(gPaintSampler, 0));
	Color = textureLod(gPaintSampler, Uv, clamp(log2(max(length(Way), 1.0)) - 0.7, 0.0, 3.0));
}
