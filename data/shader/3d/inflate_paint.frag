// the picture without the outline that is painted at its rim, colors are multiplied with the opacity
uniform sampler2D gTextureSampler;
uniform sampler2D gOutlineSampler;
uniform sampler2D gWaySampler; // see inflate_way.frag
uniform vec4 gPicture; // part of the texture with the picture, xy: position, zw: size
uniform vec4 gOutline; // same for its outline

noperspective in vec2 Uv;
out vec4 Color;

void main()
{
	vec2 Pos = Uv + texelFetch(gWaySampler, ivec2(Uv * vec2(textureSize(gWaySampler, 0))), 0).zw;
	Color = textureLod(gTextureSampler, gPicture.xy + gPicture.zw * Pos, 0.0);
	Color.rgb *= Color.a;
	vec4 Outline = textureLod(gOutlineSampler, gOutline.xy + gOutline.zw * Pos, 0.0);
	Color += vec4(Outline.rgb * Outline.a, Outline.a) * (1.0 - Color.a);
}
