// the shape of a picture: everything that is not transparent
uniform sampler2D gTextureSampler;
uniform sampler2D gOutlineSampler;
uniform vec4 gPicture; // part of the texture with the picture, xy: position, zw: size
uniform vec4 gOutline; // same for its outline
uniform vec4 gSeed; // x: 1 if dark parts do not belong to the shape

noperspective in vec2 Uv;
out vec4 Result; // x: part of the pixel that is covered, y: brightness

// typical opacity of everything that is not transparent, because some pictures are translucent
float Opacity()
{
	const int NUM = 12;
	float Lod = max(log2(float(textureSize(gTextureSampler, 0).x) * gPicture.z / float(NUM)), 0.0);
	float Sum = 0.0, Sum2 = 0.0;
	for(int i = 0; i < NUM * NUM; ++i)
	{
		vec2 P = (vec2(i % NUM, i / NUM) + 0.5) / float(NUM);
		float A = max(textureLod(gTextureSampler, gPicture.xy + gPicture.zw * P, Lod).a, textureLod(gOutlineSampler, gOutline.xy + gOutline.zw * P, Lod).a);
		Sum += A;
		Sum2 += A * A;
	}
	return clamp(Sum2 / max(Sum, 1e-3), 0.05, 1.0);
}

void main()
{
	vec2 E = vec2(dFdx(Uv.x), dFdy(Uv.y)) * 0.25;
	float Cover = 0.0;
	vec4 Color = vec4(0.0);
	for(int i = 0; i < 4; ++i)
	{
		vec2 P = Uv + E * vec2((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0);
		vec4 Picture = texture(gTextureSampler, gPicture.xy + gPicture.zw * P), Outline = texture(gOutlineSampler, gOutline.xy + gOutline.zw * P);
		vec4 Mixed = vec4(mix(Outline.rgb * Outline.a, Picture.rgb, Picture.a), mix(Outline.a, 1.0, Picture.a));
		float Bright = smoothstep(0.08, 0.2, Luminance(Mixed.rgb / max(Mixed.a, 1e-3)));
		Cover += max(Picture.a, Outline.a) * mix(1.0, Bright, gSeed.x);
		Color += Mixed;
	}
	Result = vec4(smoothstep(0.15, 0.6, Cover * 0.25 / Opacity()), Luminance(Color.rgb / max(Color.a, 1e-3)), 0.0, 0.0);
}
