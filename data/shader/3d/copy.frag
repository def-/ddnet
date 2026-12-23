uniform sampler2D gPictureSampler;
uniform vec4 gCopy; // rgb = rgb * x + y, z: show the alpha channel

noperspective in vec2 Uv;
out vec4 Color;

void main()
{
	vec4 C = texture(gPictureSampler, Uv);
	Color = vec4((gCopy.z > 0.5 ? C.aaa : C.rgb) * gCopy.x + gCopy.y, 1.0);
}
