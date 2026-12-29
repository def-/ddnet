#include <math.h>

double fmax(double x, double y)
{
	return x > y || y != y ? x : y;
}

float fmaxf(float x, float y)
{
	return x > y || y != y ? x : y;
}

double fmin(double x, double y)
{
	return x < y || y != y ? x : y;
}

float fminf(float x, float y)
{
	return x < y || y != y ? x : y;
}

double fdim(double x, double y)
{
	return x > y ? x - y : 0.0;
}

float fdimf(float x, float y)
{
	return x > y ? x - y : 0.0f;
}

double nearbyint(double x)
{
	return rint(x);
}

float nearbyintf(float x)
{
	return rintf(x);
}

float exp2f(float x)
{
	return (float)exp2(x);
}

static double round_with_mode(double x, unsigned short mode)
{
	unsigned short old_control, control;
	__asm__ volatile("fnstcw %0" : "=m"(old_control));
	control = (old_control & ~0x0C00) | mode;
	__asm__ volatile("fldcw %1\n\tfrndint\n\tfldcw %2" : "+t"(x) : "m"(control), "m"(old_control));
	return x;
}

double floor(double x)
{
	return round_with_mode(x, 0x0400);
}

double ceil(double x)
{
	return round_with_mode(x, 0x0800);
}

double rint(double x)
{
	__asm__("frndint" : "+t"(x));
	return x;
}

long lrint(double x)
{
	long result;
	__asm__("fistpl %0" : "=m"(result) : "t"(x) : "st");
	return result;
}

long long llrint(double x)
{
	long long result;
	__asm__("fistpll %0" : "=m"(result) : "t"(x) : "st");
	return result;
}
