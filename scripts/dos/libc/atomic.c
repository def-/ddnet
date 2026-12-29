#include <stdbool.h>
#include <stdint.h>

uint64_t __dos_atomic_load_8(const volatile void *object, int order) __asm__("___atomic_load_8");
uint64_t __dos_atomic_load_8(const volatile void *object, int order)
{
	(void)order;
	return *(const volatile uint64_t *)object;
}

void __dos_atomic_store_8(volatile void *object, uint64_t value, int order) __asm__("___atomic_store_8");
void __dos_atomic_store_8(volatile void *object, uint64_t value, int order)
{
	(void)order;
	*(volatile uint64_t *)object = value;
}

bool __dos_atomic_compare_exchange_8(volatile void *object, void *expected, uint64_t desired, int success, int failure) __asm__("___atomic_compare_exchange_8");
bool __dos_atomic_compare_exchange_8(volatile void *object, void *expected, uint64_t desired, int success, int failure)
{
	volatile uint64_t *value = object;
	(void)success;
	(void)failure;
	if(*value == *(uint64_t *)expected)
	{
		*value = desired;
		return true;
	}
	*(uint64_t *)expected = *value;
	return false;
}

#define FETCH(name, result) \
	uint64_t __dos_atomic_##name##_8(volatile void *object, uint64_t operand, int order) __asm__("___atomic_" #name "_8"); \
	uint64_t __dos_atomic_##name##_8(volatile void *object, uint64_t operand, int order) \
	{ \
		volatile uint64_t *value = object; \
		const uint64_t old = *value; \
		(void)order; \
		*value = result; \
		return old; \
	}

FETCH(exchange, operand)
FETCH(fetch_add, old + operand)
FETCH(fetch_sub, old - operand)
FETCH(fetch_and, old &operand)
FETCH(fetch_or, old | operand)
FETCH(fetch_xor, old ^ operand)
