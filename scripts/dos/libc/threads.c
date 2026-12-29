#include <dpmi.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "nanotime.h"

#define DEFAULT_STACK_SIZE (512 * 1024)
#define STACK_CANARY 0x5afec0deUL
#define MIN_SLICE (5 * 1000 * 1000)
#define MAX_SLICE (100 * 1000 * 1000)

enum
{
	STATE_READY,
	STATE_BLOCKED,
	STATE_FINISHED,
};

struct __dos_thread
{
	void *sp;
	struct __dos_thread *next;
	int state;
	const void *wait_object;
	uint64_t wait_order;
	uint64_t deadline;
	int timed_out;
	int resumed;

	unsigned long *stack;
	void *(*start)(void *);
	void *arg;
	void *result;
	int detached;
	int saved_errno;
	void *specific[PTHREAD_KEYS_MAX];
};

static struct __dos_thread main_thread = {.next = &main_thread};
static struct __dos_thread *current = &main_thread;
static struct __dos_thread *zombie;
static int num_deadlines;
static uint64_t next_wait_order;
static uint64_t slice_start;
static uint64_t credit;

static struct
{
	int used;
	void (*destructor)(void *);
} keys[PTHREAD_KEYS_MAX];

void __dos_switch(void **save_sp, void *new_sp);
__asm__(
	"	.text\n"
	"	.p2align 4\n"
	"	.globl ___dos_switch\n"
	"___dos_switch:\n"
	"	pushl %ebp\n"
	"	pushl %ebx\n"
	"	pushl %esi\n"
	"	pushl %edi\n"
	"	subl $4, %esp\n"
	"	fnstcw (%esp)\n"
	"	movl 24(%esp), %eax\n"
	"	movl 28(%esp), %edx\n"
	"	movl %esp, (%eax)\n"
	"	movl %edx, %esp\n"
	"	fldcw (%esp)\n"
	"	addl $4, %esp\n"
	"	popl %edi\n"
	"	popl %esi\n"
	"	popl %ebx\n"
	"	popl %ebp\n"
	"	ret\n");

static void fatal(const char *message)
{
	fprintf(stderr, "pthread: %s\n", message);
	abort();
}

static void free_thread(struct __dos_thread *thread)
{
	struct __dos_thread *previous = current;
	while(previous->next != thread)
		previous = previous->next;
	previous->next = thread->next;
	free(thread->stack);
	free(thread);
}

static void free_zombie(void)
{
	if(zombie)
	{
		free_thread(zombie);
		zombie = NULL;
	}
}

static void switch_to(struct __dos_thread *thread)
{
	struct __dos_thread *previous = current;
	const uint64_t now = __dos_nanoseconds();
	const uint64_t ran = now - slice_start;
	if(previous->stack && previous->stack[0] != STACK_CANARY)
		fatal("stack overflow");
	if(previous == &main_thread)
		credit = credit + ran < MAX_SLICE ? credit + ran : MAX_SLICE;
	else
		credit = credit > ran ? credit - ran : 0;
	previous->saved_errno = errno;
	current = thread;
	slice_start = now;
	__dos_switch(&previous->sp, thread->sp);
	errno = current->saved_errno;
	free_zombie();
}

static void make_ready(struct __dos_thread *thread)
{
	if(thread->deadline)
	{
		thread->deadline = 0;
		num_deadlines--;
	}
	thread->wait_object = NULL;
	thread->state = STATE_READY;
}

static void check_deadlines(void)
{
	struct __dos_thread *thread = current;
	uint64_t now;
	if(num_deadlines == 0)
		return;
	now = __dos_nanoseconds();
	do
	{
		if(thread->state == STATE_BLOCKED && thread->deadline && now >= thread->deadline)
		{
			thread->timed_out = 1;
			make_ready(thread);
		}
		thread = thread->next;
	} while(thread != current);
}

/* DJGPP delivers Ctrl+C and Ctrl+Break with a segment limit that makes the next memory access
   fail. QEMU and DOSBox don't check segment limits, so cause the exception for them. */
static void check_signals(void)
{
	extern volatile char __dos_forced_exception;
	if(__dos_forced_exception)
		__asm__ volatile("int3" : : : "memory");
}

static struct __dos_thread *next_ready(void)
{
	struct __dos_thread *thread = current;
	check_signals();
	check_deadlines();
	do
	{
		thread = thread->next;
		if(thread->state == STATE_READY)
			return thread;
	} while(thread != current);
	return NULL;
}

static void idle(void)
{
	struct __dos_thread *thread = current;
	uint64_t now = __dos_nanoseconds();
	uint64_t earliest = UINT64_MAX;
	if(num_deadlines == 0)
		fatal("deadlock, all threads are blocked");
	do
	{
		if(thread->deadline && thread->deadline < earliest)
			earliest = thread->deadline;
		thread = thread->next;
	} while(thread != current);
	if(earliest > now && earliest - now > 60 * 1000 * 1000)
	{
		int saved_errno = errno;
		__dpmi_yield();
		errno = saved_errno;
	}
}

static void run_others(void)
{
	while(current->state != STATE_READY)
	{
		struct __dos_thread *thread = next_ready();
		if(!thread)
			idle();
		else if(thread != current)
			switch_to(thread);
	}
}

static int block(const void *object, uint64_t deadline)
{
	current->state = STATE_BLOCKED;
	current->wait_object = object;
	current->wait_order = next_wait_order++;
	current->timed_out = 0;
	current->deadline = deadline;
	if(deadline)
		num_deadlines++;
	run_others();
	return current->timed_out ? ETIMEDOUT : 0;
}

static void wake_one(const void *object)
{
	struct __dos_thread *thread = current, *longest = NULL;
	do
	{
		if(thread->state == STATE_BLOCKED && thread->wait_object == object && (!longest || thread->wait_order < longest->wait_order))
			longest = thread;
		thread = thread->next;
	} while(thread != current);
	if(longest)
		make_ready(longest);
}

static void wake_all(const void *object)
{
	struct __dos_thread *thread = current;
	do
	{
		if(thread->state == STATE_BLOCKED && thread->wait_object == object)
			make_ready(thread);
		thread = thread->next;
	} while(thread != current);
}

static uint64_t deadline_from_timespec(clockid_t clock, const struct timespec *time)
{
	int64_t deadline = (int64_t)time->tv_sec * 1000000000 + time->tv_nsec;
	if(clock == CLOCK_REALTIME)
	{
		struct timespec now;
		clock_gettime(CLOCK_REALTIME, &now);
		deadline -= (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
		deadline += (int64_t)__dos_nanoseconds();
	}
	return deadline <= 0 ? 1 : (uint64_t)deadline;
}

int sched_yield(void)
{
	struct __dos_thread *thread;
	if(current->next == current)
		return 0;
	thread = next_ready();
	if(thread != current)
		switch_to(thread);
	return 0;
}

void pthread_checkpoint_np(void)
{
	if(current != &main_thread)
	{
		const uint64_t ran = __dos_nanoseconds() - slice_start;
		if(ran >= MIN_SLICE && ran >= credit)
			sched_yield();
	}
}

void pthread_suspend_np(void)
{
	if(!current->resumed)
		block(current, 0);
	current->resumed = 0;
}

void pthread_resume_np(pthread_t thread)
{
	thread->resumed = 1;
	if(thread->state == STATE_BLOCKED && thread->wait_object == thread)
		make_ready(thread);
}

static void run_destructors(void)
{
	int iteration, key, again = 1;
	for(iteration = 0; again && iteration < 4; iteration++)
	{
		again = 0;
		for(key = 0; key < PTHREAD_KEYS_MAX; key++)
		{
			void *value = current->specific[key];
			if(value && keys[key].used && keys[key].destructor)
			{
				current->specific[key] = NULL;
				keys[key].destructor(value);
				again = 1;
			}
		}
	}
}

void pthread_exit(void *result)
{
	run_destructors();
	if(current == &main_thread)
	{
		block(&main_thread, 0);
		exit(0);
	}
	current->result = result;
	current->state = STATE_FINISHED;
	if(current->detached)
		zombie = current;
	else
		wake_all(&current->result);
	run_others();
	fatal("finished thread was resumed");
	for(;;)
		;
}

static void thread_main(void)
{
	free_zombie();
	errno = 0;
	pthread_exit(current->start(current->arg));
}

int pthread_create(pthread_t *result, const pthread_attr_t *attr, void *(*start)(void *), void *arg)
{
	size_t stack_size = attr && attr->stacksize ? attr->stacksize : DEFAULT_STACK_SIZE;
	struct __dos_thread *thread = calloc(1, sizeof(*thread));
	unsigned long *sp;
	unsigned short control_word;
	if(!thread)
		return EAGAIN;
	thread->stack = malloc(stack_size);
	if(!thread->stack)
	{
		free(thread);
		return EAGAIN;
	}
	thread->stack[0] = STACK_CANARY;
	thread->start = start;
	thread->arg = arg;
	thread->detached = attr && attr->detachstate == PTHREAD_CREATE_DETACHED;

	sp = (unsigned long *)(((unsigned long)thread->stack + stack_size) & ~15UL);
	*--sp = 0;
	*--sp = (unsigned long)thread_main;
	*--sp = 0;
	*--sp = 0;
	*--sp = 0;
	*--sp = 0;
	__asm__ __volatile__("fnstcw %0" : "=m"(control_word));
	*--sp = control_word;
	thread->sp = sp;

	{
		struct __dos_thread *previous;
		for(previous = current; previous->next != current; previous = previous->next)
			;
		thread->next = current;
		previous->next = thread;
	}
	*result = thread;
	return 0;
}

int pthread_join(pthread_t thread, void **result)
{
	if(thread == current)
		return EDEADLK;
	if(thread->detached)
		return EINVAL;
	while(thread->state != STATE_FINISHED)
		block(&thread->result, 0);
	if(result)
		*result = thread->result;
	free_thread(thread);
	return 0;
}

int pthread_detach(pthread_t thread)
{
	if(thread->detached)
		return EINVAL;
	if(thread->state == STATE_FINISHED)
		return pthread_join(thread, NULL);
	thread->detached = 1;
	return 0;
}

pthread_t pthread_self(void)
{
	return current;
}

int pthread_equal(pthread_t a, pthread_t b)
{
	return a == b;
}

int pthread_atfork(void (*prepare)(void), void (*parent)(void), void (*child)(void))
{
	(void)prepare;
	(void)parent;
	(void)child;
	return 0;
}

int pthread_cancel(pthread_t thread)
{
	(void)thread;
	return ENOSYS;
}

int pthread_attr_init(pthread_attr_t *attr)
{
	attr->stacksize = 0;
	attr->detachstate = PTHREAD_CREATE_JOINABLE;
	return 0;
}

int pthread_attr_destroy(pthread_attr_t *attr)
{
	(void)attr;
	return 0;
}

int pthread_attr_setstacksize(pthread_attr_t *attr, size_t stacksize)
{
	if(stacksize < PTHREAD_STACK_MIN)
		return EINVAL;
	attr->stacksize = stacksize;
	return 0;
}

int pthread_attr_getstacksize(const pthread_attr_t *attr, size_t *stacksize)
{
	*stacksize = attr->stacksize ? attr->stacksize : DEFAULT_STACK_SIZE;
	return 0;
}

int pthread_attr_setdetachstate(pthread_attr_t *attr, int state)
{
	attr->detachstate = state;
	return 0;
}

int pthread_attr_getdetachstate(const pthread_attr_t *attr, int *state)
{
	*state = attr->detachstate;
	return 0;
}

int pthread_mutexattr_init(pthread_mutexattr_t *attr)
{
	attr->type = PTHREAD_MUTEX_DEFAULT;
	return 0;
}

int pthread_mutexattr_destroy(pthread_mutexattr_t *attr)
{
	(void)attr;
	return 0;
}

int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type)
{
	attr->type = type;
	return 0;
}

int pthread_mutexattr_gettype(const pthread_mutexattr_t *attr, int *type)
{
	*type = attr->type;
	return 0;
}

int pthread_mutex_init(pthread_mutex_t *mutex, const pthread_mutexattr_t *attr)
{
	mutex->owner = NULL;
	mutex->count = 0;
	mutex->type = attr ? attr->type : PTHREAD_MUTEX_DEFAULT;
	return 0;
}

int pthread_mutex_destroy(pthread_mutex_t *mutex)
{
	return mutex->owner ? EBUSY : 0;
}

static int mutex_lock(pthread_mutex_t *mutex, uint64_t deadline)
{
	if(mutex->owner == current)
	{
		if(mutex->type == PTHREAD_MUTEX_RECURSIVE)
		{
			mutex->count++;
			return 0;
		}
		if(mutex->type == PTHREAD_MUTEX_ERRORCHECK)
			return EDEADLK;
		fatal("mutex is already locked by this thread");
	}
	while(mutex->owner)
	{
		if(block(mutex, deadline) == ETIMEDOUT && mutex->owner)
			return ETIMEDOUT;
	}
	mutex->owner = current;
	mutex->count = 1;
	return 0;
}

int pthread_mutex_lock(pthread_mutex_t *mutex)
{
	return mutex_lock(mutex, 0);
}

int pthread_mutex_timedlock(pthread_mutex_t *mutex, const struct timespec *deadline)
{
	return mutex_lock(mutex, deadline_from_timespec(CLOCK_REALTIME, deadline));
}

int pthread_mutex_trylock(pthread_mutex_t *mutex)
{
	if(mutex->owner && !(mutex->owner == current && mutex->type == PTHREAD_MUTEX_RECURSIVE))
		return EBUSY;
	return mutex_lock(mutex, 0);
}

int pthread_mutex_unlock(pthread_mutex_t *mutex)
{
	if(mutex->owner != current)
	{
		if(mutex->type != PTHREAD_MUTEX_NORMAL)
			return EPERM;
		fatal("mutex is not locked by this thread");
	}
	if(--mutex->count == 0)
	{
		mutex->owner = NULL;
		wake_one(mutex);
	}
	return 0;
}

int pthread_condattr_init(pthread_condattr_t *attr)
{
	attr->clock = CLOCK_REALTIME;
	return 0;
}

int pthread_condattr_destroy(pthread_condattr_t *attr)
{
	(void)attr;
	return 0;
}

int pthread_condattr_setclock(pthread_condattr_t *attr, clockid_t clock)
{
	(void)attr;
	return clock == CLOCK_REALTIME ? 0 : EINVAL;
}

int pthread_cond_init(pthread_cond_t *cond, const pthread_condattr_t *attr)
{
	(void)attr;
	cond->waiters = 0;
	return 0;
}

int pthread_cond_destroy(pthread_cond_t *cond)
{
	return cond->waiters ? EBUSY : 0;
}

int pthread_cond_signal(pthread_cond_t *cond)
{
	if(cond->waiters)
		wake_one(cond);
	return 0;
}

int pthread_cond_broadcast(pthread_cond_t *cond)
{
	if(cond->waiters)
		wake_all(cond);
	return 0;
}

static int cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex, uint64_t deadline)
{
	int result;
	cond->waiters++;
	pthread_mutex_unlock(mutex);
	result = block(cond, deadline);
	cond->waiters--;
	pthread_mutex_lock(mutex);
	return result;
}

int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex)
{
	return cond_wait(cond, mutex, 0);
}

int pthread_cond_timedwait(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *deadline)
{
	return cond_wait(cond, mutex, deadline_from_timespec(CLOCK_REALTIME, deadline));
}

int pthread_cond_clockwait(pthread_cond_t *cond, pthread_mutex_t *mutex, clockid_t clock, const struct timespec *deadline)
{
	return cond_wait(cond, mutex, deadline_from_timespec(clock, deadline));
}

int pthread_rwlock_init(pthread_rwlock_t *rwlock, const pthread_rwlockattr_t *attr)
{
	(void)attr;
	rwlock->writer = NULL;
	rwlock->readers = 0;
	return 0;
}

int pthread_rwlock_destroy(pthread_rwlock_t *rwlock)
{
	return rwlock->writer || rwlock->readers ? EBUSY : 0;
}

static int rwlock_is_free(const pthread_rwlock_t *rwlock, int exclusive)
{
	return !rwlock->writer && !(exclusive && rwlock->readers);
}

static int rwlock_lock(pthread_rwlock_t *rwlock, int exclusive, uint64_t deadline)
{
	if(rwlock->writer == current)
		return EDEADLK;
	while(!rwlock_is_free(rwlock, exclusive))
	{
		if(block(rwlock, deadline) == ETIMEDOUT && !rwlock_is_free(rwlock, exclusive))
			return ETIMEDOUT;
	}
	if(exclusive)
		rwlock->writer = current;
	else
		rwlock->readers++;
	return 0;
}

int pthread_rwlock_rdlock(pthread_rwlock_t *rwlock)
{
	return rwlock_lock(rwlock, 0, 0);
}

int pthread_rwlock_tryrdlock(pthread_rwlock_t *rwlock)
{
	return rwlock_is_free(rwlock, 0) ? rwlock_lock(rwlock, 0, 0) : EBUSY;
}

int pthread_rwlock_timedrdlock(pthread_rwlock_t *rwlock, const struct timespec *deadline)
{
	return rwlock_lock(rwlock, 0, deadline_from_timespec(CLOCK_REALTIME, deadline));
}

int pthread_rwlock_wrlock(pthread_rwlock_t *rwlock)
{
	return rwlock_lock(rwlock, 1, 0);
}

int pthread_rwlock_trywrlock(pthread_rwlock_t *rwlock)
{
	return rwlock_is_free(rwlock, 1) ? rwlock_lock(rwlock, 1, 0) : EBUSY;
}

int pthread_rwlock_timedwrlock(pthread_rwlock_t *rwlock, const struct timespec *deadline)
{
	return rwlock_lock(rwlock, 1, deadline_from_timespec(CLOCK_REALTIME, deadline));
}

int pthread_rwlock_unlock(pthread_rwlock_t *rwlock)
{
	if(rwlock->writer)
		rwlock->writer = NULL;
	else
		rwlock->readers--;
	wake_all(rwlock);
	return 0;
}

int pthread_once(pthread_once_t *once, void (*init)(void))
{
	while(*once == 1)
		block(once, 0);
	if(*once == 0)
	{
		*once = 1;
		init();
		*once = 2;
		wake_all(once);
	}
	return 0;
}

int pthread_key_create(pthread_key_t *key, void (*destructor)(void *))
{
	int i;
	for(i = 0; i < PTHREAD_KEYS_MAX; i++)
	{
		if(!keys[i].used)
		{
			struct __dos_thread *thread = current;
			do
			{
				thread->specific[i] = NULL;
				thread = thread->next;
			} while(thread != current);
			keys[i].used = 1;
			keys[i].destructor = destructor;
			*key = i;
			return 0;
		}
	}
	return EAGAIN;
}

int pthread_key_delete(pthread_key_t key)
{
	if(key < 0 || key >= PTHREAD_KEYS_MAX || !keys[key].used)
		return EINVAL;
	keys[key].used = 0;
	return 0;
}

void *pthread_getspecific(pthread_key_t key)
{
	return current->specific[key];
}

int pthread_setspecific(pthread_key_t key, const void *value)
{
	if(key < 0 || key >= PTHREAD_KEYS_MAX || !keys[key].used)
		return EINVAL;
	current->specific[key] = (void *)value;
	return 0;
}

int sem_init(sem_t *sem, int shared, unsigned value)
{
	(void)shared;
	sem->value = value;
	return 0;
}

int sem_destroy(sem_t *sem)
{
	(void)sem;
	return 0;
}

static int semaphore_wait(sem_t *sem, uint64_t deadline)
{
	while(sem->value == 0)
	{
		if(block(sem, deadline) == ETIMEDOUT && sem->value == 0)
		{
			errno = ETIMEDOUT;
			return -1;
		}
	}
	sem->value--;
	return 0;
}

int sem_wait(sem_t *sem)
{
	return semaphore_wait(sem, 0);
}

int sem_timedwait(sem_t *sem, const struct timespec *deadline)
{
	return semaphore_wait(sem, deadline_from_timespec(CLOCK_REALTIME, deadline));
}

int sem_trywait(sem_t *sem)
{
	if(sem->value == 0)
	{
		errno = EAGAIN;
		return -1;
	}
	sem->value--;
	return 0;
}

int sem_post(sem_t *sem)
{
	sem->value++;
	wake_one(sem);
	return 0;
}

int sem_getvalue(sem_t *sem, int *value)
{
	*value = (int)sem->value;
	return 0;
}

static void sleep_nanoseconds(uint64_t nanoseconds)
{
	if(nanoseconds == 0)
		sched_yield();
	else
		block(NULL, __dos_nanoseconds() + nanoseconds);
}

int nanosleep(const struct timespec *duration, struct timespec *remaining)
{
	if(duration->tv_nsec < 0 || duration->tv_nsec >= 1000000000)
	{
		errno = EINVAL;
		return -1;
	}
	sleep_nanoseconds((uint64_t)duration->tv_sec * 1000000000 + duration->tv_nsec);
	if(remaining)
	{
		remaining->tv_sec = 0;
		remaining->tv_nsec = 0;
	}
	return 0;
}

unsigned usleep(unsigned microseconds)
{
	sleep_nanoseconds((uint64_t)microseconds * 1000);
	return 0;
}

unsigned sleep(unsigned seconds)
{
	sleep_nanoseconds((uint64_t)seconds * 1000000000);
	return 0;
}

void delay(unsigned milliseconds)
{
	sleep_nanoseconds((uint64_t)milliseconds * 1000000);
}
