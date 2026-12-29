#include <errno.h>
#include <stdio.h>
#include <string.h>

static const char *const network_errors[] = {
	[EWOULDBLOCK - EWOULDBLOCK] = "Operation would block (EWOULDBLOCK)",
	[EINPROGRESS - EWOULDBLOCK] = "Operation now in progress (EINPROGRESS)",
	[EALREADY - EWOULDBLOCK] = "Operation already in progress (EALREADY)",
	[ENOTSOCK - EWOULDBLOCK] = "Socket operation on non-socket (ENOTSOCK)",
	[EDESTADDRREQ - EWOULDBLOCK] = "Destination address required (EDESTADDRREQ)",
	[EMSGSIZE - EWOULDBLOCK] = "Message too long (EMSGSIZE)",
	[EPROTOTYPE - EWOULDBLOCK] = "Protocol wrong type for socket (EPROTOTYPE)",
	[ENOPROTOOPT - EWOULDBLOCK] = "Protocol not available (ENOPROTOOPT)",
	[EPROTONOSUPPORT - EWOULDBLOCK] = "Protocol not supported (EPROTONOSUPPORT)",
	[ESOCKTNOSUPPORT - EWOULDBLOCK] = "Socket type not supported (ESOCKTNOSUPPORT)",
	[EOPNOTSUPP - EWOULDBLOCK] = "Operation not supported (EOPNOTSUPP)",
	[EPFNOSUPPORT - EWOULDBLOCK] = "Protocol family not supported (EPFNOSUPPORT)",
	[EAFNOSUPPORT - EWOULDBLOCK] = "Address family not supported by protocol (EAFNOSUPPORT)",
	[EADDRINUSE - EWOULDBLOCK] = "Address already in use (EADDRINUSE)",
	[EADDRNOTAVAIL - EWOULDBLOCK] = "Cannot assign requested address (EADDRNOTAVAIL)",
	[ENETDOWN - EWOULDBLOCK] = "Network is down (ENETDOWN)",
	[ENETUNREACH - EWOULDBLOCK] = "Network is unreachable (ENETUNREACH)",
	[ENETRESET - EWOULDBLOCK] = "Network dropped connection on reset (ENETRESET)",
	[ECONNABORTED - EWOULDBLOCK] = "Software caused connection abort (ECONNABORTED)",
	[ECONNRESET - EWOULDBLOCK] = "Connection reset by peer (ECONNRESET)",
	[ENOBUFS - EWOULDBLOCK] = "No buffer space available (ENOBUFS)",
	[EISCONN - EWOULDBLOCK] = "Socket is already connected (EISCONN)",
	[ENOTCONN - EWOULDBLOCK] = "Socket is not connected (ENOTCONN)",
	[ESHUTDOWN - EWOULDBLOCK] = "Cannot send after socket shutdown (ESHUTDOWN)",
	[ETIMEDOUT - EWOULDBLOCK] = "Connection timed out (ETIMEDOUT)",
	[ECONNREFUSED - EWOULDBLOCK] = "Connection refused (ECONNREFUSED)",
	[EHOSTDOWN - EWOULDBLOCK] = "Host is down (EHOSTDOWN)",
	[EHOSTUNREACH - EWOULDBLOCK] = "No route to host (EHOSTUNREACH)",
};

char *strerror(int error)
{
	static char unknown[32];
	if(error >= 0 && error < __sys_nerr)
		return (char *)__sys_errlist[error];
	if(error >= EWOULDBLOCK && error <= EHOSTUNREACH)
		return (char *)network_errors[error - EWOULDBLOCK];
	if(error == ECANCELED)
		return (char *)"Operation canceled (ECANCELED)";
	snprintf(unknown, sizeof(unknown), "Unknown error: %d", error);
	return unknown;
}
