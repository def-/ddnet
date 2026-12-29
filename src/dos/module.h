#ifndef DOS_MODULE_H
#define DOS_MODULE_H

class CModuleInfo
{
public:
	void (*m_pfnInit)();
	int (*m_pfnMain)(int argc, const char **argv);
	void (*m_pfnStop)();
	void (*m_pfnShutdown)();
};

#endif
