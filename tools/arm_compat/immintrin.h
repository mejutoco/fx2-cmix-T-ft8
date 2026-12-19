#pragma once
// Development only. Never add this directory to an x86 submission build.
#if !defined(__aarch64__) && !defined(__arm64__)
#error "ARM compatibility headers are for local development, not submission builds"
#endif
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#include <simde/x86/f16c.h>
#ifndef _MM_FROUND_NO_EXC
#define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
#endif
