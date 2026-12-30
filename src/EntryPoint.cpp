#include <VapourSynth4.h>
#include <cstdlib>

#include "CPU.h"


// Extra indirection to keep the parameter lists with the respective filters.


void superRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void analyseRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void degrainsRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void recalculateRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void maskRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void scdetectionRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);
void depanRegister(VSPlugin *plugin, const VSPLUGINAPI *vspapi);


// A build with a namespace of its own can be loaded next to the released plugin, see prototype/readme.md
#ifdef MVU_NAMESPACE
#define MVU_PLUGIN_ID "com.vapoursynth.mvutensils." MVU_NAMESPACE
#else
#define MVU_NAMESPACE "mvu"
#define MVU_PLUGIN_ID "com.vapoursynth.mvutensils"
#endif

uint32_t g_cpuinfo = 0;

VS_EXTERNAL_API(void)
VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    const int packageVersion = atoi(PACKAGE_VERSION);

    vspapi->configPlugin(MVU_PLUGIN_ID, MVU_NAMESPACE, "MVUtensils v" PACKAGE_VERSION, VS_MAKE_VERSION(packageVersion, 0), VAPOURSYNTH_API_VERSION, 0, plugin);

    superRegister(plugin, vspapi);
    analyseRegister(plugin, vspapi);
    degrainsRegister(plugin, vspapi);
    recalculateRegister(plugin, vspapi);
    maskRegister(plugin, vspapi);
    scdetectionRegister(plugin, vspapi);
#ifndef MVU_NO_DEPAN
    depanRegister(plugin, vspapi);
#endif

    g_cpuinfo = cpu_detect();
}
