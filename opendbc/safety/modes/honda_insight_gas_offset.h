#ifndef SAFETY_MODES_HONDA_INSIGHT_GAS_OFFSET_H
#define SAFETY_MODES_HONDA_INSIGHT_GAS_OFFSET_H

#include <stdbool.h>
#include <stdint.h>

// Shared by the Panda firmware and pandad's firmware capability check.
#define HONDA_INSIGHT_GAS_OFFSET_FLAG 256U
#define HONDA_INSIGHT_GAS_OFFSET_CAPABILITY "honda-insight-acc-offset/v2:01df-128"

#if defined(ALLOW_DEBUG) || defined(__cplusplus)
// These are exact, independently tested Bosch Alpha Long profiles: torque and Insight ATM.
static inline bool honda_insight_gas_offset_config(uint16_t param, uint16_t param_sp) {
  return (param_sp == 0U) && ((param == (HONDA_INSIGHT_GAS_OFFSET_FLAG | 0x0002U)) ||
                              (param == (HONDA_INSIGHT_GAS_OFFSET_FLAG | 0x3002U)));
}
#endif

#endif  // SAFETY_MODES_HONDA_INSIGHT_GAS_OFFSET_H
