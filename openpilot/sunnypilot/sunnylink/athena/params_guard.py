"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.sunnypilot.sunnylink import model_selection

# Parameters that should never be remotely modified
BLOCKED_PARAMS = {
  "AdbEnabled",
  "AthenadUploadQueue",  # athenad uploads any path listed here
  "BluetoothAllowed",
  "BluetoothEnabled",
  "CompletedSunnylinkConsentVersion",
  "CompletedTrainingVersion",
  "CompletedTrainingVersionSP",
  "DoReboot",  # manager exits at once, even onroad
  "DoShutdown",
  "DoUninstall",
  "GithubUsername",  # Could grant SSH access
  "GithubSshKeys",   # Direct SSH key injection
  "HasAcceptedTerms",
  "HasAcceptedTermsSP",
  "JetlinkLink", "JetlinkChargePhone", "JetlinkProgress", "JetlinkSpec", "JetlinkFetch", "Offroad_JetlinkUnavailable",
  "OnroadCycleRequested",      # Prevent remote cycle trigger
  "ParamsVersion",         # Device-managed version counter
  "IsOffroad", "IsEngaged", "CarParams", "CarParamsPersistent", "CarParamsSP", "CarParamsSPPersistent",
  "HondaInsightGasOffset", "HondaInsightGasOffsetSession", "HondaInsightGasOffsetLearners",
} | model_selection.PROTECTED_KEYS


def is_local_param(key: str) -> bool:
  return key.startswith("SunnylinkLocal")
