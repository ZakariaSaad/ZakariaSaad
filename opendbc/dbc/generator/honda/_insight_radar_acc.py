# ruff: noqa: INP001 -- DBC generators are loaded from their paths.
from pathlib import Path


def generate() -> dict[str, str]:
  # Keep stock GAS_COMMAND at offset zero for RX. The controller selects the TX alias
  # on individual active gas frames, sharing the message's original checksum and counter.
  stock = Path(__file__).with_name("_bosch_radar_acc.dbc").read_text(encoding="utf-8")
  start = stock.index(" SG_ GAS_COMMAND :")
  alias = ' SG_ INSIGHT_GAS_COMMAND_OFFSET : 7|16@0- (1,128) [0|2200] "" XXX\n'
  return {"_insight_radar_acc.dbc": stock[:start] + alias + stock[start:]}
