# Use Jetlink on an Insight comma 4

Jetlink is off by default. The comma keeps its local driving model available and can use an external host for large-model inference. A connected Chestnut takes priority, including while its bootloader is visible. The two accelerators cannot run together.

## Set up while parked

1. Keep the local driving model installed. Wait until the comma is offroad. To switch from Chestnut, power down before changing hardware and disconnect Chestnut.
2. Install the [matching Jetlink host software](https://github.com/zoompilot/jetlink/releases/tag/v0.12.1). Follow the [guide for your host](https://github.com/zoompilot/jetlink/tree/v0.12.1#quick-start) for the computer or phone steps. Keep the comma on this fork. Choose and prepare the large model on the host.
3. Power the comma separately. Connect a USB 3 data cable to the comma's accessory port. Supply separate power to the computer. Use Wi-Fi for initial downloads to avoid large cellular transfers.
4. On the comma, open **Settings → Models → Jetlink**. Select **USB** for a Jetson, Mac, PC or supported Android phone. Select **iPhone** for a supported USB-C iPhone or iPad. Cable modes require exclusive USB use and disable ADB. SSH remains available. The experimental iPhone hotspot transport is for SSH-configured bench testing only.
5. For iOS, allow Local Network access, keep the app in front and the screen unlocked, and check for USB 3 in the app. Charging is optional and increases power consumption. Benchmark the prepared model for at least ten minutes while parked, including after any change of hardware or model.

## What to expect

The Models page shows the host separately from local downloads. A connected cable alone does not mean the host is driving. The local model runs while the host connects and loads. A ready host waits until assistance and MADS are disengaged, including leaving paused MADS. A switch blocks engagement for one second. Wait for the ready chime. The active GPU indicator requires fresh large-model output.

If the host disconnects, misses the current frame, returns unusable output or exceeds the 50 ms frame budget, the comma attempts that frame locally after resetting the local model's history. A slow first inference can also prevent activation. Normal communication, localization and disengagement checks remain active. **Take control immediately if prompted.** The host can retry, but it cannot take over while assistance or MADS is enabled.

To return to local operation, select **Off** while parked and offroad. Re-enable ADB manually if needed. Power down before reconnecting Chestnut. Verify operation on the bench before relying on any new configuration.
