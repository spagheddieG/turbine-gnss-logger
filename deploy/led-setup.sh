#!/bin/sh
# Hand the Pi's green activity LED to the logger: kernel timer trigger, with the blink
# timings writable by the service user ($1). Runs as root before each logger start.
led=/sys/class/leds/ACT
[ -d "$led" ] || led=/sys/class/leds/led0
[ -d "$led" ] || exit 0
echo timer > "$led/trigger"
chown "$1" "$led/delay_on" "$led/delay_off"
