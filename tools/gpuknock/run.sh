#!/bin/zsh
# run.sh <out dir> <label> <clean 0-3> [serial]: one 4K Log clip that walks through Renderer's knock-out
# steps (adb knockcycle=true, 6 s each), with gpubusy sampled twice a second and the GPU clock traced by
# perfetto (power/gpu_frequency; the sysfs clock is unreadable without root). Then: analyse.py <out dir> <label>.
# The caller holds the phone (feedback/PHONE-LOCK.md), has backed up the settings and installed a debug build.
# Any am start during a recording stops the clip, so nothing is sent between rec and stop.
# ORDER="0,63,191,0" sets the steps (default: Renderer.KNOCK_ORDER, 16 of them); EXTRA="--es codec HEVC_8" adds settings.
K=$1; L=$2; C=$3; ADB=($HOME/Library/Android/sdk/platform-tools/adb ${4:+-s} $4)
HERE=${0:a:h}; mkdir -p $K
n=0; go() { n=$((n+1)); $ADB shell am start -n com.authrec/.CameraActivity "$@" --el t $(date +%s)0$n >/dev/null 2>&1; }
STEPS=16; [ -n "$ORDER" ] && STEPS=$(echo $ORDER | tr ',' '\n' | wc -l | tr -d ' '); N=$((STEPS*6+14))
$ADB shell am force-stop com.authrec; sleep 2
# The trace starts before the app, so the clock is known from its first change on.
sed "s/DURATION/$((N*1000+2000))/" $HERE/gpufreq.cfg | $ADB shell "perfetto --txt -c - -o /data/misc/perfetto-traces/knock-$L" > $K/$L.perfetto.log 2>&1 &
sleep 2
$ADB shell "i=0; while [ \$i -lt $((N*2-6)) ]; do echo \"\$(cut -d' ' -f1 /proc/uptime) \$(cat /sys/class/kgsl/kgsl-3d0/gpubusy)\"; sleep 0.5; i=\$((i+1)); done" > $K/$L.busy.txt &
go --ez photo false --ez simple false --ez bake false --ez superpixel false --es source RAW --ei clean $C --ez nrfast true --ez audio false --ei turn 0 ${=EXTRA}; sleep 6
go --ez pipetiming false --ez knockcycle true ${ORDER:+--es} ${ORDER:+knockorder} $ORDER; sleep 2
$ADB logcat -c; go --es cmd rec; sleep $((STEPS*6+4))
go --es cmd stop; sleep 4
$ADB logcat -d -s AuthRec | grep "knock \|knocked " | sed -E 's/.*AuthRec *: //' > $K/$L.steps.txt
wait
$ADB pull /data/misc/perfetto-traces/knock-$L $K/$L.trace > /dev/null 2>&1 || $ADB shell "cat /data/misc/perfetto-traces/knock-$L" > $K/$L.trace
echo "$L: $(grep -c "^knock " $K/$L.steps.txt) steps, $(wc -l < $K/$L.busy.txt | tr -d ' ') busy samples"
