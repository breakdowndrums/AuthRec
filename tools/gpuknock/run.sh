#!/bin/zsh
# run.sh <out dir> <label> <clean 0-3> [serial]: one 4K Log clip that walks through Renderer's knock-out
# steps (adb knockcycle=true, 6 s each), with gpubusy, the clocks' caps and the CPU's use sampled twice a second
# (sampler.sh) and the GPU clock traced by perfetto (power/gpu_frequency; the sysfs clock is unreadable
# without root). Then: analyse.py <out dir> <label>.
# The caller holds the phone (feedback/PHONE-LOCK.md), has backed up the settings and installed a debug build.
# Any am start during a recording stops the clip, so nothing is sent between rec and stop.
# ORDER="0,63,191,0" sets the steps (default: Renderer.KNOCK_ORDER, 16 of them); EXTRA="--es codec HEVC_8" adds settings,
# EXTRA="--ez bake true --ei texture 30 --ei clarity 10 --ei dehaze -66" bakes the look and the dials in.
# METER=1 samples the battery's current too (a process each time, ~3 % of a core): on a USB port that gives less
# than the phone uses, its change times ~4 V is the change in what the whole phone uses.
K=$1; L=$2; C=$3; ADB=($HOME/Library/Android/sdk/platform-tools/adb ${4:+-s} $4)
HERE=${0:a:h}; mkdir -p $K
n=0; go() { n=$((n+1)); $ADB shell am start -n com.authrec/.CameraActivity "$@" --el t $(date +%s)0$n >/dev/null 2>&1; }
STEPS=16; [ -n "$ORDER" ] && STEPS=$(echo $ORDER | tr ',' '\n' | wc -l | tr -d ' '); N=$((STEPS*6+14))
$ADB shell am force-stop com.authrec; sleep 2
# The trace starts before the app, so the clock is known from its first change on.
sed "s/DURATION/$((N*1000+2000))/" $HERE/gpufreq.cfg | $ADB shell "perfetto --txt -c - -o /data/misc/perfetto-traces/knock-$L" > $K/$L.perfetto.log 2>&1 &
sleep 2
# Twice a second, without starting a process for it: the GPU's busy time, what the clocks are allowed (the CPU
# clusters' caps, the GPU's cooling level 0-11), and the CPU time (jiffies) used by all, the app, the camera's
# two processes, the encoder's, the compositor and the system server.
$ADB shell "N=$((N*2-6)); METER=$METER; $(cat $HERE/sampler.sh)" > $K/$L.busy.txt &
go --ez photo false --ez simple false --ez bake false --ez superpixel false --es source RAW --ei clean $C --ez nrfast true --ez audio false --ei turn 0 ${=EXTRA}; sleep 6
go --ez pipetiming false --ez knockcycle true ${ORDER:+--es} ${ORDER:+knockorder} $ORDER; sleep 2
$ADB logcat -c; go --es cmd rec; sleep $((STEPS*6+4))
go --es cmd stop; sleep 4
$ADB logcat -d -s AuthRec | grep "knock \|knocked " | sed -E 's/.*AuthRec *: //' > $K/$L.steps.txt
wait
$ADB pull /data/misc/perfetto-traces/knock-$L $K/$L.trace > /dev/null 2>&1 || $ADB shell "cat /data/misc/perfetto-traces/knock-$L" > $K/$L.trace
echo "$L: $(grep -c "^knock " $K/$L.steps.txt) steps, $(wc -l < $K/$L.busy.txt | tr -d ' ') busy samples"
