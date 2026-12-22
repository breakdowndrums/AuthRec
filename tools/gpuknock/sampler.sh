G=; for z in /sys/class/thermal/cooling_device*; do read -r t < $z/type; [ "$t" = gpu ] && G=$z/cur_state; done
C=/sys/devices/system/cpu; app=
O=; for n in vendor.qti.camera.provider-service_64 cameraserver media.hwcodec surfaceflinger system_server; do set -- $(pidof $n); O="$O ${1:-0}"; done
used() { u=0; if [ "${1:-0}" != 0 ] && read -r l < /proc/$1/stat; then set -- ${l##*) }; u=$((${12}+${13})); fi; }
i=0
while [ $i -lt $N ]; do
  [ -z "$app" ] && app=$(pidof com.authrec)
  read -r up x < /proc/uptime; read -r b t < /sys/class/kgsl/kgsl-3d0/gpubusy
  read -r c0 < $C/cpu0/cpufreq/scaling_max_freq; read -r c2 < $C/cpu2/cpufreq/scaling_max_freq
  read -r c5 < $C/cpu5/cpufreq/scaling_max_freq; read -r c7 < $C/cpu7/cpufreq/scaling_max_freq
  g=-1; [ -n "$G" ] && read -r g < $G
  read -r x u1 u2 u3 u4 u5 u6 u7 x < /proc/stat
  s="$up $b $t $c0 $c2 $c5 $c7 $g $((u1+u2+u3+u6+u7))"
  used "$app"; s="$s $u"
  for p in $O; do used $p; s="$s $u"; done
  [ -n "$METER" ] && s="$s $(cmd battery get -f current_now)"
  echo "$s"; sleep 0.5; i=$((i+1))
done
