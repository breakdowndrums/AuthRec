#!/bin/bash
# Everything AuthRec needs to be built on a Mac, then the build, then onto the phone if one is
# connected. Can be run again at any time: what is there already is skipped.
#
#   bash tools/mac.sh          set up, build, install on the phone
#   bash tools/mac.sh setup    set up only
#   bash tools/mac.sh lenstest the same as without, then the test of the phone's lenses
#   bash tools/mac.sh widetest the same as without, then why the 0.6x's ISP video skips frames in a dim room
#   bash tools/mac.sh cliptest the same as without, then what makes the phone change its own video as a clip starts
#   bash tools/mac.sh remedytest the same as without, then which settings keep the 2.6x bright in a clip
#   bash tools/mac.sh log      only fetches the app's log from the phone
#
# Reports land in feedback/ (git-ignored).
#
# No admin password, no Homebrew. It writes to:
#   ~/Library/Android/sdk                                    Android SDK (where Android Studio looks too)
#   ~/Library/Java/JavaVirtualMachines/temurin-21.jdk        Java 21
#   ~/.gradle and this project's build folders               Gradle and the build
#   local.properties                                         where the SDK is (git-ignored)
set -euo pipefail
cd "$(dirname "$0")/.."

SDK="$HOME/Library/Android/sdk"
JDK="$HOME/Library/Java/JavaVirtualMachines/temurin-21.jdk"
TOOLS_VERSION=15859902

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\n\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || die "This script is for macOS."
# The chip itself: uname says x86_64 in a terminal that runs under Rosetta.
if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ]; then
  JDK_ARCH=aarch64; TOOLS_ARCH=arm64
  TOOLS_SHA=835b62a26162b229b441d1f6d4680383815a270809eb33522c0d480fa5002c4e
else
  JDK_ARCH=x64; TOOLS_ARCH=x86_64
  TOOLS_SHA=c5a6378ab5cf7e0d5701921405115befff13e9ff7417fb588389338f8bd050f3
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fetch() { curl -fL --retry 3 --progress-bar -o "$2" "$1" || die "Download failed: $1
(A firewall such as LuLu may have blocked curl.)"; }
verify() { [ "$(shasum -a 256 "$1" | cut -d' ' -f1)" = "$2" ] || die "The checksum of $(basename "$1") is wrong; nothing was installed from it."; }

# ---- Java
if [ -x "$JDK/Contents/Home/bin/java" ]; then
  say "Java 21: already there"
else
  say "Java 21 (Eclipse Temurin)"
  fetch "https://api.adoptium.net/v3/assets/latest/21/hotspot?architecture=$JDK_ARCH&image_type=jdk&os=mac&vendor=eclipse" "$TMP/jdk.json"
  LINK="$(grep -o 'https://[^"]*\.tar\.gz' "$TMP/jdk.json" | head -1 || true)"
  [ -n "$LINK" ] || die "Couldn't find the Java download."
  fetch "$LINK" "$TMP/jdk.tar.gz"
  fetch "$LINK.sha256.txt" "$TMP/jdk.sha"
  verify "$TMP/jdk.tar.gz" "$(cut -d' ' -f1 "$TMP/jdk.sha")"
  mkdir -p "$TMP/jdk" "$(dirname "$JDK")"
  tar -xzf "$TMP/jdk.tar.gz" -C "$TMP/jdk" --strip-components=1
  [ -x "$TMP/jdk/Contents/Home/bin/java" ] || die "The Java download isn't laid out as expected."
  [ ! -e "$JDK" ] || die "$JDK exists but is incomplete. Move it away and run this again."
  mv "$TMP/jdk" "$JDK"
fi
export JAVA_HOME="$JDK/Contents/Home"
export ANDROID_HOME="$SDK"

# ---- Android SDK
SDKMANAGER="$SDK/cmdline-tools/latest/bin/sdkmanager"
if [ -x "$SDKMANAGER" ]; then
  say "Android command-line tools: already there"
else
  say "Android command-line tools (Google)"
  fetch "https://dl.google.com/android/repository/commandlinetools-mac_$TOOLS_ARCH-${TOOLS_VERSION}_latest.zip" "$TMP/tools.zip"
  verify "$TMP/tools.zip" "$TOOLS_SHA"
  unzip -q "$TMP/tools.zip" -d "$TMP"
  [ ! -e "$SDK/cmdline-tools/latest" ] || die "$SDK/cmdline-tools/latest exists but is incomplete. Move it away and run this again."
  mkdir -p "$SDK/cmdline-tools"
  mv "$TMP/cmdline-tools" "$SDK/cmdline-tools/latest"
fi

# The versions the project asks for, read from its build file.
API="$(sed -n 's/^ *compileSdk = \([0-9]*\).*/\1/p' app/build.gradle.kts)"
NDK="$(sed -n 's/^ *ndkVersion = "\(.*\)".*/\1/p' app/build.gradle.kts)"
CMAKE="$(sed -n 's/^ *version = "\([0-9.]*\)".*/\1/p' app/build.gradle.kts)"
[ -n "$API" ] && [ -n "$NDK" ] && [ -n "$CMAKE" ] || die "Couldn't read the versions from app/build.gradle.kts."

MISSING=()
need() { [ -e "$SDK/$1" ] || MISSING+=("$2"); }
need platform-tools/adb platform-tools
need "platforms/android-$API/android.jar" "platforms;android-$API"
need build-tools/36.0.0/aapt2 "build-tools;36.0.0"
need "ndk/$NDK/source.properties" "ndk;$NDK"
need "cmake/$CMAKE/bin/cmake" "cmake;$CMAKE"
if [ ${#MISSING[@]} -eq 0 ]; then
  say "Android SDK packages: already there"
else
  say "Android SDK packages: ${MISSING[*]}"
  echo "Several gigabytes. Google shows its licence first: read it, and type y if you accept."
  # Channel 3: a preview NDK isn't on the stable channel.
  "$SDKMANAGER" --sdk_root="$SDK" --install "${MISSING[@]}" ||
    "$SDKMANAGER" --sdk_root="$SDK" --channel=3 --install "${MISSING[@]}" ||
    die "The SDK packages couldn't be installed."
  MISSING=()
  need "platforms/android-$API/android.jar" "platforms;android-$API"
  need "ndk/$NDK/source.properties" "ndk;$NDK"
  need "cmake/$CMAKE/bin/cmake" "cmake;$CMAKE"
  [ ${#MISSING[@]} -eq 0 ] || die "Still missing: ${MISSING[*]} (was the licence declined?)"
fi
[ -f local.properties ] || echo "sdk.dir=$SDK" > local.properties

ADB="$SDK/platform-tools/adb"
fetch_log() {
  mkdir -p feedback
  "$ADB" exec-out run-as com.authrec cat files/events.log > feedback/events.log || die "Couldn't read the log (is this script's build of AuthRec on the phone?)."
  say "The app's log: feedback/events.log"
}
if [ "${1:-}" = log ]; then fetch_log; exit 0; fi
[ "${1:-}" != setup ] || { say "Set up. Build with: bash tools/mac.sh"; exit 0; }

# ---- Build
say "Building (the first time takes a while: it compiles the video encoders and llama.cpp too)"
bash ./gradlew assembleDebug
APK=app/build/outputs/apk/debug/app-debug.apk
[ -f "$APK" ] || die "The build ended without an APK."
say "Built: $APK"

# ---- Phone
PHONES="$("$ADB" devices | awk 'NR > 1 && $2 == "device"' | wc -l | tr -d ' ')"
if [ "$PHONES" != 1 ]; then
  "$ADB" devices
  echo "Not installed: this needs exactly one phone, connected by USB, with USB debugging allowed. Then run this again."
  exit 0
fi
say "Installing on the phone (it may ask you to confirm)"
if ! OUT="$("$ADB" install -r "$APK" 2>&1)"; then
  echo "$OUT"
  case "$OUT" in
    *UPDATE_INCOMPATIBLE*) die "The AuthRec on the phone is the author's own build, signed with another key. Uninstall it first (its looks and settings go with it), then run this again." ;;
    *USER_RESTRICTED*) die "The phone refused: switch on Developer options → Install via USB, then run this again." ;;
    *) die "Installing failed." ;;
  esac
fi
say "Installed. Open AuthRec on the phone."
case "${1:-}" in lenstest) EXTRA=() ; NAME=warmlens ;; widetest) EXTRA=(--es test wide) ; NAME=widelens ;; cliptest) EXTRA=(--es test clip) ; NAME=clipstart ;; remedytest) EXTRA=(--es test remedy) ; NAME=remedy ;; *) exit 0 ;; esac

# ---- Lens test (app: camera/WarmLensActivity)
say "Lens test: two to three minutes. Leave the phone unlocked and don't touch it."
"$ADB" shell input keyevent KEYCODE_WAKEUP
REPORT=/sdcard/Android/data/com.authrec/files/warmlens.txt
"$ADB" shell rm -f "$REPORT"
"$ADB" shell am start -n com.authrec/.camera.WarmLensActivity ${EXTRA[@]+"${EXTRA[@]}"} > /dev/null
for _ in $(seq 1 140); do
  sleep 2
  "$ADB" shell cat "$REPORT" 2>/dev/null | grep -q '^DONE' && break
done
mkdir -p feedback
"$ADB" shell cat "$REPORT" > "feedback/$NAME.txt" || die "The test left no report."
cat "feedback/$NAME.txt"
fetch_log
grep -q '^DONE' "feedback/$NAME.txt" || echo "The test didn't get to its end; the report above still helps."
