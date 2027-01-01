#!/usr/bin/env bash
# Installs SwitchEmu desktop entry, MIME types, and hicolor icons for the current user.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"

mkdir -p "${XDG_DATA_HOME}/applications" "${XDG_DATA_HOME}/mime/packages"

for size in 32x32 64x64 128x128 256x256 512x512; do
  src="${SCRIPT_DIR}/share/icons/hicolor/${size}/apps/SwitchEmu.png"
  if [ -f "$src" ]; then
    mkdir -p "${XDG_DATA_HOME}/icons/hicolor/${size}/apps"
    cp "$src" "${XDG_DATA_HOME}/icons/hicolor/${size}/apps/SwitchEmu.png"
  fi
done

if [ -f "${SCRIPT_DIR}/share/mime/packages/SwitchEmu.xml" ]; then
  cp "${SCRIPT_DIR}/share/mime/packages/SwitchEmu.xml" "${XDG_DATA_HOME}/mime/packages/SwitchEmu.xml"
fi

sed "s|^Exec=switchemu|Exec=\"${SCRIPT_DIR}/switchemu\"|" \
  "${SCRIPT_DIR}/share/applications/SwitchEmu.desktop" \
  > "${XDG_DATA_HOME}/applications/SwitchEmu.desktop"
chmod +x "${XDG_DATA_HOME}/applications/SwitchEmu.desktop"

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${XDG_DATA_HOME}/applications" || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${XDG_DATA_HOME}/icons/hicolor" || true
command -v update-mime-database >/dev/null 2>&1 && update-mime-database "${XDG_DATA_HOME}/mime" || true

echo "Installed SwitchEmu desktop launcher and icons into ${XDG_DATA_HOME}."
