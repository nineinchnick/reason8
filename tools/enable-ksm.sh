#!/usr/bin/env bash
# Switch on kernel same-page merging (KSM) at every boot, for the headless engines.
#
# About 3.7 GB of an engine's 5.8 GB are zeros and copies of other pages; merged, an
# engine holds about 1.8 GB once loaded (docs/research/state-extraction.md). Only
# processes that opt in are scanned: `reason8 headless run` opts its engines in.
#
#     sudo tools/enable-ksm.sh          # install and start the service
#     sudo tools/enable-ksm.sh --remove # stop merging and remove it
set -euo pipefail

unit=/etc/systemd/system/reason8-ksm.service
ksm=/sys/kernel/mm/ksm

if [[ ${1:-} == --remove ]]; then
	systemctl disable --now reason8-ksm.service 2>/dev/null || true
	rm -f "$unit"
	systemctl daemon-reload
	# 2 unmerges every merged page and stops the scanner
	echo 2 >"$ksm/run"
	exit 0
fi

if [[ ! -e $ksm/run ]]; then
	echo "this kernel has no KSM ($ksm is missing)" >&2
	exit 1
fi

# zero pages are merged with the kernel's own zero page; 2,000 pages every 20 ms scan
# 400 MB a second, enough to merge a freshly loaded engine within about two minutes
cat >"$unit" <<UNIT
[Unit]
Description=Kernel same-page merging for Reason8's headless engines

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'echo 1 > $ksm/use_zero_pages; echo 2000 > $ksm/pages_to_scan; echo 20 > $ksm/sleep_millisecs; echo 1 > $ksm/run'
ExecStop=/bin/sh -c 'echo 2 > $ksm/run'

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now reason8-ksm.service
grep . "$ksm/run" "$ksm/use_zero_pages" "$ksm/pages_to_scan" "$ksm/sleep_millisecs"
