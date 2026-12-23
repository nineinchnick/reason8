# Keeps Windows from idle sleep while the queue has work for this PC, and for a while after
# a job ends: started by the job queue's helper in WSL, one copy per marker, next to any other agent's copy (each holds its
# own request). Ends when the marker is gone or ten minutes old: the dispatcher touches it on
# every pass, so a dispatcher that stopped does not keep the PC awake.
param([Parameter(Mandatory = $true)][string]$Marker)
Add-Type -Namespace Reason8Jobs -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
function Test-Fresh {
    if (-not (Test-Path $Marker)) { return $false }
    return ((Get-Date) - (Get-Item $Marker).LastWriteTime).TotalMinutes -lt 10
}
while (Test-Fresh) {
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED holds a request; ES_SYSTEM_REQUIRED alone also
    # resets the idle timer, in case the request is not honoured.
    [void][Reason8Jobs.Power]::SetThreadExecutionState([uint32]'0x80000001')
    [void][Reason8Jobs.Power]::SetThreadExecutionState([uint32]'0x00000001')
    Start-Sleep -Seconds 30
}
[void][Reason8Jobs.Power]::SetThreadExecutionState([uint32]'0x80000000')
