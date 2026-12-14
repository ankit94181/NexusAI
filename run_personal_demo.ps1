$ErrorActionPreference = 'Stop'
# This opt-in uses the separately cached personal photo avatar. Lip sync is unapproved.
$env:NEXUS_AVATAR_CONFIG = 'configs/inference/nexus_photo_detail_cached_20261213.yaml'
$env:NEXUS_DIRECT_VIDEO = '1'
$env:NEXUS_STT_TIMEOUT = '600'
& (Join-Path $PSScriptRoot 'run_local.ps1')
exit $LASTEXITCODE
