$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ShaderDir = Join-Path $RepoRoot 'core\shaders\vulkan'
$OutHeader = Join-Path $ShaderDir 'generated_spirv.hpp'

$Glslc = Get-Command glslc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
$SpirvOpt = Get-Command spirv-opt -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
$SpirvVal = Get-Command spirv-val -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source

if (-not $Glslc) {
    $NdkBase = Join-Path $env:LOCALAPPDATA 'Android\Sdk\ndk'
    $Cand = Get-ChildItem "$NdkBase\*\shader-tools\windows-x86_64\glslc.exe" -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
    if ($Cand) {
        $Glslc = $Cand.FullName
        $ToolDir = Split-Path -Parent $Glslc
        $OptCand = Join-Path $ToolDir 'spirv-opt.exe'
        $ValCand = Join-Path $ToolDir 'spirv-val.exe'
        if (Test-Path $OptCand) { $SpirvOpt = $OptCand }
        if (Test-Path $ValCand) { $SpirvVal = $ValCand }
    }
}

if (-not $Glslc) { throw 'glslc not found in PATH or Android NDK shader-tools.' }

$Shaders = @(
    @{ Name = 'image_preprocess';   File = 'image_preprocess.comp';   Target = 'vulkan1.0' },
    @{ Name = 'patch_hash';         File = 'patch_hash.comp';         Target = 'vulkan1.0' },
    @{ Name = 'q4_0_matmul';        File = 'q4_0_matmul.comp';        Target = 'vulkan1.0' },
    @{ Name = 'q4_0_matmul_sg';     File = 'q4_0_matmul_sg.comp';     Target = 'vulkan1.1' },
    @{ Name = 'q4_0_matmul_fp16';   File = 'q4_0_matmul_fp16.comp';   Target = 'vulkan1.1' },
    @{ Name = 'q4_0_matmul_dp4a';   File = 'q4_0_matmul_dp4a.comp';   Target = 'vulkan1.1' },
    @{ Name = 'q4_0_gemm_sg';       File = 'q4_0_gemm_sg.comp';       Target = 'vulkan1.1' },
    @{ Name = 'q8_0_matmul';        File = 'q8_0_matmul.comp';        Target = 'vulkan1.0' },
    @{ Name = 'q8_0_matmul_sg';     File = 'q8_0_matmul_sg.comp';     Target = 'vulkan1.1' },
    @{ Name = 'q8_0_matmul_fp16';   File = 'q8_0_matmul_fp16.comp';   Target = 'vulkan1.1' },
    @{ Name = 'q8_0_matmul_dp4a';   File = 'q8_0_matmul_dp4a.comp';   Target = 'vulkan1.1' },
    @{ Name = 'q8_0_gemm_sg';       File = 'q8_0_gemm_sg.comp';       Target = 'vulkan1.1' },
    @{ Name = 'q4_k_matmul';        File = 'q4_k_matmul.comp';        Target = 'vulkan1.0' },
    @{ Name = 'q4_k_matmul_sg';     File = 'q4_k_matmul_sg.comp';     Target = 'vulkan1.1' },
    @{ Name = 'q4_k_matmul_fp16';   File = 'q4_k_matmul_fp16.comp';   Target = 'vulkan1.1' },
    @{ Name = 'q4_k_gemm_sg';       File = 'q4_k_gemm_sg.comp';       Target = 'vulkan1.1' },
    @{ Name = 'q6_k_matmul';        File = 'q6_k_matmul.comp';        Target = 'vulkan1.0' },
    @{ Name = 'q6_k_matmul_fp16';   File = 'q6_k_matmul_fp16.comp';   Target = 'vulkan1.1' },
    @{ Name = 'iq4_nl_matmul';      File = 'iq4_nl_matmul.comp';      Target = 'vulkan1.0' },
    @{ Name = 'quantize_x_q8';      File = 'quantize_x_q8.comp';      Target = 'vulkan1.0' },
    @{ Name = 'f32_matmul';         File = 'f32_matmul.comp';         Target = 'vulkan1.0' },
    @{ Name = 'rmsnorm';            File = 'rmsnorm.comp';            Target = 'vulkan1.0' },
    @{ Name = 'rmsnorm_sg';         File = 'rmsnorm_sg.comp';         Target = 'vulkan1.1' },
    @{ Name = 'rmsnorm_q8_sg';      File = 'rmsnorm_q8_sg.comp';      Target = 'vulkan1.1' },
    @{ Name = 'add_rmsnorm_sg';     File = 'add_rmsnorm_sg.comp';     Target = 'vulkan1.1' },
    @{ Name = 'add_rmsnorm_q8_sg';  File = 'add_rmsnorm_q8_sg.comp';  Target = 'vulkan1.1' },
    @{ Name = 'layernorm';          File = 'layernorm.comp';          Target = 'vulkan1.0' },
    @{ Name = 'rope';               File = 'rope.comp';               Target = 'vulkan1.0' },
    @{ Name = 'imrope';             File = 'imrope.comp';             Target = 'vulkan1.0' },
    @{ Name = 'elementwise';        File = 'elementwise.comp';        Target = 'vulkan1.0' },
    @{ Name = 'swiglu_q8';          File = 'swiglu_q8.comp';          Target = 'vulkan1.1' },
    @{ Name = 'gqa_attention_q8kv'; File = 'gqa_attention_q8kv.comp'; Target = 'vulkan1.0' },
    @{ Name = 'gqa_attention_sg';   File = 'gqa_attention_sg.comp';   Target = 'vulkan1.1' },
    @{ Name = 'vec_add_bias';       File = 'vec_add_bias.comp';       Target = 'vulkan1.0' },
    @{ Name = 'kv_write_q8';          File = 'kv_write_q8.comp';          Target = 'vulkan1.0' },
    @{ Name = 'kv_write_q4';          File = 'kv_write_q4.comp';          Target = 'vulkan1.0' },
    @{ Name = 'kv_write_turbo3';      File = 'kv_write_turbo3.comp';      Target = 'vulkan1.0' },
    @{ Name = 'kv_2zone_quest_write';    File = 'kv_2zone_quest_write.comp';    Target = 'vulkan1.0' },
    @{ Name = 'gqa_2zone_quest';         File = 'gqa_2zone_quest.comp';         Target = 'vulkan1.0' },
    @{ Name = 'rope_k_kv_write_q8';      File = 'rope_k_kv_write_q8.comp';      Target = 'vulkan1.0' },
    @{ Name = 'lfm2_shortconv';          File = 'lfm2_shortconv.comp';          Target = 'vulkan1.0' },
    @{ Name = 'q35_conv_silu_l2norm';    File = 'q35_conv_silu_l2norm.comp';    Target = 'vulkan1.0' },
    @{ Name = 'q35_delta_net_multi';     File = 'q35_delta_net_multi.comp';     Target = 'vulkan1.0' },
    @{ Name = 'q35_gated_rmsnorm_silu';  File = 'q35_gated_rmsnorm_silu.comp';  Target = 'vulkan1.0' },
    @{ Name = 'mul_sigmoid_interleaved'; File = 'mul_sigmoid_interleaved.comp'; Target = 'vulkan1.0' },
    @{ Name = 'f16_bf16_gemm';           File = 'f16_bf16_gemm.comp';           Target = 'vulkan1.0' },
    @{ Name = 'vit_qkv_split_rope2d';    File = 'vit_qkv_split_rope2d.comp';    Target = 'vulkan1.0' },
    @{ Name = 'vit_bidir_attn';          File = 'vit_bidir_attn.comp';          Target = 'vulkan1.0' }
)

$TmpDir = Join-Path $env:TEMP 'pocketrt_spv'
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

$Sb = New-Object System.Text.StringBuilder
[void]$Sb.AppendLine('// Auto-generated by scripts/compile_vulkan_shaders.ps1 — do not edit manually.')
[void]$Sb.AppendLine('// Target: Vulkan 1.1+ / SPIR-V 1.0 (size-optimized, zero subgroup extension req).')
[void]$Sb.AppendLine('#pragma once')
[void]$Sb.AppendLine('#include <cstdint>')
[void]$Sb.AppendLine('#include <cstddef>')
[void]$Sb.AppendLine('')
[void]$Sb.AppendLine('namespace pocketrt::vk_spv {')
[void]$Sb.AppendLine('')

$TotalBytes = 0
foreach ($s in $Shaders) {
    $SrcPath = Join-Path $ShaderDir $s.File
    $RawSpv  = Join-Path $TmpDir "$($s.Name).raw.spv"
    $OptSpv  = Join-Path $TmpDir "$($s.Name).opt.spv"

    & $Glslc "--target-env=$($s.Target)" -O $SrcPath -o $RawSpv
    if ($LASTEXITCODE -ne 0) { throw "glslc failed on $($s.File)" }

    $FinalSpv = $RawSpv
    if ($SpirvOpt) {
        & $SpirvOpt "--target-env=$($s.Target)" -Os --strip-debug $RawSpv -o $OptSpv
        if ($LASTEXITCODE -eq 0) { $FinalSpv = $OptSpv }
    }
    if ($SpirvVal) {
        & $SpirvVal --target-env $s.Target $FinalSpv
        if ($LASTEXITCODE -ne 0) { throw "spirv-val failed on $($s.File)" }
    }

    $Bytes = [System.IO.File]::ReadAllBytes($FinalSpv)
    if (($Bytes.Length % 4) -ne 0) { throw "SPIR-V byte length not multiple of 4: $($s.File)" }
    $TotalBytes += $Bytes.Length
    $WordCount = $Bytes.Length / 4

    [void]$Sb.AppendLine("static constexpr uint32_t k_$($s.Name)[$WordCount] = {")
    for ($i = 0; $i -lt $Bytes.Length; $i += 32) {
        $LineWords = New-Object System.Collections.Generic.List[string]
        for ($j = $i; $j -lt [Math]::Min($i + 32, $Bytes.Length); $j += 4) {
            $W = [System.BitConverter]::ToUInt32($Bytes, $j)
            $LineWords.Add(('0x{0:X8}u' -f $W))
        }
        [void]$Sb.AppendLine('    ' + ($LineWords -join ', ') + ',')
    }
    [void]$Sb.AppendLine('};')
    [void]$Sb.AppendLine('')
    Write-Host ("Compiled {0,-20} : {1,5} bytes ({2} words)" -f $s.Name, $Bytes.Length, $WordCount)
}

[void]$Sb.AppendLine('} // namespace pocketrt::vk_spv')
[System.IO.File]::WriteAllText($OutHeader, $Sb.ToString(), (New-Object System.Text.UTF8Encoding($false)))
Write-Host ("Total embedded SPIR-V size: {0} bytes ({1:F2} KB) -> {2}" -f $TotalBytes, ($TotalBytes / 1024.0), $OutHeader)
