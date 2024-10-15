using System.Numerics;
using System.Runtime.CompilerServices;

using System.Diagnostics;
using System.Collections.Concurrent;
using System.Security.Cryptography;
using System.Buffers;
using System;
using TorchSharp;

/// <summary>
/// Over-simplified, shapeless, float tensor.
/// <para>
/// Not a strict tensor, but rather just a sequence of floats, not required to be backed by memory
/// e.g. can represent a sequence of quantized floats.
/// </para>
/// </summary>
public static class RuntimeConfig
{
    public static bool DebugForParallel = true;
}