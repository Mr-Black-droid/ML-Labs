import torch


def symmetric_quantize_dequantize(w: torch.Tensor, bits: int):
    """
    Symmetric quantization with zero-point = 0:
      qmax = 2^(bits - 1) - 1
      scale = max(|w|) / qmax
      w_q = clamp(round(w / scale), -qmax, qmax)
      w_hat = w_q * scale
    """
    qmax = (1 << (bits - 1)) - 1
    max_abs = w.abs().max().item()
    scale = max_abs / qmax if max_abs > 0 else 1.0
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int32)
    w_hat = w_q.float() * scale
    mse = torch.mean((w.float() - w_hat) ** 2).item()
    return w_q, w_hat, scale, mse


def per_channel_symmetric_quant_dequant(w: torch.Tensor, bits: int, ch_axis: int = 0):
    """
    Per-channel symmetric quantization along `ch_axis` (default dim=0, output channels):
    each channel gets its own scale = max(|w_c|) / qmax.
    """
    qmax = (1 << (bits - 1)) - 1
    reduce_dims = [d for d in range(w.ndim) if d != ch_axis]
    max_per_ch = w.abs().amax(dim=reduce_dims, keepdim=True)
    scale_per_ch = torch.where(max_per_ch > 0, max_per_ch / qmax, torch.ones_like(max_per_ch))

    w_q = torch.clamp(torch.round(w / scale_per_ch), -qmax, qmax).to(torch.int32)
    w_hat = w_q.float() * scale_per_ch.float()
    mse = torch.mean((w.float() - w_hat) ** 2).item()
    return w_q, w_hat, scale_per_ch, mse


def run_manual_quantization_analysis(weight_tensor: torch.Tensor):
    """
    Evaluates 8-bit, 4-bit, and 2-bit manual quantization on a single weight tensor,
    comparing per-tensor vs. per-channel scaling via MSE.
    """
    w = weight_tensor.detach().cpu().float()
    print("\n=== Task 1: Manual Quantization & Per-Tensor vs. Per-Channel MSE ===")
    print(f"Weight shape: {tuple(w.shape)}, min={w.min():.4f}, max={w.max():.4f}")

    results = []
    for bits in [8, 4, 2]:
        _, _, pt_scale, pt_mse = symmetric_quantize_dequantize(w, bits=bits)
        _, _, pc_scale, pc_mse = per_channel_symmetric_quant_dequant(w, bits=bits, ch_axis=0)
        results.append({
            "bits": bits,
            "per_tensor_scale": pt_scale,
            "per_tensor_mse": pt_mse,
            "per_channel_mse": pc_mse,
        })
        print(
            f"  {bits}-bit | Per-Tensor MSE: {pt_mse:.6e} (scale={pt_scale:.6f}) | "
            f"Per-Channel MSE: {pc_mse:.6e}"
        )
    return results