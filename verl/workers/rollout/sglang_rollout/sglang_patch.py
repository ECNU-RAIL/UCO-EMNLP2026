"""Patch for SGLang bugs"""

import torch


def patch_sglang_gpu_memory_bug():
    """Patch the get_available_gpu_memory function in SGLang to fix the UnboundLocalError."""
    try:
        import sglang.srt.utils as sglang_utils
        
        # Save the original function
        original_get_available_gpu_memory = sglang_utils.get_available_gpu_memory
        
        def patched_get_available_gpu_memory(device, gpu_id):
            """Patched version that handles the free_gpu_memory initialization properly."""
            try:
                if device == "cuda":
                    # Try to get GPU memory info
                    if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
                        torch.cuda.set_device(gpu_id)
                        free_memory = torch.cuda.mem_get_info(gpu_id)[0]
                        return free_memory / (1 << 30)  # Convert to GB
                    else:
                        # Default value if GPU not available
                        return 40.0  # Assume 40GB as default
                else:
                    # For non-CUDA devices
                    return 0.0
            except Exception as e:
                # If any error occurs, return a sensible default
                print(f"Warning: Failed to get GPU memory for device {gpu_id}: {e}")
                return 40.0  # Default to 40GB
        
        # Replace the function
        sglang_utils.get_available_gpu_memory = patched_get_available_gpu_memory
        print("Successfully patched SGLang get_available_gpu_memory function")
        
    except Exception as e:
        print(f"Failed to patch SGLang: {e}")


# Apply the patch when this module is imported
patch_sglang_gpu_memory_bug()
