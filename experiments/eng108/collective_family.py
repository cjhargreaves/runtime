"""Classify known collective kernel symbols for the retained trace."""


def family(name):
    name = name.lower()
    if "trtllm_mnnvl_allreduce" in name:
        return "flashinfer"
    if "multimem_all_reduce_kernel" in name:
        return "symmetric_memory_unspecified_owner"
    if "custom_all_reduce" in name or "custom_allreduce" in name:
        return "vllm_custom"
    if "nccl" in name:
        return "nccl"
    return None
